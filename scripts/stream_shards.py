#!/usr/bin/env python3
"""孤雲LLM v8 — 30GB 級コーパスの「ストリーミング / ローリングシャード」取り込み。

ディスクに 30GB 全部を置かず、指定上限 (例 --max-disk-gb 4) の中で
  1 シャード (例 256〜512MB) ずつ取得 → 生テキストを書く → トークン化 → 生テキスト即削除
  → 学習 (--train-cmd) が終わった古いトークンシャードから順に削除
を繰り返す。状態は ``<out-dir>/state.json`` に保存し、途中で止まっても --resume (既定: 自動再開)
で続きから再開できる (source_state.docs_done までスキップ)。

シャードは ``<out-dir>/tokens/shard_000001.npy`` (int32) に書かれ、train.py に
``--data <shard.npy>`` でそのまま渡せる (kouun.data.token_shards_from_paths)。

使い方:
  # 計画だけ確認 (ネットワーク不要)
  python scripts/stream_shards.py --profile scale30g --max-disk-gb 4 --shard-mb 512 --dry-run

  # 実取り込み (生テキストはシャードごとに即削除。学習コマンドに {shard} を渡す)
  python scripts/stream_shards.py --profile scale30g --max-disk-gb 4 --shard-mb 512 \\
      --tokenizer outputs/kouun-0.25b/tokenizer.json \\
      --train-cmd "python scripts/train.py --data {shard} --tokenizer outputs/kouun-0.25b/tokenizer.json --preset 0.25b --resume outputs/kouun-0.25b --out outputs/kouun-0.25b"

  # テスト/デモ用: 学習をせず、作ったシャードを即 consumed 扱いにしてローリング削除を確認
  python scripts/stream_shards.py --max-shards 4 --simulate-consume ...
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

STATE_FORMAT = "kouun_stream_shards_v8"
DEFAULT_SHARD_MB = 512
DEFAULT_MAX_DISK_GB = 4.0


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _fmt_bytes(n: int) -> str:
    for unit, div in (("GiB", 1024 ** 3), ("MiB", 1024 ** 2), ("KiB", 1024.0)):
        if n >= div:
            return f"{n / div:.2f} {unit}"
    return f"{n} B"


class RollingShardManager:
    """生テキスト → トークン化 → 即削除 → (学習後に) 古いシャード削除を管理する。"""

    def __init__(self, out_dir: str, tokenize_fn: Optional[Callable[[str], Any]] = None,
                 shard_bytes: int = DEFAULT_SHARD_MB * 1024 * 1024,
                 max_disk_bytes: int = int(DEFAULT_MAX_DISK_GB * 1024 ** 3),
                 fresh: bool = False, verbose: bool = True):
        self.out_dir = os.path.abspath(out_dir)
        self.raw_dir = os.path.join(self.out_dir, "raw")
        self.tokens_dir = os.path.join(self.out_dir, "tokens")
        os.makedirs(self.raw_dir, exist_ok=True)
        os.makedirs(self.tokens_dir, exist_ok=True)
        self.state_path = os.path.join(self.out_dir, "state.json")
        self.tokenize_fn = tokenize_fn
        self.shard_bytes = max(1, int(shard_bytes))
        self.max_disk_bytes = max(1, int(max_disk_bytes))
        self.verbose = verbose
        if fresh or not os.path.exists(self.state_path):
            self.state: Dict[str, Any] = {
                "format": STATE_FORMAT, "created_at": _now(), "updated_at": _now(),
                "next_shard_id": 1, "shards": {}, "consumed": [], "source_state": {},
                "total_text_bytes": 0, "total_tokens": 0,
            }
            self._save_state()
        else:
            with open(self.state_path, "r", encoding="utf-8") as f:
                self.state = json.load(f)
            if self.state.get("format") != STATE_FORMAT:
                raise ValueError(f"not a stream_shards state file: {self.state_path}")
            self.state.setdefault("shards", {})
            self.state.setdefault("consumed", [])
            self.state.setdefault("source_state", {})
            self.state.setdefault("next_shard_id", 1)

    # --------------------------------------------------------------- state
    def _save_state(self) -> None:
        self.state["updated_at"] = _now()
        tmp = self.state_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.state, f, ensure_ascii=False, indent=2)
        os.replace(tmp, self.state_path)

    def shard_token_path(self, shard_id: int) -> str:
        rec = self.state["shards"].get(str(shard_id))
        if rec and rec.get("token_path"):
            return rec["token_path"] if os.path.isabs(rec["token_path"]) else os.path.join(self.out_dir, rec["token_path"])
        return os.path.join(self.tokens_dir, f"shard_{int(shard_id):06d}.npy")

    def disk_usage_bytes(self) -> int:
        total = 0
        for rec in self.state["shards"].values():
            if rec.get("deleted"):
                continue
            for key in ("token_path",):
                p = rec.get(key)
                if p:
                    fp = p if os.path.isabs(p) else os.path.join(self.out_dir, p)
                    if os.path.isfile(fp):
                        total += os.path.getsize(fp)
            rp = rec.get("raw_path")
            if rp:
                fp = rp if os.path.isabs(rp) else os.path.join(self.out_dir, rp)
                if os.path.isfile(fp):
                    total += os.path.getsize(fp)
        return total

    # ------------------------------------------------------------- shards
    def process_text_shard(self, texts: Iterable[str], source: str = "") -> Dict[str, Any]:
        """texts を 1 シャードの生テキストに書く → トークン化 → 生テキスト即削除。"""
        if self.tokenize_fn is None:
            raise ValueError("tokenize_fn is required (CLI では --tokenizer を指定してください)")
        shard_id = int(self.state["next_shard_id"])
        self.state["next_shard_id"] = shard_id + 1
        raw_rel = os.path.join("raw", f"shard_{shard_id:06d}.txt")
        raw_path = os.path.join(self.out_dir, raw_rel)
        tok_rel = os.path.join("tokens", f"shard_{shard_id:06d}.npy")
        tok_path = os.path.join(self.out_dir, tok_rel)
        n_docs = 0
        text_bytes = 0
        with open(raw_path, "w", encoding="utf-8") as f:
            for t in texts:
                if t is None:
                    continue
                t = str(t)
                if not t.strip():
                    continue
                f.write(t.replace("\r", " ") + "\n")
                n_docs += 1
                text_bytes += len(t.encode("utf-8"))
        if n_docs == 0:
            os.remove(raw_path)
            self._save_state()
            return {}
        import numpy as np
        arr = np.asarray(self.tokenize_fn(raw_path))
        arr = arr.reshape(-1).astype(np.int32, copy=False)
        # 生テキストはトークン化直後に即削除 (ディスクに残さない)
        if os.path.exists(raw_path):
            os.remove(raw_path)
        np.save(tok_path, arr)
        rec = {
            "id": shard_id, "source": source, "status": "ready", "deleted": False,
            "docs": n_docs, "text_bytes": int(text_bytes), "tokens": int(arr.size),
            "token_path": tok_rel, "raw_path": None, "raw_deleted": True,
            "created_at": _now(),
        }
        self.state["shards"][str(shard_id)] = rec
        self.state["total_text_bytes"] = int(self.state.get("total_text_bytes", 0)) + int(text_bytes)
        self.state["total_tokens"] = int(self.state.get("total_tokens", 0)) + int(arr.size)
        self._save_state()
        self.enforce_disk_limit()
        if self.verbose:
            print(f"[shard {shard_id}] {source or '-'}: {n_docs} docs, "
                  f"{_fmt_bytes(text_bytes)} -> {arr.size:,} tokens -> {tok_rel} "
                  f"(raw削除, disk={_fmt_bytes(self.disk_usage_bytes())})", flush=True)
        return rec

    def mark_consumed(self, shard_id: int) -> None:
        key = str(int(shard_id))
        rec = self.state["shards"].get(key)
        if rec is None:
            return
        rec["status"] = "consumed"
        rec["consumed_at"] = _now()
        if int(shard_id) not in self.state["consumed"]:
            self.state["consumed"].append(int(shard_id))
        self._save_state()
        self.enforce_disk_limit()

    def delete_shard(self, shard_id: int) -> bool:
        key = str(int(shard_id))
        rec = self.state["shards"].get(key)
        if rec is None or rec.get("deleted"):
            return False
        for p in (rec.get("token_path"), rec.get("raw_path")):
            if not p:
                continue
            fp = p if os.path.isabs(p) else os.path.join(self.out_dir, p)
            try:
                if os.path.isfile(fp):
                    os.remove(fp)
            except OSError:
                pass
        rec["deleted"] = True
        rec["status"] = "deleted"
        rec["deleted_at"] = _now()
        self._save_state()
        return True

    def enforce_disk_limit(self, drop_unconsumed: bool = False) -> List[int]:
        """ディスク使用量が上限を超えていたら古いシャードから削除する。

        削除対象は既定で consumed 済みのみ (学習済み)。drop_unconsumed=True なら
        最新 1 個を残して古い ready も削除する (--simulate-consume 用)。
        """
        removed: List[int] = []
        while self.disk_usage_bytes() > self.max_disk_bytes:
            ready_ids = sorted(int(k) for k, r in self.state["shards"].items()
                               if not r.get("deleted") and r.get("status") == "ready")
            consumed_ids = sorted(int(k) for k, r in self.state["shards"].items()
                                  if not r.get("deleted") and r.get("status") == "consumed")
            target = None
            if consumed_ids:
                target = consumed_ids[0]
            elif drop_unconsumed and len(ready_ids) > 1:
                target = ready_ids[0]
            if target is None:
                break
            if self.delete_shard(target):
                removed.append(target)
            else:
                break
        return removed

    # -------------------------------------------------------------- sources
    def source_docs_done(self, source: str) -> int:
        return int(self.state.get("source_state", {}).get(source, {}).get("docs_done", 0))

    def run_source(self, source: str, docs_iter: Iterable[str], target_text_bytes: Optional[int] = None,
                   max_shards: Optional[int] = None,
                   on_shard: Optional[Callable[[Dict[str, Any]], None]] = None,
                   drop_unconsumed: bool = False) -> List[Dict[str, Any]]:
        """1 ソースをストリーミングで読み、シャード単位でトークン化・破棄する。

        docs_done までスキップして再開 (resume)。target_text_bytes か max_shards で停止。
        """
        done = self.source_docs_done(source)
        total_done = int(self.state["source_state"].get(source, {}).get("bytes_done", 0))
        made: List[Dict[str, Any]] = []
        buf: List[str] = []
        buf_bytes = 0
        skipped = 0
        exhausted = True

        def _flush() -> None:
            nonlocal buf, buf_bytes
            if not buf:
                return
            rec = self.process_text_shard(buf, source=source)
            if rec:
                made.append(rec)
                st = self.state["source_state"].setdefault(source, {"docs_done": 0, "bytes_done": 0})
                st["docs_done"] = int(st.get("docs_done", 0)) + int(rec["docs"])
                st["bytes_done"] = int(st.get("bytes_done", 0)) + int(rec["text_bytes"])
                self._save_state()
                if on_shard is not None:
                    on_shard(rec)
                if drop_unconsumed:
                    self.enforce_disk_limit(drop_unconsumed=True)
            buf = []
            buf_bytes = 0

        for doc in docs_iter:
            if not isinstance(doc, str) or not doc.strip():
                continue
            if skipped < done:
                skipped += 1
                continue
            buf.append(doc)
            buf_bytes += len(doc.encode("utf-8"))
            stop = False
            if buf_bytes >= self.shard_bytes:
                _flush()
                total_done = int(self.state["source_state"].get(source, {}).get("bytes_done", 0))
                stop = bool(max_shards is not None and len(made) >= int(max_shards)) or \
                       bool(target_text_bytes is not None and total_done >= int(target_text_bytes))
                if stop:
                    exhausted = False
                    break
        if buf and not (max_shards is not None and len(made) >= int(max_shards)):
            # 残りバッファも 1 シャードとして書き出す (target 未達の端数)
            if target_text_bytes is None or total_done < int(target_text_bytes):
                _flush()
        if exhausted:
            self.state["source_state"].setdefault(source, {"docs_done": 0, "bytes_done": 0})["exhausted"] = True
            self._save_state()
        return made

    def pending_shards(self) -> List[int]:
        return sorted(int(k) for k, r in self.state["shards"].items()
                      if not r.get("deleted") and r.get("status") == "ready")


# ---------------------------------------------------------------------------
# デフォルトのトークン化関数 (tokenizer.json を使う)
# ---------------------------------------------------------------------------
def make_tokenize_fn(tokenizer_path: str, bos_id: int = 0, eos_id: int = 1):
    from tokenizers import Tokenizer
    from kouun.data import build_token_stream, iter_documents
    tok = Tokenizer.from_file(tokenizer_path)

    def _fn(raw_path: str):
        docs = iter_documents([raw_path], verbose=False)
        return build_token_stream(docs, tok, bos_id=bos_id, eos_id=eos_id, show_progress=False)

    return _fn


def _run_train_cmd(cmd_template: str, shard_path: str, verbose: bool = True) -> int:
    cmd = cmd_template.replace("{shard}", shard_path)
    if verbose:
        print(f"[train] {cmd}", flush=True)
    return int(subprocess.run(cmd, shell=True).returncode)


def build_stream_plan(profile: str = "scale30g", sources: Optional[str] = None,
                      weights: Optional[str] = None, weights_profile: Optional[str] = None,
                      total_gb: Optional[float] = None) -> List[Dict[str, Any]]:
    """prepare_corpus.build_plan を使ってストリーミング対象と目標バイトを決める。"""
    from scripts import prepare_corpus as pc
    selected = pc.parse_sources(sources)
    if total_gb is not None and float(total_gb) > 0:
        # scale30g を基準に比率を保ったまま合計を total_gb に合わせる
        base_mib = float(pc.PROFILES["scale30g"]["target_mib"])
        scale = (float(total_gb) * 1024.0) / base_mib
        prof = "scale30g"
    else:
        prof = profile if profile in pc.PROFILES else "scale30g"
        scale = 1.0
    return pc.build_plan(prof, selected, scale=scale,
                         weights_override=pc.parse_weights(weights),
                         weights_profile=weights_profile)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="孤雲LLM v8 ストリーミング/ローリングシャード取り込み")
    p.add_argument("--profile", default="scale30g", choices=["starter", "standard", "large", "scale30g"])
    p.add_argument("--total-gb", type=float, default=None, help="合計目標 GB (scale30g 比率のまま調整)")
    p.add_argument("--out-dir", default=os.path.join("data", "stream"))
    p.add_argument("--tokenizer", default=None, help="tokenizer.json のパス (実取り込みで必須)")
    p.add_argument("--sources", default=None)
    p.add_argument("--weights", default=None)
    p.add_argument("--weights-profile", default=None, choices=[None, "default", "v8"])
    p.add_argument("--shard-mb", type=float, default=DEFAULT_SHARD_MB, help="1 シャードの目標生テキスト MiB (既定 512)")
    p.add_argument("--max-disk-gb", type=float, default=DEFAULT_MAX_DISK_GB, help="ディスク使用上限 GiB (既定 4)")
    p.add_argument("--train-cmd", default=None,
                   help="シャードごとに実行する学習コマンド ({shard} がトークンシャード .npy に置換)。成功後に consumed/削除")
    p.add_argument("--simulate-consume", action="store_true",
                   help="テスト/デモ用: 学習せず作ったシャードを即 consumed にしてローリング削除")
    p.add_argument("--max-shards", type=int, default=None, help="この実行で作る最大シャード数 (テスト用)")
    p.add_argument("--max-docs-per-source", type=int, default=None)
    p.add_argument("--bos-id", type=int, default=0)
    p.add_argument("--eos-id", type=int, default=1)
    p.add_argument("--fresh", action="store_true", help="既存 state.json を無視して最初から")
    p.add_argument("--dry-run", action="store_true", help="計画だけ表示 (ネットワーク・書き込みなし)")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)

    plan = build_stream_plan(args.profile, args.sources, args.weights, args.weights_profile, args.total_gb)
    total_target = sum(int(x["target_bytes"]) for x in plan)
    shard_bytes = int(float(args.shard_mb) * 1024 * 1024)
    max_disk_bytes = int(float(args.max_disk_gb) * 1024 ** 3)
    if args.dry_run:
        print("=== 孤雲LLM v8 stream_shards (dry-run) ===")
        print(f"  profile      : {args.profile}  total_target={_fmt_bytes(total_target)} "
              f"({total_target / (1024 ** 3):.2f} GiB)")
        print(f"  shard_size   : {args.shard_mb:.1f} MiB  max_disk={args.max_disk_gb:.2f} GiB "
              f"(≈ {max(1, max_disk_bytes // max(1, shard_bytes))} シャードを保持可能)")
        print(f"  out_dir      : {args.out_dir}")
        print(f"  tokenizer    : {args.tokenizer or '(未指定: 実取り込みでは必須)'}")
        print(f"  train_cmd    : {args.train_cmd or ('(simulate-consume)' if args.simulate_consume else '(なし: ready のまま保持)')}")
        print("  sources (比率は V8_QUALITY_WEIGHTS 既定):")
        for it in plan:
            print(f"    - {it['name']:<16} target={_fmt_bytes(int(it['target_bytes'])):>10}  "
                  f"weight={it.get('weight')}  license={it.get('license')}  {it.get('dataset')}")
        print(f"  ※ 生テキストはシャードごとにトークン化後即削除。consumed になった古い .npy から "
              f"max_disk={args.max_disk_gb:.2f} GiB を超えないよう削除します。")
        return 0

    if args.tokenizer:
        tokenize_fn = make_tokenize_fn(args.tokenizer, bos_id=args.bos_id, eos_id=args.eos_id)
    else:
        raise SystemExit("--tokenizer が必要です (例: outputs/kouun-0.25b/tokenizer.json)")
    mgr = RollingShardManager(args.out_dir, tokenize_fn=tokenize_fn, shard_bytes=shard_bytes,
                              max_disk_bytes=max_disk_bytes, fresh=args.fresh, verbose=not args.quiet)
    verbose = not args.quiet
    made_total = 0

    def handle_shard(rec: Dict[str, Any]) -> None:
        nonlocal made_total
        made_total += 1
        shard_path = mgr.shard_token_path(int(rec["id"]))
        if args.train_cmd:
            rc = _run_train_cmd(args.train_cmd, shard_path, verbose=verbose)
            if rc != 0:
                raise RuntimeError(f"train-cmd failed (exit={rc}); シャード {rec['id']} は ready のまま保持")
            mgr.mark_consumed(int(rec["id"]))
        elif args.simulate_consume:
            mgr.mark_consumed(int(rec["id"]))
            mgr.enforce_disk_limit(drop_unconsumed=True)

    from scripts import prepare_corpus as pc
    for it in plan:
        name = it["name"]
        if args.max_shards is not None and made_total >= args.max_shards:
            break
        target = int(it["target_bytes"])
        remaining_target = max(0, target - int(mgr.state["source_state"].get(name, {}).get("bytes_done", 0)))
        if remaining_target <= 0:
            continue
        try:
            ds = pc.load_hf_dataset(it["dataset"], it.get("config"), it.get("split", "train"))
        except Exception as e:  # noqa: BLE001
            print(f"[{name}] 読み込み失敗のためスキップ: {type(e).__name__}: {e}", file=sys.stderr)
            continue
        docs = pc.iter_source_texts(ds, it)
        max_shards_left = None if args.max_shards is None else max(0, args.max_shards - made_total)
        mgr.run_source(name, docs, target_text_bytes=remaining_target,
                       max_shards=max_shards_left, on_shard=handle_shard,
                       drop_unconsumed=args.simulate_consume)
        if verbose:
            st = mgr.state["source_state"].get(name, {})
            print(f"[{name}] docs_done={st.get('docs_done', 0):,} bytes_done={_fmt_bytes(int(st.get('bytes_done', 0)))}"
                  + (" (exhausted)" if st.get("exhausted") else ""), flush=True)
    if verbose:
        print(f"=== stream_shards 完了: shards_created={made_total}, "
              f"ready={len(mgr.pending_shards())}, disk={_fmt_bytes(mgr.disk_usage_bytes())} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
