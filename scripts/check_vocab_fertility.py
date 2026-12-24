#!/usr/bin/env python3
"""孤雲LLM v6 — 語彙 8k vs 16k 比較検証スクリプト (vocab fertility 実測)。

``--vocab-sizes 8192,16384`` の Byte-level BPE トークナイザを同じコーパスで学習し、
日英サンプル (``Hello`` / ``Python`` / ``日本語の首都は東京です`` など) の
「トークン分割数」「文字/トークン比」「分割結果」を実測して比較します。

目的: 語彙 8k だと ``Hello → Hell + o`` のように分割が悪化するかを数値で確認し、
**16k 既定維持の根拠** を残すこと。``VOCAB_SIZE=8192`` も kaggle_train_t4x2.sh の
``--vocab-size 8192`` で選べます。

使い方:
  # ローカルコーパスから学習して比較
  python scripts/check_vocab_fertility.py --data data/corpus --vocab-sizes 8192,16384

  # コーパス未指定なら Hugging Face datasets-server から日英サンプルを自動取得 (~12MB)
  python scripts/check_vocab_fertility.py --hf-sample-mb 12 --json outputs/vocab_fertility.json

  # 学習済みトークナイザを直接比較
  python scripts/check_vocab_fertility.py --tokenizers 8192=path/a.json,16384=path/b.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers  # noqa: E402

SPECIAL_TOKENS = ["<|bos|>", "<|eos|>", "<|pad|>", "<|unk|>"]

DEFAULT_SAMPLE_TEXTS: List[str] = [
    "Hello",
    "Python",
    "日本語の首都は東京です",
    "HTMLとは？",
    "Pythonとは？",
    "1+1を計算して",
    "Hello を日本語で？",
    "英語でこんにちはは？",
    "あなたは誰？",
    "The capital of Japan is Tokyo.",
    "What is Python?",
    "Write a Python function named add that adds two numbers.",
    "孤雲LLMは日本語と英語とコードを学びます。",
    "## 指示\n日本の首都はどこですか？\n## 回答\n東京です。",
]

# 自動サンプル取得元 (datasets-server の rows API; 非 gated を確認済みのもの)
_HTTP_SOURCES: List[Tuple[str, str, str, float, str]] = [
    # (dataset, config, split, weight, text extraction kind)
    ("wikimedia/wikipedia", "20231101.ja", "train", 0.45, "text"),
    ("wikimedia/wikipedia", "20231101.en", "train", 0.15, "text"),
    ("HuggingFaceTB/smol-smoltalk", "default", "train", 0.20, "messages"),
    ("hotchpotch/japanese-qa-reasoning-100k", "default", "train", 0.10, "qa"),
    ("Takenoko12345678/Japanese-SFT-Tengentoppa-Curated-12K", "default", "train", 0.10, "messages"),
]


def _row_to_text(row: dict, kind: str) -> str:
    if not isinstance(row, dict):
        return ""
    if kind == "text":
        return str(row.get("text") or row.get("content") or "")
    if kind == "qa":
        q = str(row.get("question") or "")
        a = str(row.get("answer") or "")
        return f"{q}\n{a}" if q or a else ""
    if kind == "messages":
        msgs = row.get("messages") or row.get("conversations") or []
        parts = []
        for m in msgs if isinstance(msgs, list) else []:
            if isinstance(m, dict):
                c = m.get("content", m.get("value", ""))
                if isinstance(c, list):
                    c = "\n".join(x.get("text", "") if isinstance(x, dict) else str(x) for x in c)
                if isinstance(c, str) and c.strip():
                    parts.append(c.strip())
        return "\n".join(parts)
    return ""


def _http_get_json(url: str, timeout: float = 30.0) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "Goun-AI-vocab-fertility/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def collect_hf_sample_http(max_bytes: int = 12 * 1024 * 1024, verbose: bool = True) -> List[str]:
    """datasets-server の rows API で日英コーパスのサンプル文書を集める (ネットワーク必要)。"""
    docs: List[str] = []
    total = 0
    for dataset, config, split, weight, kind in _HTTP_SOURCES:
        target = int(max_bytes * weight)
        got = 0
        offset = 0
        while got < target:
            url = ("https://datasets-server.huggingface.co/rows?" +
                   urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split,
                                           "offset": offset, "length": 100}))
            try:
                data = _http_get_json(url)
            except Exception as e:  # noqa: BLE001
                if verbose:
                    print(f"[sample] {dataset}: 取得失敗 ({e}) → スキップ", flush=True)
                break
            rows = data.get("rows") or []
            if not rows:
                break
            for item in rows:
                t = _row_to_text(item.get("row", {}), kind).strip()
                if not t:
                    continue
                docs.append(t)
                got += len(t.encode("utf-8"))
                total += len(t.encode("utf-8"))
                if got >= target:
                    break
            offset += 100
        if verbose:
            print(f"[sample] {dataset} [{config}]: {got / (1024 * 1024):.2f} MiB", flush=True)
    if verbose:
        print(f"[sample] 合計 {len(docs):,} docs / {total / (1024 * 1024):.2f} MiB", flush=True)
    return docs


def docs_from_paths(paths: List[str], text_field: Optional[str] = None) -> Iterator[str]:
    from kouun.data import iter_documents
    yield from iter_documents(paths, text_field=text_field, min_chars=1, verbose=False)


def train_bpe(docs: Iterable[str], vocab_size: int, max_bytes: int = 32 * 1024 * 1024,
              min_frequency: int = 2) -> Tokenizer:
    """Byte-level BPE を docs から学習する (train_tokenizer.py と同じ設定)。"""
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=int(vocab_size), special_tokens=SPECIAL_TOKENS,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  min_frequency=int(min_frequency), show_progress=False)
    stats = {"bytes": 0}

    def counted():
        for d in docs:
            if not isinstance(d, str) or not d:
                continue
            yield d
            stats["bytes"] += len(d.encode("utf-8"))
            if stats["bytes"] >= int(max_bytes):
                break

    tok.train_from_iterator(counted(), trainer=trainer)
    return tok


def analyze_tokenizer(tok: Tokenizer, texts: Optional[List[str]] = None) -> List[Dict[str, object]]:
    """各サンプルのトークン分割数・文字/トークン比・分割結果を返す。"""
    texts = DEFAULT_SAMPLE_TEXTS if texts is None else texts
    out: List[Dict[str, object]] = []
    for text in texts:
        enc = tok.encode(text, add_special_tokens=False)
        ids = list(enc.ids)
        toks = list(enc.tokens)
        n_tok = len(ids)
        n_chars = len(text)
        out.append({
            "text": text,
            "chars": n_chars,
            "n_tokens": n_tok,
            "chars_per_token": round(n_chars / max(1, n_tok), 3),
            "tokens": toks,
            "ids": ids,
        })
    return out


def summarize_vocab_report(report: List[Dict[str, object]]) -> Dict[str, object]:
    total_chars = sum(int(r["chars"]) for r in report)
    total_tokens = sum(int(r["n_tokens"]) for r in report)
    return {
        "samples": len(report),
        "total_chars": total_chars,
        "total_tokens": total_tokens,
        "chars_per_token": round(total_chars / max(1, total_tokens), 4),
    }


def verdict_16k_vs_8k(rep8: List[Dict[str, object]], rep16: List[Dict[str, object]]) -> Dict[str, object]:
    """8k vs 16k の比較から既定語彙の根拠を返す。"""
    by8 = {str(r["text"]): r for r in rep8}
    by16 = {str(r["text"]): r for r in rep16}
    worse: List[Dict[str, object]] = []
    better: List[str] = []
    for text, r8 in by8.items():
        r16 = by16.get(text)
        if r16 is None:
            continue
        if int(r8["n_tokens"]) > int(r16["n_tokens"]):
            worse.append({"text": text, "tokens_8k": r8["tokens"], "tokens_16k": r16["tokens"],
                          "n_8k": r8["n_tokens"], "n_16k": r16["n_tokens"]})
        elif int(r8["n_tokens"]) < int(r16["n_tokens"]):
            better.append(text)
    s8 = summarize_vocab_report(rep8)
    s16 = summarize_vocab_report(rep16)
    hello8 = by8.get("Hello", {})
    hello16 = by16.get("Hello", {})
    recommend_16k = (s16["chars_per_token"] >= s8["chars_per_token"] and len(worse) > 0) or \
                    (int(hello8.get("n_tokens", 1)) > int(hello16.get("n_tokens", 1)))
    if recommend_16k:
        conclusion = ("16k 既定を維持: 8k は一部サンプルで分割が悪化 "
                      f"({len(worse)} 件) / chars/token 8k={s8['chars_per_token']} < 16k={s16['chars_per_token']}")
    elif s16["chars_per_token"] > s8["chars_per_token"]:
        conclusion = (f"16k が有利: chars/token 8k={s8['chars_per_token']} < 16k={s16['chars_per_token']}"
                      " (16k 既定を維持、--vocab-size 8192 も選択可)")
    else:
        conclusion = (f"有意差は小さい: chars/token 8k={s8['chars_per_token']} / 16k={s16['chars_per_token']}"
                      " (10分学習では 8192 で軽量化する選択肢も可)")
    return {
        "8k": s8, "16k": s16,
        "8k_worse_samples": worse,
        "8k_fewer_samples": better,
        "hello_8k": hello8.get("tokens"),
        "hello_16k": hello16.get("tokens"),
        "recommend_16k_default": bool(recommend_16k),
        "conclusion": conclusion,
    }


def print_table(reports: Dict[int, List[Dict[str, object]]]) -> None:
    sizes = sorted(reports.keys())
    print("\n=== サンプル別トークン分割 ===")
    header = f"  {'sample':<44}" + "".join(f" | {s:>5} tok (c/t)" for s in sizes)
    print(header)
    print("  " + "-" * (len(header) - 2))
    texts = [str(r["text"]) for r in reports[sizes[0]]]
    lookup = {s: {str(r["text"]): r for r in reports[s]} for s in sizes}
    for text in texts:
        show = text.replace("\n", "\\n")
        if len(show) > 42:
            show = show[:41] + "…"
        line = f"  {show:<44}"
        for s in sizes:
            r = lookup[s][text]
            line += f" | {int(r['n_tokens']):>5} ({float(r['chars_per_token']):>5.2f})"
        print(line)
    print("\n=== 分割結果の例 ===")
    for text in ("Hello", "Python", "日本語の首都は東京です"):
        if text not in lookup[sizes[0]]:
            continue
        print(f"  {text}:")
        for s in sizes:
            print(f"    {s:>5}: {lookup[s][text]['tokens']}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="孤雲LLM 語彙 8k vs 16k 比較検証 (vocab fertility)")
    p.add_argument("--vocab-sizes", default="8192,16384",
                   help="比較する語彙サイズ (カンマ区切り。既定 8192,16384)")
    p.add_argument("--data", default=None,
                   help="学習に使うローカルコーパス (カンマ区切りのパス/ディレクトリ)")
    p.add_argument("--hf-sample-mb", type=float, default=12.0,
                   help="--data 未指定時に HF datasets-server から集めるサンプル量 (MiB, 既定 12)")
    p.add_argument("--tokenizers", default=None,
                   help="学習済みトークナイザを直接比較: '8192=path8.json,16384=path16.json'")
    p.add_argument("--max-bytes", type=float, default=32.0,
                   help="トークナイザ学習に使う最大バイト数 (MiB, 既定 32)")
    p.add_argument("--json", default=None, help="結果 JSON の保存先")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)

    sizes = [int(x) for x in str(args.vocab_sizes).split(",") if x.strip()]
    texts = DEFAULT_SAMPLE_TEXTS
    tokenizers: Dict[int, Tokenizer] = {}
    t0 = time.time()

    if args.tokenizers:
        for item in str(args.tokenizers).split(","):
            item = item.strip()
            if not item:
                continue
            k, _, path = item.partition("=")
            tokenizers[int(k)] = Tokenizer.from_file(path)
    else:
        if args.data:
            paths = [x.strip() for x in args.data.split(",") if x.strip()]
            docs: List[str] = list(docs_from_paths(paths))
            src_info = {"kind": "local", "paths": paths, "docs": len(docs),
                        "bytes": sum(len(d.encode("utf-8")) for d in docs)}
        else:
            docs = collect_hf_sample_http(int(args.hf_sample_mb * 1024 * 1024), verbose=not args.quiet)
            src_info = {"kind": "hf_datasets_server", "docs": len(docs),
                        "bytes": sum(len(d.encode("utf-8")) for d in docs)}
        if not docs:
            print("エラー: サンプル文書を取得できませんでした。--data を指定してください。", file=sys.stderr)
            return 1
        for vs in sizes:
            ts = time.time()
            if not args.quiet:
                print(f"[train] vocab={vs} を学習中 ...", flush=True)
            tokenizers[vs] = train_bpe(docs, vs, max_bytes=int(args.max_bytes * 1024 * 1024))
            if not args.quiet:
                print(f"[train] vocab={vs}: {len(tokenizers[vs].get_vocab()):,} tokens "
                      f"({time.time() - ts:.1f}s)", flush=True)

    reports = {vs: analyze_tokenizer(tokenizers[vs], texts) for vs in sizes}
    print_table(reports)
    result: Dict[str, object] = {
        "vocab_sizes": sizes,
        "reports": {str(vs): reports[vs] for vs in sizes},
        "summary": {str(vs): summarize_vocab_report(reports[vs]) for vs in sizes},
        "elapsed_s": round(time.time() - t0, 2),
    }
    if not args.tokenizers:
        result["sample_source"] = src_info
    if 8192 in reports and 16384 in reports:
        v = verdict_16k_vs_8k(reports[8192], reports[16384])
        result["verdict_16k_vs_8k"] = v
        print("\n=== 判定 ===")
        print("  " + str(v["conclusion"]))
        print(f"  Hello: 8k={v['hello_8k']} / 16k={v['hello_16k']}")
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
            f.write("\n")
        print(f"  → {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
