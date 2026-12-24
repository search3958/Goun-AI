"""v7 固定 eval 窓（評価用トークン窓のファイル化）。

v6.1 までの eval は、コーパスやトークナイザが変わると評価バッチの中身も変わり、
バージョン間で「同じバッチ比較」ができなかった。v7 では評価用トークン窓を
``.pt`` ファイルに固定保存し、``--eval-file`` で読み込んで 100% 同一バッチで比較する。

使い方:
  - 学習時: ``scripts/train.py ... --save-eval-windows eval/fixed_eval_windows.pt``
            （この実行からそのまま固定窓で評価しつつ保存）
  - 次回以降: ``scripts/train.py ... --eval-file eval/fixed_eval_windows.pt``
  - 単体生成: ``python -m kouun.eval_windows --data data/corpus --seq-len 256 --batch 8 \
                --out eval/fixed_eval_windows.pt``
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from typing import Any, Dict, Optional

import numpy as np
import torch

EVAL_WINDOWS_FORMAT = "kouun_eval_windows_v7"


def _as_numpy_int64(flat) -> np.ndarray:
    if torch.is_tensor(flat):
        return flat.detach().cpu().numpy().astype(np.int64)
    return np.asarray(flat, dtype=np.int64)


def make_eval_windows(flat, seq_len: int, batch: int, seed: int = 20261224,
                      bos_id: int = 0) -> Dict[str, Any]:
    """コーパスから決定的に評価用トークン窓 [batch, seq_len] を切り出す。

    戻り値: {"format", "ids": int64 [B,T], "labels": int64 [B,T], "meta": {...}}
      labels は ids と同じ（次トークン予測は loss 側で 1 つずらして使う）。
    """
    arr = _as_numpy_int64(flat)
    T = int(seq_len)
    B = int(batch)
    if arr.size < T + 3:
        raise ValueError(f"corpus tokens ({arr.size}) が seq_len ({T}) + 3 より小さいです")
    max_start = int(arr.size - T)
    rng = np.random.default_rng(int(seed))
    starts = rng.integers(0, max_start + 1, size=B, dtype=np.int64)
    idx = starts[:, None] + np.arange(T, dtype=np.int64)[None, :]
    ids = torch.from_numpy(arr[idx].astype(np.int64)).contiguous()
    labels = ids.clone()
    digest = hashlib.sha256(arr[: min(arr.size, 1_000_000)].tobytes()).hexdigest()[:16]
    return {
        "format": EVAL_WINDOWS_FORMAT,
        "ids": ids,
        "labels": labels,
        "meta": {
            "seq_len": T, "batch": B, "seed": int(seed), "bos_id": int(bos_id),
            "corpus_tokens": int(arr.size), "corpus_sample_sha": digest,
            "starts": [int(s) for s in starts.tolist()],
        },
    }


def eval_windows_sha(windows: Dict[str, Any]) -> str:
    """固定 eval 窓の短い指紋 (ids の中身から, 16 桁 hex)。"""
    ids = windows["ids"]
    if torch.is_tensor(ids):
        arr = ids.detach().cpu().numpy().astype(np.int64)
    else:
        arr = np.asarray(ids, dtype=np.int64)
    return hashlib.sha256(arr.tobytes()).hexdigest()[:16]


def save_eval_windows(path: str, windows_or_ids, labels=None,
                      meta: Optional[Dict[str, Any]] = None) -> str:
    """固定 eval 窓を .pt に保存する。

    引数は (path, windows_dict) または (path, ids, labels, meta) のどちらでも受け付ける。
    """
    if isinstance(windows_or_ids, dict):
        payload = dict(windows_or_ids)
        payload.setdefault("format", EVAL_WINDOWS_FORMAT)
    else:
        payload = {
            "format": EVAL_WINDOWS_FORMAT,
            "ids": torch.as_tensor(windows_or_ids).to(torch.int64).cpu().contiguous(),
            "labels": torch.as_tensor(labels if labels is not None else windows_or_ids).to(torch.int64).cpu().contiguous(),
            "meta": dict(meta or {}),
        }
    d = os.path.dirname(os.path.abspath(path))
    if d:
        os.makedirs(d, exist_ok=True)
    torch.save(payload, path)
    return path


def load_eval_windows(path: str) -> Dict[str, Any]:
    """固定 eval 窓を読み込む。戻り値: {"format","ids","labels","meta"}（CPU テンソル）。"""
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or payload.get("format") != EVAL_WINDOWS_FORMAT:
        raise ValueError(f"not a kouun eval windows file ({EVAL_WINDOWS_FORMAT}): {path}")
    if "ids" not in payload or "labels" not in payload:
        raise ValueError(f"eval windows file is missing ids/labels: {path}")
    return {
        "format": payload["format"],
        "ids": torch.as_tensor(payload["ids"]).to(torch.int64),
        "labels": torch.as_tensor(payload["labels"]).to(torch.int64),
        "meta": dict(payload.get("meta", {}) or {}),
    }


def describe_eval_windows(windows: Dict[str, Any]) -> str:
    ids = windows["ids"]
    meta = windows.get("meta", {})
    return (f"shape={tuple(ids.shape)} sha={eval_windows_sha(windows)} "
            f"seq_len={meta.get('seq_len')} batch={meta.get('batch')} seed={meta.get('seed')}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="孤雲LLM v7 固定 eval 窓 (.pt) の生成")
    p.add_argument("--data", default="data/corpus", help="コーパス (ディレクトリ/JSONL/トークン列 .npy/.json)")
    p.add_argument("--tokenizer", default=None, help="トークナイザ JSON (テキストから作るとき)")
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seed", type=int, default=20261224)
    p.add_argument("--bos-id", type=int, default=0)
    p.add_argument("--out", default=os.path.join("eval", "fixed_eval_windows.pt"))
    args = p.parse_args(argv)

    flat = None
    if os.path.isfile(args.data) and args.data.endswith(".npy"):
        flat = np.load(args.data)
    elif args.tokenizer:
        from tokenizers import Tokenizer
        from kouun.data import build_token_stream, iter_documents
        tok = Tokenizer.from_file(args.tokenizer)
        docs = iter_documents([args.data], verbose=False)
        flat = np.asarray(build_token_stream(docs, tok, bos_id=args.bos_id, eos_id=1, show_progress=False),
                          dtype=np.int64)
    else:
        raise SystemExit("--data には .npy か、--tokenizer と併用するテキスト/JSONL を指定してください")
    windows = make_eval_windows(flat, args.seq_len, args.batch, seed=args.seed, bos_id=args.bos_id)
    save_eval_windows(args.out, windows)
    print(f"[eval-windows] saved {args.out}: {describe_eval_windows(windows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
