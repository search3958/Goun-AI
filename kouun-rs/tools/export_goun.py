#!/usr/bin/env python3
"""孤雲LLM (Goun-AI) バンドル → kouun-rs 独自フォーマット ``.goun`` 変換ツール。

完全に独立したスクリプト (Goun-AI のコードを import しない)。
入力: ``model.safetensors`` + ``config.json`` (+ ``tokenizer.json``)
出力: 1 個の ``.goun`` ファイル (ヘッダー JSON + 64 byte アライン済みテンソル目次 +
      64/4096 byte アライン済み連続データ)。``mmap`` でそのまま推論できる。

量子化モード (``--quant``):
  f32   : そのまま float32 (4 byte/要素)
  f16   : float16 (2 byte/要素)
  q8_0  : 32 要素ブロック量子化。ブロック = [scale fp16 (2B)][int8 × 32] = 34 byte
  q4_0  : 32 要素ブロック量子化。ブロック = [scale fp16 (2B)][nibble × 16 (=32 値)] = 18 byte
          nibble は符号付き 4bit (v = nibble - 8, -8..7)。バイト j の下位 = 要素 j、
          上位 = 要素 j+16。scale = max|x| / 7 (fp16 に丸めた値で量子化する)。

  q8_0 / q4_0 では「2 次元の .weight 行列で最終次元が 32 の倍数」のテンソルだけを量子化し、
  norm / bias / router / conv1d / 最終次元が 32 非倍数の行列 (例 expert_ff=16 の down_proj)
  は f32 のまま保存する (テンソルごとに実際の dtype をヘッダーに記録)。

``.goun`` レイアウト (little-endian):
  [0..8]    magic  b"GOUNRS01"
  [8..12]   version u32 = 1
  [12..16]  header_json_len u32
  [16..24]  data_offset u64 (4096 アライン)
  [24..32]  file_size u64
  [32..40]  n_tensors u64
  [40..64]  reserved (0)
  [64 .. 64+header_json_len]  UTF-8 JSON ヘッダー
  [data_offset ..]            テンソルデータ (各テンソル 64 byte アライン、offset は data_offset 基準)

JSON ヘッダー:
  {
    "format": "goun-rs", "version": 1, "quant": "q4_0",
    "config": { ...config.json... },
    "tokenizer": { ...tokenizer.json... } | null,
    "lm_head_clusters": {"cluster_size": 32, "order": [token id の並び (任意)]} | null,
    "tensors": [ {"name","dtype","shape","offset","nbytes","rows","cols","blocks_per_row"} ... ]
  }

使い方:
  python3 tools/export_goun.py --bundle /workspace/repos/Goun-AI/outputs/demo --out demo.goun --quant q4_0
  python3 tools/export_goun.py --bundle <dir> --out <file.goun> --quant q8_0 --no-clusters --drop-mtp
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

MAGIC = b"GOUNRS01"
VERSION = 1
PREAMBLE_LEN = 64
DATA_ALIGN = 4096
TENSOR_ALIGN = 64
QK = 32
Q8_BLOCK_BYTES = 2 + QK       # 34
Q4_BLOCK_BYTES = 2 + QK // 2  # 18

DTYPE_F32 = "f32"
DTYPE_F16 = "f16"
DTYPE_Q8 = "q8_0"
DTYPE_Q4 = "q4_0"


def align_up(x: int, a: int) -> int:
    return (x + a - 1) // a * a


# ---------------------------------------------------------------------------
# fp16 (numpy と bit 完全一致のスカラー変換)
# ---------------------------------------------------------------------------
def f32_to_f16_bits(x: float) -> int:
    return int(np.float16(x).view(np.uint16))


def f16_bits_to_f32(bits: int) -> float:
    return float(np.array([bits], dtype=np.uint16).view(np.float16)[0])


# ---------------------------------------------------------------------------
# 量子化 / 逆量子化
# ---------------------------------------------------------------------------
def quantize_q8_0_rowwise(arr: np.ndarray) -> bytes:
    """arr: [R, C] float32, C % 32 == 0 → q8_0 ブロック列 (行ごと)。"""
    r, c = arr.shape
    assert c % QK == 0, f"q8_0 requires last dim %32==0, got shape {arr.shape}"
    x = np.ascontiguousarray(arr, dtype=np.float32).reshape(r, c // QK, QK)
    amax = np.max(np.abs(x), axis=-1)                     # [R, nb]
    scale = (amax / 127.0).astype(np.float16)
    d = scale.astype(np.float32)                          # [R, nb] fp16 に丸めた実スケール
    safe_d = np.where(d == 0.0, 1.0, d)
    q = np.rint(x / safe_d[..., None])
    q = np.clip(q, -127, 127).astype(np.int8)
    q = np.where(d[..., None] == 0.0, np.zeros_like(q), q)
    out = np.empty((r, c // QK, Q8_BLOCK_BYTES), dtype=np.uint8)
    out[..., 0:2] = scale.view(np.uint16).astype("<u2").view(np.uint8).reshape(r, c // QK, 2)
    out[..., 2:] = q.view(np.uint8)
    return out.tobytes()


def quantize_q4_0_rowwise(arr: np.ndarray) -> bytes:
    """arr: [R, C] float32, C % 32 == 0 → q4_0 ブロック列 (行ごと)。

    nibble = q + 8 (q ∈ -8..7)。バイト j の下位 nibble = 要素 j (0..15)、
    上位 nibble = 要素 j+16 (16..31)。
    """
    r, c = arr.shape
    assert c % QK == 0, f"q4_0 requires last dim %32==0, got shape {arr.shape}"
    x = np.ascontiguousarray(arr, dtype=np.float32).reshape(r, c // QK, QK)
    amax = np.max(np.abs(x), axis=-1)
    scale = (amax / 7.0).astype(np.float16)
    d = scale.astype(np.float32)
    safe_d = np.where(d == 0.0, 1.0, d)
    q = np.rint(x / safe_d[..., None])
    q = np.clip(q, -8, 7).astype(np.int32)
    q = np.where(d[..., None] == 0.0, np.zeros_like(q), q)
    nib = (q + 8).astype(np.uint8)                        # 0..15
    lo = nib[..., :16] & 0x0F
    hi = nib[..., 16:] & 0x0F
    packed = (lo | (hi << 4)).astype(np.uint8)            # [R, nb, 16]
    out = np.empty((r, c // QK, Q4_BLOCK_BYTES), dtype=np.uint8)
    out[..., 0:2] = scale.view(np.uint16).astype("<u2").view(np.uint8).reshape(r, c // QK, 2)
    out[..., 2:] = packed
    return out.tobytes()


def dequantize_q8_0(data: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    rows = int(np.prod(shape[:-1])) if len(shape) > 1 else 1
    cols = int(shape[-1])
    nb = cols // QK
    raw = np.frombuffer(data, dtype=np.uint8).reshape(rows, nb, Q8_BLOCK_BYTES)
    scale = raw[..., 0:2].copy().reshape(rows * nb, 2).view("<u2").view(np.float16).reshape(rows, nb)
    scale = scale.astype(np.float32)[..., None]
    q = raw[..., 2:].copy().view(np.int8).astype(np.float32)
    return (q * scale).reshape(shape)


def dequantize_q4_0(data: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    rows = int(np.prod(shape[:-1])) if len(shape) > 1 else 1
    cols = int(shape[-1])
    nb = cols // QK
    raw = np.frombuffer(data, dtype=np.uint8).reshape(rows, nb, Q4_BLOCK_BYTES)
    scale = raw[..., 0:2].copy().reshape(rows * nb, 2).view("<u2").view(np.float16).reshape(rows, nb)
    scale = scale.astype(np.float32)[..., None]
    packed = raw[..., 2:]
    lo = (packed & 0x0F).astype(np.int32) - 8
    hi = ((packed >> 4) & 0x0F).astype(np.int32) - 8
    vals = np.concatenate([lo, hi], axis=-1).astype(np.float32)  # [rows, nb, 32]
    return (vals * scale).reshape(shape)


def dequantize_tensor(dtype: str, data: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    if dtype == DTYPE_F32:
        return np.frombuffer(data, dtype="<f4").reshape(shape).astype(np.float32)
    if dtype == DTYPE_F16:
        return np.frombuffer(data, dtype="<f2").reshape(shape).astype(np.float32)
    if dtype == DTYPE_Q8:
        return dequantize_q8_0(data, shape)
    if dtype == DTYPE_Q4:
        return dequantize_q4_0(data, shape)
    raise ValueError(f"unknown dtype: {dtype}")


# ---------------------------------------------------------------------------
# テンソルごとの量子化可否
# ---------------------------------------------------------------------------
def should_quantize(name: str, shape: List[int]) -> bool:
    if len(shape) != 2:
        return False
    if shape[-1] % QK != 0:
        return False
    if not name.endswith(".weight"):
        return False
    if "norm" in name:
        return False
    if ".router." in name:
        return False
    return True


def encode_tensor(name: str, arr: np.ndarray, quant: str) -> Tuple[bytes, str]:
    """arr (float32) → (bytes, 実際の dtype)"""
    shape = list(arr.shape)
    if quant == DTYPE_F32:
        return np.ascontiguousarray(arr, dtype="<f4").tobytes(), DTYPE_F32
    if quant == DTYPE_F16:
        return np.ascontiguousarray(arr, dtype=np.float16).astype("<f2").tobytes(), DTYPE_F16
    if quant in (DTYPE_Q8, DTYPE_Q4):
        if not should_quantize(name, shape):
            return np.ascontiguousarray(arr, dtype="<f4").tobytes(), DTYPE_F32
        if quant == DTYPE_Q8:
            return quantize_q8_0_rowwise(arr), DTYPE_Q8
        return quantize_q4_0_rowwise(arr), DTYPE_Q4
    raise ValueError(f"unknown quant mode: {quant}")


# ---------------------------------------------------------------------------
# safetensors 読み込み (safetensors パッケージがあれば使用、無ければ自前パース)
# ---------------------------------------------------------------------------
def load_safetensors(path: str) -> Dict[str, np.ndarray]:
    try:
        from safetensors.numpy import load_file
        return {k: np.asarray(v, dtype=np.float32) for k, v in load_file(path).items()}
    except Exception:
        pass
    # fallback: 自前パース (F32 のみ対応)
    with open(path, "rb") as f:
        raw = f.read()
    hlen = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8:8 + hlen].decode("utf-8"))
    base = 8 + hlen
    out: Dict[str, np.ndarray] = {}
    for k, meta in header.items():
        if k == "__metadata__":
            continue
        dt = meta["dtype"]
        shape = meta["shape"]
        start, end = meta["data_offsets"]
        if dt != "F32":
            raise ValueError(f"unsupported safetensors dtype {dt} for {k}")
        out[k] = np.frombuffer(raw[base + start: base + end], dtype="<f4").reshape(shape).astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# メイン変換
# ---------------------------------------------------------------------------
def export_goun(
    config_path: str,
    weights_path: str,
    tokenizer_path: Optional[str],
    out_path: str,
    quant: str = "q4_0",
    clusters: bool = True,
    cluster_size: int = 32,
    drop_mtp: bool = False,
    verbose: bool = True,
) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    tokenizer = None
    if tokenizer_path and os.path.exists(tokenizer_path):
        with open(tokenizer_path, "r", encoding="utf-8") as f:
            tokenizer = json.load(f)

    weights = load_safetensors(weights_path)
    if drop_mtp:
        weights = {k: v for k, v in weights.items() if not k.startswith("mtp.")}

    # 並び順: 名前昇順 (決定的)
    names = sorted(weights.keys())
    items: List[Tuple[str, bytes, str, List[int]]] = []
    for name in names:
        arr = np.ascontiguousarray(weights[name], dtype=np.float32)
        data, actual_dtype = encode_tensor(name, arr, quant)
        items.append((name, data, actual_dtype, list(arr.shape)))

    # lm_head (tied embed) の行ノルム (量子化後の実データから計算) → 厳密な枝刈り境界に使う
    row_norms_entry = None
    if "embed_tokens.weight" in weights:
        for (name, data, dt, shape) in items:
            if name == "embed_tokens.weight" and len(shape) == 2:
                deq = dequantize_tensor(dt, data, tuple(shape))
                rn = np.sqrt((deq.astype(np.float64) ** 2).sum(axis=1)).astype(np.float32)
                rn_bytes = np.ascontiguousarray(rn, dtype="<f4").tobytes()
                row_norms_entry = ("embed_tokens.weight.row_norms", rn_bytes, DTYPE_F32, [shape[0]])
                break

    tensors_meta: List[Dict[str, Any]] = []
    blobs: List[bytes] = []

    def add_tensor(name: str, data: bytes, dt: str, shape: List[int]) -> None:
        offset = 0
        for b in blobs:
            offset = align_up(offset + len(b), TENSOR_ALIGN)
        meta: Dict[str, Any] = {
            "name": name,
            "dtype": dt,
            "shape": shape,
            "offset": offset,
            "nbytes": len(data),
        }
        if dt in (DTYPE_Q8, DTYPE_Q4) and len(shape) == 2:
            meta["rows"] = shape[0]
            meta["cols"] = shape[1]
            meta["blocks_per_row"] = shape[1] // QK
        tensors_meta.append(meta)
        blobs.append(data)

    for (name, data, dt, shape) in items:
        add_tensor(name, data, dt, shape)
    if row_norms_entry is not None:
        add_tensor(*row_norms_entry)

    data_bytes = bytearray()
    for i, b in enumerate(blobs):
        pad = align_up(len(data_bytes), TENSOR_ALIGN) - len(data_bytes)
        data_bytes.extend(b"\x00" * pad)
        data_bytes.extend(b)

    lm_head_clusters = None
    if clusters:
        vocab = int(config.get("vocab_size", 0))
        if vocab > 0:
            # 既定は id 順 (BPE 語彙はほぼ頻度順)。任意順にしたい場合はヘッダーの order を差し替え可能。
            lm_head_clusters = {"cluster_size": int(cluster_size), "order": list(range(vocab))}

    header = {
        "format": "goun-rs",
        "version": VERSION,
        "quant": quant,
        "config": config,
        "tokenizer": tokenizer,
        "lm_head_clusters": lm_head_clusters,
        "tensors": tensors_meta,
    }
    header_bytes = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    header_len = len(header_bytes)
    if header_len > 0xFFFFFFFF:
        raise ValueError("header too large")
    data_offset = align_up(PREAMBLE_LEN + header_len, DATA_ALIGN)
    total_size = data_offset + len(data_bytes)

    preamble = bytearray(PREAMBLE_LEN)
    preamble[0:8] = MAGIC
    struct.pack_into("<I", preamble, 8, VERSION)
    struct.pack_into("<I", preamble, 12, header_len)
    struct.pack_into("<Q", preamble, 16, data_offset)
    struct.pack_into("<Q", preamble, 24, total_size)
    struct.pack_into("<Q", preamble, 32, len(tensors_meta))

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tmp = out_path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(preamble)
        f.write(header_bytes)
        pad = data_offset - PREAMBLE_LEN - header_len
        f.write(b"\x00" * pad)
        f.write(data_bytes)
    os.replace(tmp, out_path)

    dtype_counts: Dict[str, int] = {}
    for t in tensors_meta:
        dtype_counts[t["dtype"]] = dtype_counts.get(t["dtype"], 0) + 1
    info = {
        "out": out_path,
        "quant": quant,
        "tensors": len(tensors_meta),
        "dtype_counts": dtype_counts,
        "header_bytes": header_len,
        "data_offset": data_offset,
        "data_bytes": len(data_bytes),
        "file_bytes": total_size,
    }
    if verbose:
        print(f"[export_goun] {os.path.basename(out_path)}: {total_size:,} bytes "
              f"({total_size / 1e6:.2f} MB)  quant={quant}  tensors={len(tensors_meta)} "
              f"dtypes={dtype_counts}  header={header_len:,}B  data_offset={data_offset:,}")
    return info


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="孤雲LLM バンドル → .goun (kouun-rs 独自形式)")
    p.add_argument("--bundle", type=str, default=None, help="config.json / model.safetensors / tokenizer.json があるフォルダ")
    p.add_argument("--config", type=str, default=None, help="config.json (--bundle の代わり)")
    p.add_argument("--weights", type=str, default=None, help="model.safetensors (--bundle の代わり)")
    p.add_argument("--tokenizer", type=str, default=None, help="tokenizer.json (省略時は --bundle 内を探す)")
    p.add_argument("--no-tokenizer", action="store_true", help="tokenizer.json を埋め込まない")
    p.add_argument("--out", type=str, required=True, help="出力 .goun パス")
    p.add_argument("--quant", type=str, default="q4_0", choices=["f32", "f16", "q8_0", "q4_0"])
    p.add_argument("--no-clusters", action="store_true", help="lm_head クラスタテーブルを入れない")
    p.add_argument("--cluster-size", type=int, default=32)
    p.add_argument("--drop-mtp", action="store_true", help="mtp.* テンソルを書き出さない")
    p.add_argument("--json-out", type=str, default=None, help="変換情報を JSON で保存")
    args = p.parse_args(argv)

    if args.bundle:
        cfg_path = args.config or os.path.join(args.bundle, "config.json")
        w_path = args.weights or os.path.join(args.bundle, "model.safetensors")
        tok_path = args.tokenizer or os.path.join(args.bundle, "tokenizer.json")
    else:
        if not args.config or not args.weights:
            p.error("--bundle か (--config と --weights) のどちらかが必要です")
        cfg_path, w_path, tok_path = args.config, args.weights, args.tokenizer or ""
    if args.no_tokenizer:
        tok_path = None

    info = export_goun(cfg_path, w_path, tok_path, args.out, quant=args.quant,
                       clusters=not args.no_clusters, cluster_size=args.cluster_size,
                       drop_mtp=args.drop_mtp)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(info, f, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
