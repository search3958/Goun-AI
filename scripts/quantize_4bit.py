#!/usr/bin/env python3
"""4bit（グループ単位 INT4 対称量子化）PTQ ユーティリティ — pure PyTorch・外部依存なし。

保存済み FP16 `model.safetensors` の 2D 線形層重み（attention / SSM / MoE / MTP の行列）を
グループ単位（既定 group_size=128）で INT4 パッキングし、サイズを約 1/4 に圧縮する。
embedding / norm / router / bias / SSM 統計 / 1D テンソルはそのまま（FP16 等）保持する。

使い方:
  python scripts/quantize_4bit.py --bundle outputs/kouun-0.05b
  python scripts/quantize_4bit.py --bundle outputs/kouun-0.05b --out outputs/kouun-0.05b/model-4bit.safetensors --verify
  python scripts/quantize_4bit.py --bundle outputs/kouun-0.05b --dequantized-out /tmp/model-4bit-restored.safetensors

出力の safetensors には量子化したキーについて
  <key>.q4_packed  (uint8: 2 ニブル = 2 重み)
  <key>.q4_scale   (float16: グループごとの scale)
と、メタデータ JSON `<key>.q4_meta` はファイル横の sidecar dict には入れられないので
safetensors の metadata（JSON 文字列）に ``quantized_keys`` として保存する。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, Tuple

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# 量子化しないキー（部分一致）
_KEEP_SUBSTRINGS = (
    "embed_tokens", "lm_head", "e_score_correction_bias", "router",
    "norm", "sink_logits", "dt_bias", "A_log", ".D", "e_score_correction",
    "q4_meta",
)
# v6 --mixed-fp16: INT4 にせず FP16 で維持するキー (embedding / router / RMSNorm)
_MIXED_FP16_SUBSTRINGS = ("embed_tokens", "lm_head", "router", "norm")


def should_keep_fp16(key: str, tensor: torch.Tensor) -> bool:
    """--mixed-fp16 で FP16 のまま維持する (量子化しない) テンソルか。"""
    if not tensor.is_floating_point():
        return False
    lk = key.lower()
    if "e_score_correction_bias" in lk:
        return False          # ルーター負荷分散バイアスは FP32 のまま
    return any(s in lk for s in _MIXED_FP16_SUBSTRINGS)


def should_quantize(key: str, tensor: torch.Tensor) -> bool:
    """このテンソルを INT4 量子化の対象にするか（2D の線形重みだけ）。"""
    if tensor.ndim != 2 or not tensor.is_floating_point():
        return False
    lk = key.lower()
    if lk.endswith(".q4_packed") or lk.endswith(".q4_scale"):
        return False
    if any(s.lower() in lk for s in _KEEP_SUBSTRINGS):
        return False
    if tensor.numel() < 256:
        return False
    return True


def pack_int4(tensor: torch.Tensor, group_size: int = 128) -> Tuple[torch.Tensor, torch.Tensor]:
    """tensor [R, C] → (packed uint8 [Np/2], scale fp16 [n_groups])。"""
    w = tensor.detach().float().reshape(-1)
    n = w.numel()
    gs = int(group_size)
    n_groups = (n + gs - 1) // gs
    pad = n_groups * gs - n
    if pad:
        w = torch.cat([w, torch.zeros(pad)])
    wg = w.view(n_groups, gs)
    amax = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = (amax / 7.0).to(torch.float16)
    q = torch.round(wg / scale.float()).clamp(-8, 7).to(torch.int8)   # [n_groups, gs]
    qf = q.reshape(-1)
    if qf.numel() % 2 == 1:
        qf = torch.cat([qf, torch.zeros(1, dtype=torch.int8)])
    lo = (qf[0::2].to(torch.int16) & 0xF).to(torch.uint8)
    hi = (qf[1::2].to(torch.int16) & 0xF).to(torch.uint8)
    packed = (lo | (hi << 4)).contiguous()
    return packed, scale.reshape(-1).contiguous()


def unpack_int4(packed: torch.Tensor, scale: torch.Tensor, shape, group_size: int = 128,
                dtype: torch.dtype = torch.float16) -> torch.Tensor:
    """pack_int4 の逆変換（再展開）。"""
    lo = (packed & 0xF).to(torch.int8)
    hi = ((packed >> 4) & 0xF).to(torch.int8)
    lo = torch.where(lo >= 8, lo - 16, lo)
    hi = torch.where(hi >= 8, hi - 16, hi)
    q = torch.stack([lo, hi], dim=-1).reshape(-1)
    gs = int(group_size)
    n = 1
    for s in shape:
        n *= int(s)
    n_groups = scale.numel()
    q = q[:n_groups * gs].view(n_groups, gs).float()
    w = (q * scale.float().unsqueeze(-1)).reshape(-1)[:n]
    return w.reshape(shape).to(dtype)


def quantize_state_dict(sd: Dict[str, torch.Tensor], group_size: int = 128,
                        mixed_fp16: bool = False):
    """state_dict を量子化して (new_sd, meta) を返す。

    v6 ``mixed_fp16=True``: 量子化対象 (attention/SSM/MoE/MTP の 2D 線形重み) は INT4 グループ量子化し、
    embedding / router / RMSNorm は FP16 のまま維持する (重みサイズと誤差を実測して出力)。
    """
    out: Dict[str, torch.Tensor] = {}
    meta: Dict[str, dict] = {}
    kept_fp16: list = []
    for k, v in sd.items():
        t = v.detach().cpu().contiguous()
        if should_quantize(k, t):
            packed, scale = pack_int4(t, group_size=group_size)
            out[f"{k}.q4_packed"] = packed
            out[f"{k}.q4_scale"] = scale
            meta[k] = {"shape": list(t.shape), "orig_dtype": str(t.dtype).replace("torch.", ""),
                       "group_size": int(group_size), "numel": int(t.numel())}
        else:
            if mixed_fp16 and should_keep_fp16(k, t):
                t = t.to(torch.float16)
                kept_fp16.append(k)
            out[k] = t
    if mixed_fp16:
        meta["__mixed_fp16_kept__"] = kept_fp16  # type: ignore[assignment]
    return out, meta


def _split_mixed_meta(meta: dict):
    kept = meta.get("__mixed_fp16_kept__", []) if isinstance(meta, dict) else []
    qmeta = {k: v for k, v in meta.items() if not k.startswith("__")}
    return qmeta, kept


def dequantize_state_dict(qsd: Dict[str, torch.Tensor], meta: Dict[str, dict]) -> Dict[str, torch.Tensor]:
    qmeta, _kept = _split_mixed_meta(meta)
    sd: Dict[str, torch.Tensor] = {}
    for k, v in qsd.items():
        if k.endswith(".q4_packed") or k.endswith(".q4_scale"):
            continue
        sd[k] = v
    for k, m in qmeta.items():
        packed = qsd[f"{k}.q4_packed"]
        scale = qsd[f"{k}.q4_scale"]
        dtype_name = m.get("orig_dtype", "float16")
        dtype = getattr(torch, dtype_name, torch.float16)
        sd[k] = unpack_int4(packed, scale, m["shape"], group_size=m["group_size"], dtype=dtype)
    return sd


def quantization_report(orig: Dict[str, torch.Tensor], restored: Dict[str, torch.Tensor],
                        meta: Dict[str, dict]) -> dict:
    qmeta, _kept = _split_mixed_meta(meta)
    max_abs = 0.0
    max_rel = 0.0
    for k in qmeta:
        a = orig[k].float()
        b = restored[k].float()
        diff = (a - b).abs()
        max_abs = max(max_abs, float(diff.max().item()))
        denom = a.abs().mean().clamp(min=1e-8).item()
        max_rel = max(max_rel, float(diff.mean().item()) / denom)
    return {"quantized_tensors": len(qmeta), "max_abs_error": max_abs, "mean_abs_rel_error": max_rel}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="孤雲LLM 4bit PTQ (グループ単位 INT4 パッキング)")
    p.add_argument("--bundle", required=True, help="FP16 model.safetensors があるバンドルフォルダ")
    p.add_argument("--weights", default=None, help="入力 safetensors (既定 <bundle>/model.safetensors)")
    p.add_argument("--out", default=None, help="出力 4bit safetensors (既定 <bundle>/model-4bit.safetensors)")
    p.add_argument("--group-size", type=int, default=None,
                   help="1 グループの重み数 (未指定: 通常 128 / --mixed-fp16 は 64)")
    p.add_argument("--mixed-fp16", action="store_true",
                   help="v6: INT4 (group 64) + embedding/router/RMSNorm を FP16 維持する混合量子化 (サイズと誤差を出力)")
    p.add_argument("--verify", action="store_true", help="再展開して元の重みとの誤差を検証する")
    p.add_argument("--dequantized-out", default=None, help="再展開した重みを safetensors に書き出す (検証用)")
    args = p.parse_args(argv)
    group_size = int(args.group_size) if args.group_size is not None else (64 if args.mixed_fp16 else 128)

    src = args.weights or os.path.join(args.bundle, "model.safetensors")
    if not os.path.exists(src):
        print(f"エラー: 入力が見つかりません: {src}", file=sys.stderr)
        return 1
    if not src.endswith(".safetensors"):
        print("エラー: --weights は safetensors ファイルを指定してください", file=sys.stderr)
        return 1
    out_path = args.out or os.path.join(os.path.dirname(os.path.abspath(src)),
                                        "model-4bit-mixed-fp16.safetensors" if args.mixed_fp16 else "model-4bit.safetensors")

    from safetensors.torch import load_file, save_file
    sd = load_file(src, device="cpu")
    qsd, meta = quantize_state_dict(sd, group_size=group_size, mixed_fp16=bool(args.mixed_fp16))
    qmeta, kept_fp16 = _split_mixed_meta(meta)
    save_file(qsd, out_path, metadata={
        "format": "pt", "quantization": "int4_groupwise_mixed_fp16" if args.mixed_fp16 else "int4_groupwise",
        "group_size": str(group_size), "mixed_fp16": "true" if args.mixed_fp16 else "false",
        "quantized_keys": json.dumps(meta, ensure_ascii=False),
    })
    orig_bytes = os.path.getsize(src)
    new_bytes = os.path.getsize(out_path)
    print(f"入力: {src} ({orig_bytes:,} bytes)")
    print(f"出力: {out_path} ({new_bytes:,} bytes)")
    print(f"圧縮率: {new_bytes / max(1, orig_bytes):.3f} ({orig_bytes / max(1, new_bytes):.2f}x)  "
          f"量子化テンソル数: {len(qmeta)} / 全体 {len(sd)}" + (f"  mixed_fp16維持: {len(kept_fp16)} tensors" if args.mixed_fp16 else ""))

    if args.verify or args.dequantized_out or args.mixed_fp16:
        restored = dequantize_state_dict(qsd, meta)
        rep = quantization_report(sd, restored, meta)
        print(f"再展開検証: max_abs_error={rep['max_abs_error']:.5f}  "
              f"mean_abs_rel_error={rep['mean_abs_rel_error']:.5f}  ({rep['quantized_tensors']} tensors)")
        if args.mixed_fp16:
            print(f"mixed-fp16: group_size={group_size} / embedding・router・RMSNorm は FP16 維持 ({len(kept_fp16)} tensors) / "
                  f"重みサイズ {orig_bytes:,} → {new_bytes:,} bytes ({new_bytes / max(1, orig_bytes) * 100:.1f}%)")
        if args.dequantized_out:
            save_file(restored, args.dequantized_out, metadata={"format": "pt", "dequantized_from": os.path.basename(out_path)})
            print(f"再展開ファイル: {args.dequantized_out} ({os.path.getsize(args.dequantized_out):,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
