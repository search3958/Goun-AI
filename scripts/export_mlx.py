#!/usr/bin/env python3
"""孤雲LLM v6 — safetensors → MLX 形式変換 (INT4 量子化対応)。

PyTorch バンドル (config.json / tokenizer.json / model.safetensors) を
MLX 推論 (scripts/chat_mlx.py) 用のフォルダへ変換します。

- 量子化なし: 重みを指定 dtype (既定 float16) にキャストして model.safetensors に保存
  (この経路は MLX 未導入の Linux でも動作し、--verify で値の一致を検証できる)
- ``--quantize int4``: 2D 線形重みを MLX ``mx.quantize`` (group_size=64, bits=4) で
  INT4 量子化し、embedding / router / RMSNorm は FP16 のまま維持する。
  **MLX が必要** (未導入なら明確な導入手順を表示して exit code 2)。

使い方:
  python scripts/export_mlx.py --bundle outputs/kouun-0.1b --out outputs/kouun-0.1b-mlx --verify
  python scripts/export_mlx.py --bundle outputs/kouun-0.1b --out outputs/kouun-0.1b-mlx-int4 \\
      --quantize int4 --group-size 64
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from typing import Dict, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch  # noqa: E402

from kouun.mlx_model import MLX_AVAILABLE, MLX_INSTALL_HELP  # noqa: E402

_DTYPE_MAP = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}
#: MLX でも FP32 のまま維持する小さいテンソル (ルーター補正バイアス・SSM 統計)
_FP32_KEEP = ("e_score_correction_bias", "dt_bias", "a_log")


def _keep_fp32(key: str) -> bool:
    lk = key.lower()
    if lk.endswith(".d") or "sink_logits" in lk:
        return True
    return any(s in lk for s in _FP32_KEEP)


def convert_state_dict(sd: Dict[str, torch.Tensor], dtype: str = "float16") -> Dict[str, torch.Tensor]:
    """PyTorch state_dict を MLX バンドル用に整える。

    - tied な ``lm_head.weight`` は embed_tokens と共有なので保存しない
    - 浮動小数は dtype へキャスト、ただし小さい FP32 必須テンソルは FP32 維持
    """
    dt = _DTYPE_MAP.get(str(dtype), torch.float16)
    out: Dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if k == "lm_head.weight":
            continue
        t = v.detach().cpu().contiguous()
        if t.is_floating_point():
            if _keep_fp32(k):
                t = t.float()
            else:
                t = t.to(dt)
        out[k] = t
    return out


def quantize_state_dict_mlx(sd: Dict[str, torch.Tensor], group_size: int = 64,
                            bits: int = 4) -> Tuple[Dict[str, object], Dict[str, dict]]:
    """2D 線形重みを MLX INT4 量子化する (MLX 必須)。embedding/router/norm は FP16 維持。"""
    if not MLX_AVAILABLE:
        raise RuntimeError(MLX_INSTALL_HELP)
    import mlx.core as mx  # type: ignore
    from scripts.quantize_4bit import should_quantize

    out: Dict[str, object] = {}
    meta: Dict[str, dict] = {}
    for k, v in sd.items():
        t = v.detach().cpu().contiguous()
        if should_quantize(k, t):
            arr = mx.array(t.float().numpy())
            wq, scales, biases = mx.quantize(arr, group_size=int(group_size), bits=int(bits))
            mx.eval(wq, scales, biases)
            out[k] = wq
            base = k[:-len(".weight")] if k.endswith(".weight") else k
            out[base + ".scales"] = scales
            out[base + ".biases"] = biases
            meta[k] = {"group_size": int(group_size), "bits": int(bits),
                       "shape": list(t.shape)}
        else:
            # memoryview 経由ではなく numpy を介さず array 化 (bfloat16 対応のため .float() でなく view 保持)
            arr = mx.array(t.numpy()) if t.dtype != torch.bfloat16 else mx.array(t.float().numpy()).astype(mx.bfloat16)
            out[k] = arr
    return out, meta


def export_mlx(bundle_dir: str, out_dir: str, dtype: str = "float16",
               quantize: Optional[str] = None, group_size: int = 64, bits: int = 4,
               verify: bool = True, verbose: bool = True) -> dict:
    """PyTorch バンドルを MLX バンドルへ変換してレポート dict を返す。"""
    src_w = os.path.join(bundle_dir, "model.safetensors")
    if not os.path.exists(src_w):
        raise FileNotFoundError(f"model.safetensors が見つかりません: {src_w}")
    with open(os.path.join(bundle_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    from safetensors.torch import load_file, save_file
    sd = load_file(src_w, device="cpu")
    converted = convert_state_dict(sd, dtype=dtype)
    os.makedirs(out_dir, exist_ok=True)

    report: Dict[str, object] = {
        "bundle": bundle_dir, "out": out_dir, "dtype": dtype,
        "quantize": quantize or "none", "group_size": int(group_size), "bits": int(bits),
    }
    qmeta: Dict[str, dict] = {}
    if quantize and quantize != "none":
        if str(quantize) != "int4":
            raise ValueError(f"unknown quantize mode: {quantize!r} (int4 | none)")
        qsd, qmeta = quantize_state_dict_mlx(converted, group_size=group_size, bits=bits)
        import mlx.core as mx  # type: ignore
        wpath = os.path.join(out_dir, "model.safetensors")
        mx.save_safetensors(wpath, qsd, metadata={"format": "mlx", "quantization": "int4"})
        report["quantized_tensors"] = len(qmeta)
    else:
        wpath = os.path.join(out_dir, "model.safetensors")
        save_file(converted, wpath, metadata={"format": "mlx", "dtype": dtype})
    # config / tokenizer をコピー
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
        f.write("\n")
    tok_src = os.path.join(bundle_dir, "tokenizer.json")
    if os.path.exists(tok_src):
        shutil.copyfile(tok_src, os.path.join(out_dir, "tokenizer.json"))
    mlx_meta = {
        "format": "mlx", "dtype": dtype, "exported_at": datetime.now(timezone.utc).isoformat(),
        "source_bundle": os.path.abspath(bundle_dir),
        "quantization": (None if not quantize or quantize == "none"
                         else {"type": "int4", "group_size": int(group_size), "bits": int(bits)}),
        "quantized": qmeta,
        "note": "chat_mlx.py で読み込む。実機 M2 Pro での tok/s は未計測 (Linux sandbox では MLX 不可)。",
    }
    with open(os.path.join(out_dir, "mlx_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(mlx_meta, f, ensure_ascii=False, indent=2)
        f.write("\n")

    src_bytes = os.path.getsize(src_w)
    out_bytes = os.path.getsize(wpath)
    report.update({"src_bytes": src_bytes, "out_bytes": out_bytes,
                   "ratio": round(out_bytes / max(1, src_bytes), 4),
                   "weights_path": wpath, "num_tensors": len(converted)})
    if verify and (not quantize or quantize == "none"):
        reloaded = load_file(wpath, device="cpu")
        max_diff = 0.0
        for k, v in converted.items():
            r = reloaded.get(k)
            if r is None:
                max_diff = float("inf")
                break
            if v.is_floating_point():
                d = (v.float() - r.float()).abs().max().item()
            else:
                d = float((v != r).any().item())
            max_diff = max(max_diff, float(d))
        report["verify_max_abs_diff"] = max_diff
        report["verify_ok"] = bool(max_diff == 0.0)
    if verbose:
        print(f"[export_mlx] {bundle_dir} → {out_dir}")
        print(f"  dtype={dtype} quantize={report['quantize']} tensors={len(converted)} "
              f"size {src_bytes:,} → {out_bytes:,} bytes ({report['ratio'] * 100:.1f}%)")
        if "verify_ok" in report:
            print(f"  verify: max_abs_diff={report['verify_max_abs_diff']} ok={report['verify_ok']}")
        if qmeta:
            print(f"  int4 quantized tensors: {len(qmeta)} (group_size={group_size}, bits={bits}; "
                  "embedding/router/norm は FP16 維持)")
    return report


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="孤雲LLM v6 MLX 形式エクスポート (safetensors → MLX, INT4 対応)")
    p.add_argument("--bundle", required=True, help="PyTorch バンドル (config.json + model.safetensors)")
    p.add_argument("--out", required=True, help="出力 MLX バンドルフォルダ")
    p.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    p.add_argument("--quantize", default="none", choices=["none", "int4"],
                   help="int4: MLX mx.quantize (group_size=64) で重みを INT4 化 (要 mlx)")
    p.add_argument("--group-size", type=int, default=64)
    p.add_argument("--bits", type=int, default=4, choices=[4])
    p.add_argument("--no-verify", action="store_true")
    args = p.parse_args(argv)
    try:
        export_mlx(args.bundle, args.out, dtype=args.dtype, quantize=args.quantize,
                   group_size=args.group_size, bits=args.bits, verify=not args.no_verify)
    except RuntimeError as e:
        if "MLX" in str(e) or "mlx" in str(e):
            print(str(e), file=sys.stderr)
            return 2
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
