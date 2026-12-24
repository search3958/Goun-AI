#!/usr/bin/env python3
"""孤雲LLM v8 — 理論 VRAM 試算と T4×2 向け推奨設定、30GB コーパスの所要時間試算。

「理論 VRAM」は次の要素を足し合わせた *概算* です（実測ではなく設計値）。

  weights     : 学習時のマスタ重み FP32 (= params × 4 bytes; AMP でも重みは FP32 保持)
  grads       : 勾配 FP32 (= params × 4 bytes)
  optimizer   : AdamW 状態 (32bit=8 B/param, 16bit=4 B/param, 8bit≈2.03 B/param)
  activations : 活性キャッシュ。v7 実測 (0.1b, mb32, seq256, no-ckpt, T4 15GB で peak 10.84GB)
                に合わせたキャリブレーション係数 ACT_FACTOR=96 (FP16 要素 / (token·layer·d))。
                gradient checkpointing では 1 層分の再計算 + 層境界 (2 要素/d/層) だけ保持。
  workspace   : chunked CE の logits 作業領域 + 固定オーバーヘッド 0.35 GiB。

T4 の VRAM は 15.36 GiB/枚。余裕を見るため推奨判定は 0.90 × 15.36 GiB 以下。

使い方:
  python scripts/vram_estimate.py
  python scripts/vram_estimate.py --preset 0.25b --micro-batch 16 --seq-len 512 --grad-checkpoint --optimizer-bits 8
  python scripts/vram_estimate.py --gb 30 --json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from kouun.config import KouunConfig  # noqa: E402
from kouun.model import count_kouun_parameters  # noqa: E402
from kouun.optim import LowMemoryAdamW  # noqa: E402

GIB = 1024 ** 3
T4_VRAM_GIB = 15.36
SAFE_FRACTION = 0.90
ACT_FACTOR = 96.0          # v7 実測キャリブレーション (FP16 要素 / token·layer·d)
FIXED_WORKSPACE_GIB = 0.35
CE_CHUNK_TOKENS = 1024


def _routing_buffers(cfg: KouunConfig) -> int:
    n_experts = cfg.n_lora_experts if cfg.moe_mode == "lora" else cfg.n_routed_experts
    return int(cfg.n_layers) * int(n_experts)


def estimate_vram(cfg: KouunConfig, micro_batch: int, seq_len: int,
                  grad_checkpoint: bool = False, optimizer_bits: int = 32,
                  optimizer: str = "adamw", vocab_chunk: int = CE_CHUNK_TOKENS) -> Dict[str, object]:
    """理論 VRAM (bytes / GiB) の内訳と T4 収容可否を返す。"""
    design = count_kouun_parameters(cfg)
    trainable = int(design["total"]) - _routing_buffers(cfg)
    if optimizer == "adamw":
        opt_bpp = LowMemoryAdamW.bytes_per_param(int(optimizer_bits))
    else:
        # Muon の AdamW 側も既定 FP32 状態 (32bit 相当)
        opt_bpp = 8.0
    weights_b = trainable * 4
    grads_b = trainable * 4
    optim_b = int(trainable * opt_bpp)

    tokens = int(micro_batch) * int(seq_len)
    L, d = int(cfg.n_layers), int(cfg.d_model)
    if grad_checkpoint:
        # 1 層分の再計算ピーク + 層境界の保存 (2 要素/d/層)
        act_elems = tokens * d * (ACT_FACTOR + 2.0 * L)
    else:
        act_elems = tokens * d * ACT_FACTOR * L
    act_b = act_elems * 2  # FP16

    ce_tokens = min(tokens, int(vocab_chunk))
    logits_b = ce_tokens * int(cfg.vocab_size) * 4
    workspace_b = logits_b + int(FIXED_WORKSPACE_GIB * GIB)

    total_b = weights_b + grads_b + optim_b + int(act_b) + workspace_b
    total_gib = total_b / GIB
    limit_gib = T4_VRAM_GIB * SAFE_FRACTION
    return {
        "preset": cfg.name,
        "micro_batch": int(micro_batch),
        "seq_len": int(seq_len),
        "grad_checkpoint": bool(grad_checkpoint),
        "optimizer_bits": int(optimizer_bits),
        "params_total": int(design["total"]),
        "params_active": int(design["active"]),
        "weights_gib": weights_b / GIB,
        "grads_gib": grads_b / GIB,
        "optimizer_gib": optim_b / GIB,
        "activations_gib": act_b / GIB,
        "workspace_gib": workspace_b / GIB,
        "total_gib": total_gib,
        "t4_vram_gib": T4_VRAM_GIB,
        "fits_t4": bool(total_gib <= limit_gib),
        "fits_t4_hard": bool(total_gib <= T4_VRAM_GIB),
        "margin_gib": T4_VRAM_GIB - total_gib,
    }


def recommended_configs() -> List[Dict[str, object]]:
    """0.25b / 0.5b の代表的な T4×2 候補設定。"""
    rows: List[Dict[str, object]] = []
    candidates = [
        ("0.25b", 8, 256, False, 8),
        ("0.25b", 16, 256, False, 8),
        ("0.25b", 16, 512, True, 8),
        ("0.25b", 16, 256, True, 8),
        ("0.25b", 24, 256, True, 8),
        ("0.5b", 8, 512, True, 8),
        ("0.5b", 8, 256, True, 8),
        ("0.5b", 4, 256, False, 8),
        ("0.5b", 16, 512, True, 8),
    ]
    for name, mb, seq, gc, bits in candidates:
        cfg = KouunConfig.from_preset(name)
        rows.append(estimate_vram(cfg, mb, seq, grad_checkpoint=gc, optimizer_bits=bits))
    return rows


def time_estimate(total_gb: float = 30.0, bytes_per_token: float = 3.2,
                  tok_s_range=(11000.0, 15000.0), session_hours: float = 9.0,
                  weekly_quota_hours: float = 30.0) -> Dict[str, object]:
    """30GB 級コーパスを T4×2 で 1 周する現実的な所要時間試算 (正直な幅表示)。"""
    tokens = float(total_gb) * 1e9 / max(1e-9, float(bytes_per_token))
    slow, fast = sorted(tok_s_range)
    hours_slow = tokens / slow / 3600.0
    hours_fast = tokens / fast / 3600.0
    return {
        "total_gb": float(total_gb), "bytes_per_token": float(bytes_per_token),
        "tokens_estimate": tokens,
        "tok_s_range": [slow, fast],
        "hours_range": [hours_fast, hours_slow],
        "days_range": [hours_fast / 24.0, hours_slow / 24.0],
        "kaggle_sessions_9h_range": [hours_fast / session_hours, hours_slow / session_hours],
        "weeks_at_30h_per_week_range": [hours_fast / weekly_quota_hours, hours_slow / weekly_quota_hours],
        "note": ("tok/s は 0.1b 実測 (~30k tok/s) からの概算。0.25b は active 2.8×・総容量 3.4×のため "
                 "実測はさらに下振れし得る。30h/週の Kaggle 無料枠では数週間〜1 か月超かかる。"),
    }


def _print_table(rows: List[Dict[str, object]]) -> None:
    print(f"=== 理論 VRAM 試算 (T4 {T4_VRAM_GIB:.2f} GiB/枚, 安全域 {int(SAFE_FRACTION * 100)}%) ===")
    print(f"{'preset':<7}{'mb':>3}{'seq':>5}{'ckpt':>5}{'optB':>5}  "
          f"{'weight':>7}{'grad':>7}{'optim':>7}{'act':>7}{'work':>7}{'total':>8}  fits")
    for r in rows:
        print(f"{r['preset']:<7}{r['micro_batch']:>3}{r['seq_len']:>5}"
              f"{'on' if r['grad_checkpoint'] else 'off':>5}{r['optimizer_bits']:>5}  "
              f"{r['weights_gib']:>7.2f}{r['grads_gib']:>7.2f}{r['optimizer_gib']:>7.2f}"
              f"{r['activations_gib']:>7.2f}{r['workspace_gib']:>7.2f}{r['total_gib']:>8.2f}  "
              f"{'YES' if r['fits_t4'] else ('hard' if r['fits_t4_hard'] else 'NO')}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="孤雲LLM v8 理論 VRAM / 所要時間試算")
    p.add_argument("--preset", default=None, help="単一設定を試算 (例 0.25b)")
    p.add_argument("--micro-batch", type=int, default=16)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--optimizer-bits", type=int, default=8, choices=[32, 16, 8])
    p.add_argument("--gb", type=float, default=30.0, help="コーパス GB (時間試算用)")
    p.add_argument("--bytes-per-token", type=float, default=3.2)
    p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)

    out: Dict[str, object] = {}
    if args.preset:
        cfg = KouunConfig.from_preset(args.preset)
        single = estimate_vram(cfg, args.micro_batch, args.seq_len,
                               grad_checkpoint=args.grad_checkpoint,
                               optimizer_bits=args.optimizer_bits)
        out["single"] = single
        if not args.json:
            _print_table([single])
    else:
        rows = recommended_configs()
        out["table"] = rows
        if not args.json:
            _print_table(rows)

    # 0.25b / 0.5b の時間試算 (トークン 7〜10B 相当)
    t025 = time_estimate(args.gb, args.bytes_per_token, tok_s_range=(11000.0, 15000.0))
    t05 = time_estimate(args.gb, args.bytes_per_token, tok_s_range=(6000.0, 8000.0))
    out["time_0.25b"] = t025
    out["time_0.5b"] = t05
    if not args.json:
        print()
        print(f"=== {args.gb:.0f}GB コーパス (~{t025['tokens_estimate'] / 1e9:.1f}B tokens @ {args.bytes_per_token} B/token) ===")
        for label, t in (("0.25b", t025), ("0.5b", t05)):
            h0, h1 = t["hours_range"]
            w0, w1 = t["weeks_at_30h_per_week_range"]
            s0, s1 = t["kaggle_sessions_9h_range"]
            print(f"  {label}: {t['tok_s_range'][0] / 1000:.0f}k–{t['tok_s_range'][1] / 1000:.0f}k tok/s "
                  f"→ {h0:.0f}–{h1:.0f} 時間 ({h0 / 24:.1f}–{h1 / 24:.1f} 日) = "
                  f"9h セッション {s0:.0f}–{s1:.0f} 回 / 30h/週枠で {w0:.1f}–{w1:.1f} 週間")
        print("  ※ 概算。0.25b の tok/s は 0.1b 実測 (~30k) からの推定で、実測はさらに下振れし得る。")
    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
