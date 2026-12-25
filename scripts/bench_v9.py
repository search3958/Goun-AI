"""孤雲LLM v9 高速化パックの簡易ベンチ (CPU / CUDA 両対応)。

v8.1 (SSM 9 + Attn 3 + MoE) と v9 turbo (Attn 12 + Dense SwiGLU ff576) を
同じ条件で forward + loss + backward + optimizer step を回して ms/step と tok/s を比較する。

例:
  python scripts/bench_v9.py                                  # CPU で小さめ構成の比較
  python scripts/bench_v9.py --device cuda --size full        # T4 等で実プリセット比較
  python scripts/bench_v9.py --device cuda --size full --variants baseline,turbo,turbo_ce16
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch  # noqa: E402

from kouun.config import KouunConfig  # noqa: E402
from kouun.losses import linear_ce_terms  # noqa: E402
from kouun.model import KouunLLM, summarize_parameters  # noqa: E402


def _make_cfg(variant: str, size: str, vocab: int) -> tuple:
    """variant → (KouunConfig, use_ce_fp16)。"""
    if variant == "baseline":
        base = KouunConfig.from_preset("0.1b").with_overrides(vocab_size=vocab)
        ce16 = False
    else:
        base = KouunConfig.from_preset("0.1b_turbo").with_overrides(vocab_size=vocab)
        ce16 = variant in ("turbo_ce16", "turbo_dense_ce16")
    if variant == "turbo_ssm2":
        # ハイブリッド: 先頭 2 層だけ SSM、残り Attention + Dense FFN
        pat = ("ssm", "attn")
        base = base.with_overrides(n_layers=12, layer_pattern=pat)
    if size == "tiny":
        base = base.with_overrides(
            n_layers=4,
            d_model=128, n_q_heads=2, n_kv_heads=1, head_dim=64,
            expert_ff=64, dense_ff=(96 if base.ffn_arch == "dense" else 0),
            n_expert_groups=4, top_k_groups=2, attn_impl="sdpa", ssm_impl="torch",
            max_seq_len=256,
        )
    elif size != "full":
        raise ValueError(f"unknown size: {size}")
    return base, ce16


def bench_variant(variant: str, size: str, device: torch.device, seq_len: int, micro_batch: int,
                  steps: int, warmup: int, vocab: int, use_compile: bool = False) -> dict:
    cfg, ce16 = _make_cfg(variant, size, vocab)
    torch.manual_seed(0)
    model = KouunLLM(cfg).to(device)
    model.train()
    info = summarize_parameters(model, cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, foreach=(device.type != "xla"))
    use_amp = device.type == "cuda"
    amp_dtype = torch.float16 if use_amp else torch.bfloat16
    fwd = torch.compile(model, mode="default") if use_compile else model
    ids0 = torch.randint(4, vocab, (micro_batch, seq_len), device=device)
    labels = torch.randint(4, vocab, (micro_batch, seq_len), device=device)
    doc = torch.zeros(micro_batch, seq_len, dtype=torch.long, device=device)
    doc[:, seq_len // 2:] = 1
    w = torch.ones(micro_batch, seq_len, device=device)

    def one_step():
        opt.zero_grad(set_to_none=True)
        ctx = torch.autocast(device.type, dtype=amp_dtype, enabled=use_amp)
        with ctx:
            h, mtp_h = fwd(ids0, output_hidden_states=True, doc_ids=doc)
            loss, _z, _n, _u = linear_ce_terms(h[:, :-1], model.lm_head, labels[:, 1:],
                                               chunk_size=1024, z_loss=1e-4,
                                               loss_weights=w[:, 1:], ce_fp16=ce16)
        loss.backward()
        opt.step()
        return loss

    for _ in range(warmup):
        one_step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.time()
    for _ in range(steps):
        one_step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    dt = (time.time() - t0) / max(1, steps)
    tok_s = micro_batch * seq_len / max(dt, 1e-9)
    return {
        "variant": variant, "size": size, "device": str(device), "compile": bool(use_compile),
        "seq_len": seq_len, "micro_batch": micro_batch,
        "n_layers": cfg.n_layers, "n_ssm": cfg.n_ssm_layers, "n_attn": cfg.n_attn_layers,
        "ffn_arch": cfg.ffn_arch, "dense_ff": cfg.dense_ff_dim if cfg.ffn_arch == "dense" else 0,
        "ce_fp16": bool(ce16),
        "total_params": int(info["total_including_buffers"]),
        "active_params": int(info["active_parameters"]),
        "sec_per_step": round(dt, 4), "tok_per_s": round(tok_s, 1),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="孤雲LLM v9 高速化ベンチ (CPU/CUDA)")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--size", default="tiny", choices=["tiny", "full"])
    p.add_argument("--variants", default="baseline,turbo,turbo_ce16")
    p.add_argument("--seq-len", type=int, default=None)
    p.add_argument("--micro-batch", type=int, default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--warmup", type=int, default=None)
    p.add_argument("--compile", action="store_true", help="CUDA で torch.compile(mode=default) を有効化")
    p.add_argument("--out", default=None)
    a = p.parse_args(argv)

    if a.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(a.device)
    tiny = a.size == "tiny"
    vocab = 1024 if tiny else 16384
    seq_len = a.seq_len if a.seq_len is not None else (64 if tiny else 256)
    mb = a.micro_batch if a.micro_batch is not None else (4 if tiny else 32)
    steps = a.steps if a.steps is not None else (6 if tiny else 10)
    warmup = a.warmup if a.warmup is not None else (2 if tiny else 3)

    results = []
    for v in [s.strip() for s in a.variants.split(",") if s.strip()]:
        r = bench_variant(v, a.size, device, seq_len, mb, steps, warmup, vocab,
                          use_compile=(a.compile and device.type == "cuda"))
        results.append(r)
        print(f"{r['variant']:16s} {r['sec_per_step']:.4f}s/step  {r['tok_per_s']:8.1f} tok/s  "
              f"total={r['total_params']:,} active={r['active_params']:,}")
    base = next((r for r in results if r["variant"] == "baseline"), None)
    if base is not None:
        for r in results:
            r["speedup_vs_baseline"] = round(base["sec_per_step"] / max(r["sec_per_step"], 1e-9), 3)
        print("speedups:", {r["variant"]: r["speedup_vs_baseline"] for r in results})
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
