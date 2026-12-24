#!/usr/bin/env python3
"""v5 新機能の CPU 速度影響ベンチ (Boundary Mask / Response Weight / Unlikelihood)。

CPU 上で小さめの KouunLLM を回し、1 step (forward + chunked CE + backward) の
中央値を比較して各機能のオーバーヘッドを実測します。

  python scripts/bench_v5.py
  python scripts/bench_v5.py --seq-len 128 --micro-batch 4 --repeats 3
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch  # noqa: E402

from kouun.config import KouunConfig  # noqa: E402
from kouun.data import doc_ids_from_tokens  # noqa: E402
from kouun.losses import repeated_target_mask  # noqa: E402
from kouun.model import KouunLLM  # noqa: E402
from scripts.train import (  # noqa: E402
    _causal_terms,
    lr_at_tokens,
    compute_kouun_loss_hidden_tensors,
)


def build_bench_config(vocab_size: int = 4096) -> KouunConfig:
    """0.05b と同じ構造 (SSM3:Attn1, 12 experts top2) で CPU 実測向けに縮小した構成。"""
    return KouunConfig.from_preset("0.05b").with_overrides(
        n_layers=4, d_model=256, n_q_heads=4, n_kv_heads=2, head_dim=64,
        expert_ff=64, vocab_size=vocab_size, attn_impl="sdpa", ssm_impl="torch",
        max_seq_len=512,
    )


def make_batch(B: int, T: int, vocab: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(4, vocab, (B, T), generator=g)
    # 2〜3 文書が含まれるように BOS(0) を挿入
    for b in range(B):
        ids[b, 0] = 0
        ids[b, T // 3] = 0
        if T > 48:
            ids[b, 2 * T // 3] = 0
    return ids


def timed_step(model, ids, chunk_size, *, boundary: bool, weights: bool, unlikelihood: bool,
               repeats: int = 3):
    B, T = ids.shape
    doc_ids = doc_ids_from_tokens(ids, bos_id=0) if boundary else None
    lw = None
    if weights:
        lw = torch.where(torch.arange(T).unsqueeze(0) % 2 == 0,
                         torch.tensor(0.2), torch.tensor(1.0)).expand(B, T).float()
    rm = repeated_target_mask(ids, window=32, bos_id=0, ignore_ids=(0, 1, 2)) if unlikelihood else None
    times = []
    for r in range(repeats + 1):           # 1 回目はウォームアップ
        model.zero_grad(set_to_none=True)
        t0 = time.perf_counter()
        h, mtp_h = model(ids, output_hidden_states=True, doc_ids=doc_ids)
        loss, _ = compute_kouun_loss_hidden_tensors(
            h, mtp_h, model.lm_head, ids, 0.2, chunk_size=chunk_size, z_loss=1e-4,
            loss_weights=lw, repeat_mask=rm, unlikelihood_weight=(0.05 if unlikelihood else 0.0))
        loss.backward()
        dt = (time.perf_counter() - t0) * 1000.0
        if r > 0:
            times.append(dt)
    return statistics.median(times)


def timed_ce_only(head, N: int, D: int, V: int, chunk_size: int, *, weights: bool,
                  unlikelihood: bool, repeats: int = 3):
    """損失部分 (chunked CE) 単体の重み付け・Unlikelihood の影響を測る。"""
    g = torch.Generator().manual_seed(1)
    h = torch.randn(N, D, generator=g)
    tgt = torch.randint(0, V, (N,), generator=g)
    lw = torch.where(torch.arange(N) % 2 == 0, torch.tensor(0.2), torch.tensor(1.0)).float() if weights else None
    rm = (torch.arange(N) % 3 == 0) if unlikelihood else None
    times = []
    for r in range(repeats + 1):
        hh = h.clone().requires_grad_(True)
        t0 = time.perf_counter()
        ce, ul = _causal_terms(
            torch.nn.functional.linear(hh, head.weight), tgt,
            loss_weights=lw, repeat_mask=rm, unlikelihood_weight=(0.05 if unlikelihood else 0.0))
        total = ce + (0.05 * ul if unlikelihood else 0.0)
        total.backward()
        dt = (time.perf_counter() - t0) * 1000.0
        if r > 0:
            times.append(dt)
    return statistics.median(times)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="孤雲LLM v5 機能の CPU オーバーヘッド実測")
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--vocab-size", type=int, default=4096)
    ap.add_argument("--ce-chunk-size", type=int, default=512)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--threads", type=int, default=0, help="torch.set_num_threads (0=既定)")
    args = ap.parse_args(argv)
    if args.threads > 0:
        torch.set_num_threads(args.threads)

    cfg = build_bench_config(args.vocab_size)
    torch.manual_seed(0)
    model = KouunLLM(cfg)
    model.train()
    ids = make_batch(args.micro_batch, args.seq_len, args.vocab_size)
    print(f"bench_v5: layers={cfg.n_layers} d_model={cfg.d_model} vocab={cfg.vocab_size} "
          f"B={args.micro_batch} T={args.seq_len} chunk={args.ce_chunk_size} "
          f"threads={torch.get_num_threads()} device=cpu", flush=True)

    base = timed_step(model, ids, args.ce_chunk_size, boundary=False, weights=False,
                      unlikelihood=False, repeats=args.repeats)
    variants = [
        ("Boundary Mask (⑥)", dict(boundary=True, weights=False, unlikelihood=False)),
        ("Response Weight (③)", dict(boundary=False, weights=True, unlikelihood=False)),
        ("Unlikelihood (⑤)", dict(boundary=False, weights=False, unlikelihood=True)),
        ("全部 (⑥+③+⑤)", dict(boundary=True, weights=True, unlikelihood=True)),
    ]
    print("\n[step 全体: forward + chunked CE + backward]")
    print(f"  {'構成':<24} {'ms':>8} {'overhead':>10}")
    print(f"  {'baseline':<24} {base:8.1f} {'-':>10}")
    rows = {}
    for label, kw in variants:
        ms = timed_step(model, ids, args.ce_chunk_size, repeats=args.repeats, **kw)
        rows[label] = ms
        print(f"  {label:<24} {ms:8.1f} {100.0 * (ms - base) / base:+9.1f}%")

    # 損失部分だけの比較 (full logits 経路、重み / Unlikelihood の純粋なコスト)
    N = args.micro_batch * args.seq_len
    head = torch.nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
    ce_base = timed_ce_only(head, N, cfg.d_model, cfg.vocab_size, args.ce_chunk_size,
                            weights=False, unlikelihood=False, repeats=args.repeats)
    ce_w = timed_ce_only(head, N, cfg.d_model, cfg.vocab_size, args.ce_chunk_size,
                         weights=True, unlikelihood=False, repeats=args.repeats)
    ce_u = timed_ce_only(head, N, cfg.d_model, cfg.vocab_size, args.ce_chunk_size,
                         weights=False, unlikelihood=True, repeats=args.repeats)
    print("\n[損失 CE 部分だけ: linear + CE + backward]")
    print(f"  {'baseline':<24} {ce_base:8.1f} {'-':>10}")
    print(f"  {'Response Weight (③)':<24} {ce_w:8.1f} {100.0 * (ce_w - ce_base) / ce_base:+9.1f}%")
    print(f"  {'Unlikelihood (⑤)':<24} {ce_u:8.1f} {100.0 * (ce_u - ce_base) / ce_base:+9.1f}%")

    # 参考: token 基準 LR (計算コストほぼゼロの数値例)
    tps = args.micro_batch * args.seq_len
    print("\n[参考] lr_at_tokens (tokens 基準, warmup 20, cosine, base 8e-4)")
    for frac in (0.0, 0.05, 0.25, 0.5, 0.75, 1.0):
        tok = int(frac * 1000 * tps)
        print(f"  progress={frac:4.2f} tokens={tok:>10,} lr={lr_at_tokens(tok, 1000 * tps, tps, 8e-4, warmup_steps=20):.3e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
