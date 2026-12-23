#!/usr/bin/env python3
"""孤雲LLM v4 ベンチ: Packed MoE (Before→After) と CE モード比較。

CPU 1 プロセスでそのまま実行できる:
  python scripts/bench_v4.py                 # 既定 (0.05B 相当の MoE / vocab 16384 の CE)
  python scripts/bench_v4.py --moe-tokens 1024 --ce-tokens 2048 --repeats 5

出力:
  [A] Packed MoE: v3 方式 (毎 forward に torch.cat + torch.stack で重みを pack) vs
      v4 方式 (packed パラメータ [E,D,2F]/[E,F,D] を直接 bmm)。padded dispatch の fwd / fwd+bwd。
  [B] CE モード: full (一括 [N,V] logits) / chunked (chunk 256/512/1024) / AdaptiveLMHead (2 段ソフトマックス)
      の fwd+bwd 時間と、作られる logits テンソルの大きさ。
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from typing import List

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from kouun.components import SwiGLU  # noqa: E402
from kouun.head import AdaptiveLMHead  # noqa: E402
from kouun.losses import linear_ce_mean  # noqa: E402
from kouun.moe import DeepSeekMoE, _padded_buffers  # noqa: E402


def _timeit(fn, warmup: int = 1, repeats: int = 5) -> float:
    for _ in range(max(0, warmup)):
        fn()
    ts: List[float] = []
    for _ in range(max(1, repeats)):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    ts.sort()
    return ts[len(ts) // 2]


class _LegacyPackedExperts:
    """v3 の pack 方式 (毎 forward に cat + stack で [E,...] を作り直す) の再現。"""

    def __init__(self, modules: torch.nn.ModuleList, dtype: torch.dtype):
        self.modules = modules
        self.dtype = dtype

    def build(self):
        gate_up = torch.stack(
            [torch.cat([e.gate_proj.weight.t(), e.up_proj.weight.t()], dim=1) for e in self.modules], dim=0)
        down = torch.stack([e.down_proj.weight.t() for e in self.modules], dim=0)
        if gate_up.dtype != self.dtype:
            gate_up = gate_up.to(self.dtype)
        if down.dtype != self.dtype:
            down = down.to(self.dtype)
        return gate_up, down


def bench_moe(d_model: int, expert_ff: int, n_experts: int, top_k: int, n_tokens: int,
              repeats: int, warmup: int) -> dict:
    torch.manual_seed(0)
    from kouun.config import KouunConfig
    cfg = KouunConfig.from_preset("0.05b").with_overrides(
        d_model=d_model, expert_ff=expert_ff, n_routed_experts=n_experts, top_k=top_k)

    moe = DeepSeekMoE(cfg)
    n_layers = 4  # 1 モデルに 4 MoE ブロック (0.05b と同じ)
    legacy_layers = []
    for _ in range(n_layers):
        legacy_layers.append(torch.nn.ModuleList([
            SwiGLU(d_model, expert_ff) for _ in range(n_experts)]))
    # 重みを両者で一致させる
    with torch.no_grad():
        for i in range(n_layers):
            for e in range(n_experts):
                legacy_layers[i][e].gate_proj.weight.copy_(moe.experts.gate_up[e, :, :expert_ff].t())
                legacy_layers[i][e].up_proj.weight.copy_(moe.experts.gate_up[e, :, expert_ff:].t())
                legacy_layers[i][e].down_proj.weight.copy_(moe.experts.down[e].t())

    x = torch.randn(n_tokens, d_model)
    topk_idx = torch.randint(0, n_experts, (n_tokens, top_k))
    topk_w = torch.rand(n_tokens, top_k)
    cap = moe._capacity_for(n_tokens)
    buf_tok, buf_w, *_ = _padded_buffers(x, topk_idx, topk_w, n_experts, top_k, cap)
    out = torch.zeros_like(x)

    legacy = _LegacyPackedExperts(legacy_layers[0], torch.float32)

    def legacy_dense():
        E = n_experts
        gx = x.index_select(0, buf_tok).view(E, cap, d_model)
        gate_up, down = legacy.build()
        h = torch.bmm(gx, gate_up)
        g, u = h.chunk(2, dim=-1)
        y = torch.bmm(F.silu(g) * u, down)
        y = y * buf_w.view(E, cap, 1)
        return out.index_add(0, buf_tok, y.reshape(E * cap, d_model))

    def packed_dense():
        y = moe._padded_dense(x, buf_tok, buf_w, cap, torch.float32)
        return out.index_add(0, buf_tok, y)

    # 4 層分まとめて計測
    def run_legacy_fwd():
        y = out
        for _ in range(n_layers):
            y = legacy_dense()
        return y

    def run_packed_fwd():
        y = out
        for _ in range(n_layers):
            y = packed_dense()
        return y

    def run_legacy_bwd():
        xt = x.clone().requires_grad_(True)
        loss = 0.0
        for i in range(n_layers):
            # 各層で同じ重みを使う (pack コピーの backprop 含む)
            gx = xt.index_select(0, buf_tok).view(n_experts, cap, d_model)
            gate_up, down = _LegacyPackedExperts(legacy_layers[i], torch.float32).build()
            h = torch.bmm(gx, gate_up)
            g, u = h.chunk(2, dim=-1)
            y = torch.bmm(F.silu(g) * u, down) * buf_w.view(n_experts, cap, 1)
            z = out.index_add(0, buf_tok, y.reshape(n_experts * cap, d_model))
            loss = loss + (z * z).mean()
        loss.backward()

    def run_packed_bwd():
        # 同じ重みを 4 層分 (コピーは clone したパラメータで同等の backward 負荷)
        moe.zero_grad(set_to_none=True)
        xt = x.clone().requires_grad_(True)
        loss = 0.0
        for _ in range(n_layers):
            y = moe._padded_dense(xt, buf_tok, buf_w, cap, torch.float32)
            z = out.index_add(0, buf_tok, y)
            loss = loss + (z * z).mean()
        loss.backward()

    # pack 単体のコスト (1 層 1 回)
    t_pack_legacy = _timeit(lambda: legacy.build(), warmup=1, repeats=max(3, repeats))
    t_pack_v4 = 0.0  # packed パラメータそのまま (コピー無し)

    with torch.no_grad():
        t_legacy_fwd = _timeit(run_legacy_fwd, warmup=warmup, repeats=repeats)
        t_packed_fwd = _timeit(run_packed_fwd, warmup=warmup, repeats=repeats)
    t_legacy_bwd = _timeit(run_legacy_bwd, warmup=warmup, repeats=repeats)
    t_packed_bwd = _timeit(run_packed_bwd, warmup=warmup, repeats=repeats)

    # 数値一致確認
    with torch.no_grad():
        diff = (run_legacy_fwd() - run_packed_fwd()).abs().max().item()
    return {
        "d_model": d_model, "expert_ff": expert_ff, "n_experts": n_experts, "top_k": top_k,
        "n_tokens": n_tokens, "layers": n_layers, "cap": cap,
        "pack_ms": t_pack_legacy * 1000.0,
        "legacy_fwd_ms": t_legacy_fwd * 1000.0, "packed_fwd_ms": t_packed_fwd * 1000.0,
        "legacy_bwd_ms": t_legacy_bwd * 1000.0, "packed_bwd_ms": t_packed_bwd * 1000.0,
        "max_abs_diff": diff,
    }


def bench_ce(d_model: int, vocab_size: int, n_tokens: int, repeats: int, warmup: int) -> dict:
    torch.manual_seed(0)
    N, D, V = n_tokens, d_model, vocab_size
    h = torch.randn(N, D)
    head = torch.nn.Linear(D, V, bias=False)
    targets = torch.randint(0, V, (N,))
    rows = []

    def full_step():
        head.zero_grad(set_to_none=True)
        logits = head(h)
        loss = F.cross_entropy(logits.float(), targets)
        loss.backward()

    t_full = _timeit(full_step, warmup, repeats)
    rows.append({"mode": "full", "ms": t_full * 1000.0, "logits_mb": N * V * 4 / 1e6,
                 "note": f"logits [{N},{V}] を一括生成"})

    for cs in (256, 512, 1024):
        def chunked_step(cs=cs):
            head.zero_grad(set_to_none=True)
            total = 0.0
            for s in range(0, N, cs):
                e = min(N, s + cs)
                logits = head(h[s:e])
                total = total + F.cross_entropy(logits.float(), targets[s:e], reduction="sum")
            (total / N).backward()
        t = _timeit(chunked_step, warmup, repeats)
        rows.append({"mode": f"chunked({cs})", "ms": t * 1000.0,
                     "logits_mb": min(cs, N) * V * 4 / 1e6,
                     "note": f"logits [{min(cs, N)},{V}] ずつ"})

    # Adaptive head (core 2048 / cluster 256)
    core = min(2048, V)
    cluster = 256
    ad = AdaptiveLMHead(V, D, core_size=core, cluster_size=cluster)

    def adaptive_step():
        ad.zero_grad(set_to_none=True)
        loss = ad.mean_nll(h, targets, chunk_size=1024)
        loss.backward()

    t_ad = _timeit(adaptive_step, warmup, repeats)
    rows.append({"mode": f"adaptive(core={core},cluster={cluster})", "ms": t_ad * 1000.0,
                 "logits_mb": N * (core + (V - core + cluster - 1) // cluster) * 4 / 1e6,
                 "note": "2 段 softmax (core + cluster gate, tail は正解クラスタのみ)"})
    return {"tokens": N, "d_model": D, "vocab": V, "rows": rows}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="孤雲LLM v4 ベンチ (Packed MoE / CE)")
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--expert-ff", type=int, default=128)
    ap.add_argument("--n-experts", type=int, default=12)
    ap.add_argument("--top-k", type=int, default=2)
    ap.add_argument("--moe-tokens", type=int, default=512)
    ap.add_argument("--vocab", type=int, default=16384)
    ap.add_argument("--ce-tokens", type=int, default=2048)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    args = ap.parse_args(argv)

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")) or 4)
    print(f"torch {torch.__version__}  threads={torch.get_num_threads()}  device=cpu")
    m = bench_moe(args.d_model, args.expert_ff, args.n_experts, args.top_k, args.moe_tokens,
                  args.repeats, args.warmup)
    print("\n[A] Packed MoE — v3 pack 方式 vs v4 packed パラメータ "
          f"(D={m['d_model']}, F={m['expert_ff']}, E={m['n_experts']}, top_k={m['top_k']}, "
          f"tokens={m['n_tokens']}, cap={m['cap']}, {m['layers']} 層)")
    print(f"  1 層あたり pack コスト (cat+stack): v3 {m['pack_ms']:.2f} ms → v4 0.00 ms")
    sp_f = m["legacy_fwd_ms"] / max(1e-9, m["packed_fwd_ms"])
    sp_b = m["legacy_bwd_ms"] / max(1e-9, m["packed_bwd_ms"])
    print("  | 経路                 | v3 (ms) | v4 (ms) | 倍率 |")
    print("  |----------------------|---------|---------|------|")
    print(f"  | 4 層 forward         | {m['legacy_fwd_ms']:7.1f} | {m['packed_fwd_ms']:7.1f} | {sp_f:.2f}x |")
    print(f"  | 4 層 fwd+bwd         | {m['legacy_bwd_ms']:7.1f} | {m['packed_bwd_ms']:7.1f} | {sp_b:.2f}x |")
    print(f"  max_abs_diff(legacy vs packed, eval) = {m['max_abs_diff']:.3e}")

    c = bench_ce(args.d_model, args.vocab, args.ce_tokens, args.repeats, args.warmup)
    print(f"\n[B] CE モード — fwd+bwd ({c['tokens']} tokens, D={c['d_model']}, V={c['vocab']})")
    print("  | モード                           | ms     | logits 目安 MB | 備考 |")
    print("  |----------------------------------|--------|----------------|------|")
    for r in c["rows"]:
        print(f"  | {r['mode']:<32} | {r['ms']:6.1f} | {r['logits_mb']:14.2f} | {r['note']} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
