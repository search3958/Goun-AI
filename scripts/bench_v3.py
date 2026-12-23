#!/usr/bin/env python3
"""孤雲LLM v3 ボトルネック解体パックの CPU 計測ベンチ（再現用）。

計測:
  1) モジュール別 forward / forward+backward (ms, min-of-reps)
     RMSNorm / MoERouter / DeepSeekMoE (sparse eval・decode・capacity・train) / LoRAMoE /
     KouunAttention (eval・cached step) / KouunMamba2 (eval・prefill cached・step) / ssd_chunked
  2) 生成速度: generate_cached 16 tokens (tok/s, 0.05B vocab 16384)
  3) 学習 1 step (0.05B vocab 16384, B=2 T=128, full CE + AdamW foreach): ms / tok/s
  4) カーネル起動数プロキシ: TorchDispatchMode で数えた aten op 数
     (MoE train fwd+bwd: 旧 expert ループ vs batched padded / CPU exact)
  5) ホスト読み出し回数 (デバイス同期の代理): forward+backward 中の .item()/.tolist()/.cpu() 等

使い方: python scripts/bench_v3.py [--json out.json] [--skip-train]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.utils._python_dispatch import TorchDispatchMode  # noqa: E402

from kouun.components import (  # noqa: E402
    AttentionCache,
    KouunAttention,
    KouunMamba2,
    Mamba2Cache,
    RMSNorm,
    ssd_chunked,
)
from kouun.config import KouunConfig  # noqa: E402
from kouun.moe import DeepSeekMoE, LoRAMoE, MoERouter, _padded_buffers  # noqa: E402
from kouun.model import KouunCache, KouunLLM  # noqa: E402

VOCAB = 16384


def measure_ms(fn, reps=5, warmup=2):
    for _ in range(warmup):
        fn()
    best = float("inf")
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best * 1000.0


class OpCounter(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.n = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.n += 1
        return func(*args, **(kwargs or {}))


class HostReadCounter:
    NAMES = ("item", "tolist", "cpu", "__float__", "__bool__", "__int__")

    def __init__(self):
        self.counts = defaultdict(int)
        self._orig = {}

    def __enter__(self):
        for n in self.NAMES:
            orig = getattr(torch.Tensor, n)
            self._orig[n] = orig
            counts = self.counts

            def make(nm, fn):
                def w(self, *a, **k):
                    counts[nm] += 1
                    return fn(self, *a, **k)
                return w
            setattr(torch.Tensor, n, make(n, orig))
        return self

    def __exit__(self, *exc):
        for n, f in self._orig.items():
            setattr(torch.Tensor, n, f)
        return False

    @property
    def total(self):
        return int(sum(self.counts.values()))


def count_ops(fn):
    fn()
    c = OpCounter()
    with c:
        fn()
    return c.n


def bench_modules(cfg):
    out = {}
    torch.manual_seed(1)
    x = torch.randn(2, 256, cfg.d_model)
    flat = x.reshape(-1, cfg.d_model)

    rn = RMSNorm(cfg.d_model, cfg.eps).eval()
    with torch.no_grad():
        out["rmsnorm_eval_ms"] = measure_ms(lambda: rn(x), reps=9)
    out["router_eval_ms_N512"] = measure_ms(lambda: MoERouter(cfg).eval()(flat), reps=9)

    moe = DeepSeekMoE(cfg).eval()
    with torch.no_grad():
        out["moe_sparse_eval_ms_N512"] = measure_ms(lambda: moe(x), reps=5)
        out["moe_sparse_eval_ms_N1_decode"] = measure_ms(lambda: moe(x[:, :1]), reps=15)
    moe.train()

    def fwbw(m, inp):
        def f():
            xx = inp.clone().requires_grad_(True)
            y = m(xx)
            y.float().pow(2).mean().backward()
            m.zero_grad(set_to_none=True)
        return f
    out["moe_sparse_fwdbwd_ms_N512"] = measure_ms(fwbw(moe, x), reps=5)

    cfg_lora = cfg.with_overrides(moe_mode="lora", n_lora_experts=64, lora_rank=8)
    lora = LoRAMoE(cfg_lora).eval()
    with torch.no_grad():
        out["lora64_r8_eval_ms_N512"] = measure_ms(lambda: lora(x), reps=5)
        out["lora64_r8_eval_ms_N1_decode"] = measure_ms(lambda: lora(x[:, :1]), reps=15)
    lora.train()
    out["lora64_r8_fwdbwd_ms_N512"] = measure_ms(fwbw(lora, x), reps=5)
    del moe, lora

    cfg_cap = cfg.with_overrides(moe_mode="capacity")
    cap_moe = DeepSeekMoE(cfg_cap).eval()
    with torch.no_grad():
        out["moe_capacity_eval_ms_N512"] = measure_ms(lambda: cap_moe(x), reps=5)
    del cap_moe

    attn = KouunAttention(cfg).eval()
    with torch.no_grad():
        out["attn_eval_ms_B2_T256"] = measure_ms(lambda: attn(x), reps=5)
        c = AttentionCache()
        attn.forward_with_cache(x[:, :200], c, 0)
        one = x[:, 200:201]

        def step():
            r = attn.forward_with_cache(one, c, 200)
            c.k, c.v = c.k[:, :, :200], c.v[:, :, :200]
            return r
        out["attn_cached_step_ms_L200"] = measure_ms(step, reps=15)
    attn.train()
    out["attn_fwdbwd_ms_B2_T256"] = measure_ms(fwbw(attn, x), reps=5)
    del attn

    mamba = KouunMamba2(cfg).eval()
    with torch.no_grad():
        out["mamba2_eval_ms_B2_T256"] = measure_ms(lambda: mamba(x), reps=5)

        def prefill():
            c = Mamba2Cache()
            return mamba.forward_with_cache(x, c)
        out["mamba2_prefill_cached_ms_T256"] = measure_ms(prefill, reps=5)
        mc = Mamba2Cache()
        mamba.forward_with_cache(x[:, :200], mc)

        def mstep():
            return mamba.forward_with_cache(x[:, 200:201], mc)
        out["mamba2_cached_step_ms"] = measure_ms(mstep, reps=15)
    mamba.train()
    out["mamba2_fwdbwd_ms_B2_T256"] = measure_ms(fwbw(mamba, x), reps=5)
    del mamba

    H, P, N = cfg.ssm_nheads, cfg.ssm_headdim, cfg.d_state
    xs = torch.randn(2, 256, H, P)
    dts = F.softplus(torch.randn(2, 256, H))
    Bm = torch.randn(2, 256, cfg.ngroups, N)
    Cm = torch.randn(2, 256, cfg.ngroups, N)
    A = -torch.exp(torch.randn(H))
    D = torch.randn(H)
    with torch.no_grad():
        out["ssd_chunked_ms_B2_T256"] = measure_ms(
            lambda: ssd_chunked(xs, dts, Bm, Cm, A, D, chunk_size=cfg.ssm_chunk_size, ngroups=cfg.ngroups), reps=7)
    return out


def bench_ops(cfg):
    out = {}
    torch.manual_seed(1)
    x = torch.randn(2, 256, cfg.d_model)
    flat = x.reshape(-1, cfg.d_model)
    moe = DeepSeekMoE(cfg).train()
    cap = moe._capacity_for(flat.shape[0])

    def padded_fwbw():
        xx = flat.clone().requires_grad_(True)
        idx, w = moe.router(xx)
        out_ = moe.shared_experts(xx)
        out_ = moe._dispatch_padded(xx, out_, idx, w, cap)
        out_.float().pow(2).mean().backward()

    def exact_fwbw():
        xx = flat.clone().requires_grad_(True)
        idx, w = moe.router(xx)
        out_ = moe._dispatch_exact(xx, moe.shared_experts(xx), idx, w, cap)
        out_.float().pow(2).mean().backward()

    out["moe_train_fwdbwd_ops_padded_accel_path"] = count_ops(padded_fwbw)
    out["moe_train_fwdbwd_ops_exact_cpu_path"] = count_ops(exact_fwbw)
    # 旧実装 (expert ループ) の参考値: 同じ計算を Python ループで行った場合の op 数
    moe.eval()
    with torch.no_grad():
        idx, w = moe.router(flat)
        out_ = moe.shared_experts(flat)
        c = OpCounter()

        def loop_ref():
            order = torch.argsort(idx.reshape(-1) * flat.shape[0] * 2 + torch.arange(flat.shape[0] * 2))
            counts = torch.bincount(idx.reshape(-1), minlength=moe.n_routed).tolist()
            o = out_
            off = 0
            for e, cnt in enumerate(counts):
                cnt = int(cnt)
                if cnt == 0:
                    continue
                sel = order[off:off + cnt]
                off += cnt
                tok = sel // 2
                y = moe.experts[e](flat[tok])
                o = o.index_add(0, tok, y * w.reshape(-1)[sel].unsqueeze(-1))
            return o
        with c:
            loop_ref()
        out["moe_eval_fwd_ops_old_loop_reference"] = c.n
        cap_d = max(1, int(math.ceil(1.25 * flat.shape[0] * 2 / moe.n_routed)))
        bt, bw = _padded_buffers(flat, idx, w, moe.n_routed, moe.top_k, cap_d)[:2]
        with c.__class__() as c2:
            moe._padded_dense(flat, bt, bw, cap_d, torch.float32)
        out["moe_eval_fwd_ops_padded_accel_path"] = c2.n

    # ホスト読み出し (学習 fwd+bwd、CPU exact 経路は counts.tolist のみ)
    moe.train()
    for name, fn in (("host_reads_exact_cpu_fwbw", exact_fwbw), ("host_reads_padded_accel_fwbw", padded_fwbw)):
        with HostReadCounter() as hr:
            fn()
        out[name] = hr.total
    return out


def bench_generate(cfg):
    from tests._common import build_tiny_tokenizer
    from kouun.generate import build_allowed_mask, generate_cached
    torch.manual_seed(4)
    model = KouunLLM(cfg).eval()
    tok = build_tiny_tokenizer(vocab_size=160)
    mask = build_allowed_mask(tok, cfg.vocab_size, torch.device("cpu"), bos_id=0, eos_id=1, pad_id=2)
    kw = dict(max_new_tokens=16, temperature=0, top_p=0.9, top_k=0, repetition_penalty=1.0,
              allowed_mask=mask, device=torch.device("cpu"), bos_id=0, eos_id=-1)
    with torch.no_grad():
        res = generate_cached(model, tok, "こんにちは。", **kw)
        ms = measure_ms(lambda: generate_cached(model, tok, "こんにちは。", **kw), reps=3, warmup=1)
    ntok = max(1, res["generated_token_count"])
    return {"generate_cached_16tok_ms": ms, "generate_cached_tok_per_s": ntok / (ms / 1000.0),
            "generated_tokens": ntok}


def bench_train_step(cfg):
    torch.manual_seed(7)
    model = KouunLLM(cfg).train()
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, betas=(0.9, 0.95), eps=1e-8, foreach=True)
    g = torch.Generator().manual_seed(99)
    batch = torch.randint(4, VOCAB - 1, (2, 128), generator=g)

    def step():
        opt.zero_grad(set_to_none=True)
        logits, mtp = model(batch)
        lm = F.cross_entropy(logits[:, :-1].float().reshape(-1, logits.size(-1)), batch[:, 1:].reshape(-1))
        lmtp = F.cross_entropy(mtp[:, :-2].float().reshape(-1, mtp.size(-1)), batch[:, 2:].reshape(-1))
        (lm + 0.2 * lmtp).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
        opt.step()
    step()
    ms = measure_ms(step, reps=3, warmup=1)
    return {"train_step_ms": ms, "train_tok_per_s": 2 * 128 / (ms / 1000.0)}


def main(argv=None):
    ap = argparse.ArgumentParser(description="孤雲LLM v3 ベンチ")
    ap.add_argument("--json", default=None)
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args(argv)
    torch.set_num_threads(4)
    cfg = KouunConfig.from_preset("0.05b").with_overrides(vocab_size=VOCAB)
    res = {"torch": torch.__version__, "threads": torch.get_num_threads(), "vocab": VOCAB}
    res["modules"] = bench_modules(cfg)
    res["ops"] = bench_ops(cfg)
    res["generate"] = bench_generate(cfg)
    if not args.skip_train:
        res["train"] = bench_train_step(cfg)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
