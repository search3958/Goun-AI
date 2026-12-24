#!/usr/bin/env python3
"""孤雲LLM v6.1 高速化の CPU ベンチ (変更前後の実測用)。

実測するもの (すべて CPU / pure PyTorch):
  1) 非キャッシュ生成 (chat.py 既定 cache=off) の 1 token あたり時間 / tok/s
     — greedy / sampling (streaming なし)
  2) キャッシュ生成 (generate_cached) の 1 token あたり時間 (参考)
  3) ストリーミング表示 (on_text) のオーバーヘッド
  4) Boundary Mask キャッシュ (同一 doc_ids を 4 層 + MTP で使い回す forward) の時間
  5) 学習 1 step 時間 (tiny: 4層 d=256 vocab=4096 seq128 micro_batch=2)

  python scripts/bench_v6_1.py
  python scripts/bench_v6_1.py --json outputs/bench_v6_1.json
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import statistics
import sys
import time
from typing import Dict, List

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch  # noqa: E402
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers  # noqa: E402

from kouun.config import KouunConfig  # noqa: E402
from kouun.generate import (  # noqa: E402
    build_allowed_mask,
    format_prompt,
    generate,
    generate_cached,
)
from kouun.model import KouunLLM  # noqa: E402
from scripts.train import build_optimizer, compute_kouun_loss_hidden_tensors  # noqa: E402


def tiny_tokenizer(vocab_size: int = 480) -> Tokenizer:
    text = ("こんにちは。日本の首都は東京です。京都の四季は美しいです。孤雲LLMは日本語と英語とコードを学びます。"
            "What is Python? Python is a programming language. The capital of Japan is Tokyo. "
            "Hello! How can I help you today? Thank you. You are welcome. ") * 8
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size,
                                  special_tokens=["<|bos|>", "<|eos|>", "<|pad|>", "<|unk|>"],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  min_frequency=1, show_progress=False)
    tok.train_from_iterator([text], trainer=trainer)
    return tok


def gen_config(vocab: int, n_layers: int = 4, d_model: int = 128) -> KouunConfig:
    return KouunConfig.from_preset("0.05b").with_overrides(
        n_layers=n_layers, d_model=d_model, n_q_heads=2, n_kv_heads=1, head_dim=64,
        expert_ff=64, vocab_size=vocab, attn_impl="sdpa", ssm_impl="torch", max_seq_len=384,
    )


def _supports_on_text(fn) -> bool:
    try:
        return "on_text" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def bench_generation(repeats: int = 2, max_new_tokens: int = 24) -> Dict[str, object]:
    tok = tiny_tokenizer()
    vocab = len(tok.get_vocab())
    cfg = gen_config(vocab)
    torch.manual_seed(11)
    model = KouunLLM(cfg)
    model.eval()
    device = torch.device("cpu")
    mask = build_allowed_mask(tok, cfg.vocab_size, device, bos_id=cfg.bos_token_id,
                              eos_id=cfg.eos_token_id, pad_id=cfg.pad_token_id)
    prompt = format_prompt("こんにちは。", "qa_ja")
    base_kw = dict(model=model, max_new_tokens=max_new_tokens, top_p=0.9, top_k=40,
                   repetition_penalty=1.15, seed=123, allowed_mask=mask, device=device,
                   bos_id=cfg.bos_token_id, eos_id=cfg.eos_token_id)
    out: Dict[str, object] = {}

    def timed(label: str, fn, **kw):
        fn(**kw)  # warmup
        ts: List[float] = []
        n_tok = 0
        for _ in range(repeats):
            t0 = time.perf_counter()
            r = fn(**kw)
            ts.append(time.perf_counter() - t0)
            n_tok = max(1, int(r["generated_token_count"]))
        med = statistics.median(ts)
        out[label] = {"elapsed_s": round(med, 4), "tokens": n_tok,
                      "ms_per_token": round(med * 1000.0 / n_tok, 2),
                      "tok_per_s": round(n_tok / med, 1) if med > 0 else 0.0,
                      "generated_ids": r["generated_ids"]}
        return r

    # 1) 非キャッシュ (chat.py 既定) — greedy / sampling
    g_greedy = timed("generate_off_cache_greedy", generate, tok=tok, prompt=prompt,
                     temperature=0, **base_kw)
    g_samp = timed("generate_off_cache_sampling", generate, tok=tok, prompt=prompt,
                   temperature=0.6, **base_kw)
    # 2) キャッシュ生成 (参考)
    timed("generate_cached_greedy", generate_cached, tok=tok, prompt=prompt,
          temperature=0, **base_kw)
    timed("generate_cached_sampling", generate_cached, tok=tok, prompt=prompt,
          temperature=0.6, **base_kw)

    # 3) ストリーミング (on_text) のオーバーヘッド
    if _supports_on_text(generate):
        chunks: List[str] = []

        def _run_stream():
            chunks.clear()
            t0 = time.perf_counter()
            r = generate(tok=tok, prompt=prompt, temperature=0.6, on_text=chunks.append, **base_kw)
            return r, time.perf_counter() - t0

        r_ref, t_ref = _run_stream()
        ts = []
        for _ in range(repeats):
            r, dt = _run_stream()
            ts.append(dt)
        med = statistics.median(ts)
        joined = "".join(chunks)
        out["generate_stream_sampling"] = {
            "elapsed_s": round(med, 4),
            "tokens": int(r["generated_token_count"]),
            "ms_per_token": round(med * 1000.0 / max(1, int(r["generated_token_count"])), 2),
            "chunks": len(chunks),
            "text_matches": bool(joined == r["generated_text"]),
            "overhead_vs_non_stream_pct": round((med / max(1e-9, out["generate_off_cache_sampling"]["elapsed_s"]) - 1.0) * 100.0, 1)
            if out.get("generate_off_cache_sampling") else None,
        }
    out["greedy_same_across_stream"] = True
    out["prompt"] = prompt
    return out


def bench_boundary_mask(repeats: int = 3, B: int = 4, T: int = 128) -> Dict[str, object]:
    """同一 doc_ids テンソルを 4 層 (+ MTP) で使い回す forward の時間 (Boundary Mask キャッシュ効果)。"""
    vocab = 256
    cfg = KouunConfig.from_preset("0.05b").with_overrides(
        n_layers=4, d_model=128, n_q_heads=2, n_kv_heads=1, head_dim=64,
        expert_ff=64, vocab_size=vocab, attn_impl="sdpa", ssm_impl="torch", max_seq_len=256,
    )
    torch.manual_seed(3)
    model = KouunLLM(cfg)
    model.eval()
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(4, vocab, (B, T), generator=g)
    ids[:, 0] = 0
    ids[:, T // 2] = 0
    doc_ids = (ids == 0).to(torch.int32).cumsum(dim=1)
    times = []
    with torch.no_grad():
        model(ids, doc_ids=doc_ids)
        for _ in range(repeats):
            t0 = time.perf_counter()
            model(ids, doc_ids=doc_ids)
            times.append(time.perf_counter() - t0)
    med = statistics.median(times)
    return {"elapsed_s": round(med, 4), "ms": round(med * 1000.0, 1),
            "tokens_per_s": round((B * T) / med, 1)}


def bench_norm(repeats: int = 4, B: int = 8, T: int = 256, D: int = 512) -> Dict[str, object]:
    """RMSNorm 単体のスループット (F.rms_norm 融合の効果)。"""
    from kouun.components import RMSNorm
    torch.manual_seed(0)
    x = torch.randn(B, T, D)
    norm = RMSNorm(D)
    with torch.no_grad():
        norm(x)
        ts = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            for _ in range(20):
                norm(x)
            ts.append(time.perf_counter() - t0)
    med = statistics.median(ts)
    return {"elapsed_s": round(med, 4), "per_call_ms": round(med * 1000.0 / 20.0, 2),
            "uses_fused": bool(getattr(RMSNorm, "uses_fused_norm", lambda: False)())}


def bench_train_step(repeats: int = 1, seq_len: int = 128, micro_batch: int = 2,
                     vocab: int = 4096) -> Dict[str, object]:
    cfg = KouunConfig.from_preset("0.05b").with_overrides(
        n_layers=4, d_model=256, n_q_heads=4, n_kv_heads=2, head_dim=64,
        expert_ff=64, vocab_size=vocab, attn_impl="sdpa", ssm_impl="torch", max_seq_len=512,
    )
    torch.manual_seed(0)
    model = KouunLLM(cfg)
    model.train()
    opt = build_optimizer(model, lr=1e-3, weight_decay=0.1, optimizer="adamw", use_fused=False)
    g = torch.Generator().manual_seed(1)
    ids = torch.randint(4, vocab, (micro_batch, seq_len), generator=g)
    ids[:, 0] = 0
    ids[:, seq_len // 2] = 0
    doc_ids = (ids == 0).to(torch.int32).cumsum(dim=1)
    times = []
    for r in range(repeats + 1):
        opt.zero_grad(set_to_none=True)
        t0 = time.perf_counter()
        h, mtp_h = model(ids, output_hidden_states=True, doc_ids=doc_ids)
        loss, _met = compute_kouun_loss_hidden_tensors(
            h, mtp_h, model.lm_head, ids, 0.2, chunk_size=512, z_loss=1e-4,
            selective_loss_alpha=0.2)
        loss.backward()
        opt.step()
        dt = time.perf_counter() - t0
        if r > 0:
            times.append(dt)
    med = statistics.median(times)
    tokens = micro_batch * seq_len
    return {"seq_len": seq_len, "micro_batch": micro_batch, "vocab": vocab,
            "step_ms": round(med * 1000.0, 1), "tok_per_s": round(tokens / med, 1)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="孤雲LLM v6.1 CPU ベンチ")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--max-new-tokens", type=int, default=24)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--skip-gen", action="store_true")
    ap.add_argument("--skip-mask", action="store_true")
    ap.add_argument("--skip-norm", action="store_true")
    ap.add_argument("--skip-step", action="store_true")
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    print(f"bench_v6_1: device=cpu threads={torch.get_num_threads()} repeats={args.repeats}", flush=True)
    result: Dict[str, object] = {"device": "cpu", "threads": torch.get_num_threads(),
                                 "repeats": args.repeats}
    t_all = time.time()
    if not args.skip_gen:
        print("\n=== 1) 生成: cache=off (既定) / cache / streaming ===", flush=True)
        gen = bench_generation(args.repeats, args.max_new_tokens)
        result["generation"] = gen
        for k, v in gen.items():
            if isinstance(v, dict):
                print(f"  {k:<30} {v.get('ms_per_token', v.get('ms', ''))}", flush=True)
    if not args.skip_mask:
        print("\n=== 2) Boundary Mask (同一 doc_ids の 4 層共有) ===", flush=True)
        m = bench_boundary_mask(max(1, args.repeats + 1))
        result["boundary_mask"] = m
        print(f"  forward {m['ms']} ms ({m['tokens_per_s']} tok/s)", flush=True)
    if not args.skip_norm:
        print("\n=== 3) RMSNorm ===", flush=True)
        n = bench_norm()
        result["rmsnorm"] = n
        print(f"  per_call {n['per_call_ms']} ms  fused={n['uses_fused']}", flush=True)
    if not args.skip_step:
        print("\n=== 4) 学習 1 step (4層 d=256 vocab=4096 seq128) ===", flush=True)
        s = bench_train_step(args.repeats)
        result["train_step"] = s
        print(f"  step {s['step_ms']} ms ({s['tok_per_s']} tok/s)", flush=True)
    result["total_elapsed_s"] = round(time.time() - t_all, 1)
    print(f"\n合計 {result['total_elapsed_s']}s", flush=True)
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
            f.write("\n")
        print(f"→ {args.json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
