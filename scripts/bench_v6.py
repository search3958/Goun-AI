#!/usr/bin/env python3
"""孤雲LLM v6 機能の CPU 速度ベンチ。

実測するもの (すべて CPU / pure PyTorch):
  1) v5 既定 vs v6 10分設定 (vocab 8192/16384, seq_len 128/256, EMA every 4 の更新コスト) の
     training step 時間・tok/s
  2) 5 種 MoE (baseline vs ①Micro-LoRA / ②Split-Dim / ③Dynamic Top-K / ④Shared Bank /
     ⑤Momentum Router) のパラメータ数・forward 時間
  3) MTP 自己投機デコード vs 通常キャッシュデコードの forward 回数・tok/s (greedy 一致確認)

  python scripts/bench_v6.py
  python scripts/bench_v6.py --repeats 2 --json outputs/bench_v6.json
"""
from __future__ import annotations

import argparse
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
    generate_cached,
    generate_speculative,
)
from kouun.model import KouunLLM, summarize_parameters  # noqa: E402
from scripts.train import build_optimizer, compute_kouun_loss_hidden_tensors  # noqa: E402


def build_step_config(vocab_size: int) -> KouunConfig:
    return KouunConfig.from_preset("0.05b").with_overrides(
        n_layers=4, d_model=256, n_q_heads=4, n_kv_heads=2, head_dim=64,
        expert_ff=64, vocab_size=int(vocab_size), attn_impl="sdpa", ssm_impl="torch",
        max_seq_len=512,
    )


def build_moe_config(**over) -> KouunConfig:
    base = dict(n_layers=4, d_model=256, n_q_heads=4, n_kv_heads=2, head_dim=64,
                expert_ff=64, vocab_size=4096, attn_impl="sdpa", ssm_impl="torch", max_seq_len=256)
    base.update(over)
    return KouunConfig.from_preset("0.05b").with_overrides(**base)


def make_batch(B: int, T: int, vocab: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(4, vocab, (B, T), generator=g)
    for b in range(B):
        ids[b, 0] = 0
        ids[b, T // 2] = 0
    return ids


def _ema_cost(model, ema_state, decay=0.985):
    with torch.no_grad():
        for n, p in model.named_parameters():
            s = ema_state[n]
            s.mul_(decay).add_(p.detach().float(), alpha=1.0 - decay)


def bench_step(vocab: int, seq_len: int, *, micro_batch: int, repeats: int, ema_every: int = 1,
               selective_alpha: float = 0.0, warmup_frac: float = 0.0,
               label: str = "", chunk_size: int = 512) -> Dict[str, object]:
    cfg = build_step_config(vocab)
    torch.manual_seed(0)
    model = KouunLLM(cfg)
    model.train()
    opt = build_optimizer(model, lr=1e-3, weight_decay=0.1, optimizer="adamw", use_fused=False)
    ids = make_batch(micro_batch, seq_len, vocab, seed=1)
    doc_ids = (ids == 0).to(torch.int32).cumsum(dim=1)
    ema_state = {n: p.detach().clone().float() for n, p in model.named_parameters()}
    times: List[float] = []
    # EMA 1 回分のコストを直接测る (every N で 1/N に按分)
    te = time.perf_counter()
    _ema_cost(model, ema_state)
    ema_single = time.perf_counter() - te
    for r in range(repeats + 1):
        opt.zero_grad(set_to_none=True)
        t0 = time.perf_counter()
        h, mtp_h = model(ids, output_hidden_states=True, doc_ids=doc_ids)
        loss, _met = compute_kouun_loss_hidden_tensors(
            h, mtp_h, model.lm_head, ids, 0.2, chunk_size=chunk_size, z_loss=1e-4,
            selective_loss_alpha=selective_alpha)
        loss.backward()
        opt.step()
        if ema_every <= 1 or ((r + 1) % ema_every == 0):
            _ema_cost(model, ema_state)
        dt = time.perf_counter() - t0
        if r > 0:
            times.append(dt)
    med = statistics.median(times)
    tokens = micro_batch * seq_len
    # EMA every N のコストを 1 step あたりに按分
    ema_per_step = ema_single / max(1, int(ema_every))
    return {
        "label": label, "vocab": vocab, "seq_len": seq_len, "micro_batch": micro_batch,
        "ema_every": ema_every, "selective_alpha": selective_alpha, "warmup_frac": warmup_frac,
        "step_ms": round(med * 1000.0, 1), "tokens_per_step": tokens,
        "tok_per_s": round(tokens / med, 1) if med > 0 else 0.0,
        "ema_cost_ms_per_step": round(ema_per_step * 1000.0, 2),
    }


def bench_moe_variants(repeats: int, B: int = 2, T: int = 64) -> List[Dict[str, object]]:
    variants = [
        ("baseline (DeepSeekMoE)", {}),
        ("①Micro-LoRA (64 experts r4)", {"moe_micro_lora": True, "moe_micro_lora_experts": 64, "moe_micro_lora_rank": 4}),
        ("②Split-Dim (heads=2)", {"moe_split_heads": 2}),
        ("③Dynamic Top-K", {"moe_dynamic_topk": True}),
        ("④Shared Bank (size=2)", {"moe_shared_bank_size": 2}),
        ("⑤Momentum Router (0.5)", {"moe_router_momentum": 0.5}),
    ]
    ids = make_batch(B, T, 4096, seed=7)
    doc_ids = (ids == 0).to(torch.int32).cumsum(dim=1)
    rows: List[Dict[str, object]] = []
    for label, kw in variants:
        cfg = build_moe_config(**kw)
        torch.manual_seed(0)
        model = KouunLLM(cfg)
        model.train()
        summary = summarize_parameters(model, cfg)
        times = []
        last_stats = None
        for r in range(repeats + 1):
            t0 = time.perf_counter()
            with torch.no_grad():
                out, _mtp = model(ids, doc_ids=doc_ids)
            dt = time.perf_counter() - t0
            if r > 0:
                times.append(dt)
        med = statistics.median(times)
        dyn = getattr(model.layers[0].moe, "last_dynamic_stats", None)
        if dyn:
            last_stats = {k: (float(v) if torch.is_tensor(v) else v) for k, v in dyn.items()}
        rows.append({
            "label": label,
            "total_params": int(summary["total_parameters"]),
            "active_params": int(summary["active_parameters"]),
            "forward_ms": round(med * 1000.0, 1),
            "tokens_per_s": round((B * T) / med, 1) if med > 0 else 0.0,
            "extra": last_stats,
        })
    return rows


def _tiny_tokenizer(vocab_size: int = 320) -> Tokenizer:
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


def bench_speculative(repeats: int = 1, max_new_tokens: int = 24) -> Dict[str, object]:
    tok = _tiny_tokenizer(320)
    vocab = len(tok.get_vocab())
    cfg = KouunConfig.from_preset("0.05b").with_overrides(
        n_layers=4, d_model=64, n_q_heads=1, n_kv_heads=1, head_dim=64, expert_ff=16,
        vocab_size=vocab, attn_impl="sdpa", ssm_impl="torch", max_seq_len=160)
    torch.manual_seed(11)
    model = KouunLLM(cfg)
    # 未学習の random 重みでは MTP 下書きが当たらないため、プロンプト続きの反復文に少しだけ過学習させて
    # 「MTP が本体と一致する状況」を作る (自己投機の forward 削減を実测するため)。
    opt = build_optimizer(model, lr=3e-3, weight_decay=0.0, optimizer="adamw", use_fused=False)
    prompt0 = format_prompt("こんにちは。", "qa_ja")
    body = prompt0 + "日本の首都は東京です。京都の四季は美しいです。孤雲LLMです。"
    seq = tok.encode(body, add_special_tokens=False).ids
    one = [0] + seq + [1]
    train_ids = torch.tensor([one + one], dtype=torch.long)
    model.train()
    for _ in range(80):
        opt.zero_grad(set_to_none=True)
        logits, mtp_logits = model(train_ids)
        loss_m = torch.nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, vocab), train_ids[:, 1:].reshape(-1))
        loss_t = torch.nn.functional.cross_entropy(
            mtp_logits[:, :-2].reshape(-1, vocab), train_ids[:, 2:].reshape(-1))
        (loss_m + 0.3 * loss_t).backward()
        opt.step()
    model.eval()
    device = torch.device("cpu")
    mask = build_allowed_mask(tok, cfg.vocab_size, device, bos_id=cfg.bos_token_id,
                              eos_id=cfg.eos_token_id, pad_id=cfg.pad_token_id)
    prompt = prompt0
    kw = dict(max_new_tokens=max_new_tokens, temperature=0, top_p=0.9, top_k=0,
              repetition_penalty=1.0, seed=None, allowed_mask=mask, device=device,
              bos_id=cfg.bos_token_id, eos_id=-1)
    # warmup
    generate_cached(model, tok, prompt, **kw)
    generate_speculative(model, tok, prompt, verify_greedy=True, **kw)
    rows = {"normal": [], "speculative": []}
    match = True
    for r in range(repeats):
        t0 = time.perf_counter()
        a = generate_cached(model, tok, prompt, **kw)
        t_norm = time.perf_counter() - t0
        t0 = time.perf_counter()
        b = generate_speculative(model, tok, prompt, verify_greedy=True, **kw)
        t_spec = time.perf_counter() - t0
        match = match and (a["generated_ids"] == b["generated_ids"])
        n_tok = max(1, int(a["generated_token_count"]))
        rows["normal"].append({"elapsed_s": t_norm, "tok_per_s": n_tok / t_norm,
                               "backbone_forwards": n_tok + 1})
        rows["speculative"].append({
            "elapsed_s": t_spec, "tok_per_s": n_tok / t_spec,
            "backbone_forwards": int(b.get("backbone_forwards", 0)),
            "mtp_forwards": int(b.get("mtp_forwards", 0)),
            "accepted": int(b.get("spec_accepted", 0)),
            "rejected": int(b.get("spec_rejected", 0)),
        })
    def _med(k, f):
        return statistics.median([float(x[f]) for x in rows[k]])
    return {
        "max_new_tokens": max_new_tokens, "generated_tokens": int(a["generated_token_count"]),
        "greedy_match": bool(match),
        "normal": {"elapsed_s": round(_med("normal", "elapsed_s"), 4),
                   "tok_per_s": round(_med("normal", "tok_per_s"), 1),
                   "backbone_forwards": int(rows["normal"][0]["backbone_forwards"])},
        "speculative": {"elapsed_s": round(_med("speculative", "elapsed_s"), 4),
                        "tok_per_s": round(_med("speculative", "tok_per_s"), 1),
                        "backbone_forwards": round(_med("speculative", "backbone_forwards"), 1),
                        "mtp_forwards": round(_med("speculative", "mtp_forwards"), 1),
                        "accepted": round(_med("speculative", "accepted"), 1),
                        "rejected": round(_med("speculative", "rejected"), 1)},
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="孤雲LLM v6 CPU ベンチ")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--micro-batch", type=int, default=2)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--skip-step", action="store_true")
    ap.add_argument("--skip-moe", action="store_true")
    ap.add_argument("--skip-spec", action="store_true")
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)
    if args.threads > 0:
        torch.set_num_threads(args.threads)
    print(f"bench_v6: device=cpu threads={torch.get_num_threads()} repeats={args.repeats} "
          f"micro_batch={args.micro_batch}", flush=True)
    result: Dict[str, object] = {"device": "cpu", "threads": torch.get_num_threads(),
                                 "repeats": args.repeats, "micro_batch": args.micro_batch}
    t_all = time.time()

    if not args.skip_step:
        print("\n=== 1) v5 既定 vs v6 10分設定: training step 時間 / tok/s ===", flush=True)
        configs = [
            dict(vocab=16384, seq_len=256, ema_every=1, selective_alpha=0.0, warmup_frac=0.0,
                 label="v5 default (16k, seq256, EMA every1)"),
            dict(vocab=16384, seq_len=128, ema_every=4, selective_alpha=0.2, warmup_frac=0.03,
                 label="v6 10min (16k, seq128, EMA/4, selective .2)"),
            dict(vocab=16384, seq_len=256, ema_every=4, selective_alpha=0.2, warmup_frac=0.03,
                 label="v6 10min (16k, seq256, EMA/4, selective .2)"),
            dict(vocab=8192, seq_len=256, ema_every=4, selective_alpha=0.2, warmup_frac=0.03,
                 label="v6 10min (8k, seq256, EMA/4, selective .2)"),
        ]
        step_rows = []
        print(f"  {'config':<46} {'step ms':>9} {'tok/step':>9} {'tok/s':>9} {'EMA ms':>8}", flush=True)
        for c in configs:
            r = bench_step(micro_batch=args.micro_batch, repeats=args.repeats, **c)
            step_rows.append(r)
            print(f"  {r['label']:<46} {r['step_ms']:>9.1f} {r['tokens_per_step']:>9} "
                  f"{r['tok_per_s']:>9.1f} {r['ema_cost_ms_per_step']:>8.2f}", flush=True)
        result["step_bench"] = step_rows

    if not args.skip_moe:
        print("\n=== 2) 5 種 MoE: パラメータ数 / forward 時間 ===", flush=True)
        moe_rows = bench_moe_variants(args.repeats)
        print(f"  {'variant':<32} {'total params':>13} {'active':>11} {'fwd ms':>8} {'tok/s':>9}", flush=True)
        for r in moe_rows:
            print(f"  {r['label']:<32} {r['total_params']:>13,} {r['active_params']:>11,} "
                  f"{r['forward_ms']:>8.1f} {r['tokens_per_s']:>9.1f}"
                  + (f"  {r['extra']}" if r.get("extra") else ""), flush=True)
        result["moe_bench"] = moe_rows

    if not args.skip_spec:
        print("\n=== 3) MTP 自己投機デコード vs 通常キャッシュデコード ===", flush=True)
        spec = bench_speculative()
        print(f"  generated_tokens={spec['generated_tokens']} greedy_match={spec['greedy_match']}", flush=True)
        print(f"  normal      : forwards={spec['normal']['backbone_forwards']} "
              f"{spec['normal']['elapsed_s']:.3f}s {spec['normal']['tok_per_s']:.1f} tok/s", flush=True)
        print(f"  speculative : backbone_forwards={spec['speculative']['backbone_forwards']} "
              f"(mtp={spec['speculative']['mtp_forwards']}, ok={spec['speculative']['accepted']}, "
              f"rej={spec['speculative']['rejected']}) {spec['speculative']['elapsed_s']:.3f}s "
              f"{spec['speculative']['tok_per_s']:.1f} tok/s", flush=True)
        result["speculative_bench"] = spec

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
