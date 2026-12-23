#!/usr/bin/env python3
"""孤雲LLM v2/v3 パック CPU 実測ベンチマーク。

計測項目:
  1) Muon vs AdamW (tiny 同一データ・同一 50 step の loss)
  2) logits_to_keep=1 による uncached prefill 速度差 (0.05B vocab 16384)
  3) vocab 32768 vs 16384 のパラメータ数・forward 速度差 (0.05B)
  4) LoRA-MoE(64) vs sparse(12) のパラメータ数・層 forward 速度差 (0.05B)
  5) 4bit PTQ の実ファイルサイズ圧縮率 (FP16 safetensors → 4bit)
  6) clean_xuexi --drop-apology --drop-code-heavy の除外件数 (合成データを /tmp にのみ出力)
  7) MTP 自己投機の診断 (backbone_forwards / mtp_forwards / accepted_tokens / effective_tok_per_s / greedy_match)
  8) Engram / mHC2 / Mamba-3 SISO / KDA / Titans-Lite / ReMoE / Compute Controller の
     パラメータ数と tiny forward 速度 (baseline 比)

使い方: python scripts/bench_v2.py [--json out.json] [--skip-05b]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from kouun.config import KouunConfig  # noqa: E402
from kouun.generate import (  # noqa: E402
    build_allowed_mask,
    format_prompt,
    generate,
    generate_cached,
    generate_speculative,
)
from kouun.model import KouunCache, KouunLLM, count_kouun_parameters, summarize_parameters  # noqa: E402
from tests._common import TINY_TEXT, build_tiny_tokenizer, make_tiny_model  # noqa: E402


def _sync():
    pass  # CPU only


def timed(fn, reps=1):
    t0 = time.perf_counter()
    out = None
    for _ in range(reps):
        out = fn()
    return (time.perf_counter() - t0) / max(1, reps), out


def bench_muon_vs_adamw(steps=50):
    from scripts.train import build_optimizer, compute_kouun_loss
    tok = build_tiny_tokenizer(vocab_size=160)
    V = len(tok.get_vocab())
    enc = tok.encode(TINY_TEXT, add_special_tokens=False).ids
    data = torch.tensor([[0] + enc + [1] * 3], dtype=torch.long)
    seq, B = 32, 4

    def batch(step):
        g = torch.Generator().manual_seed(1000 + step)
        starts = torch.randint(0, data.shape[1] - seq - 1, (B,), generator=g)
        ids = torch.stack([data[0, s:s + seq] for s in starts])
        return ids, ids.clone()

    from kouun.config import KouunConfig as KC
    out = {}
    for name, opt_name, muon_lr in (("adamw", "adamw", None), ("muon", "muon", 1e-2)):
        torch.manual_seed(123)
        cfg = KC.from_preset("0.05b").with_overrides(
            d_model=64, n_q_heads=1, n_kv_heads=1, head_dim=64, expert_ff=16,
            attn_impl="sdpa", ssm_impl="torch", vocab_size=V, max_seq_len=128)
        m = KouunLLM(cfg).train()
        opt = build_optimizer(m, lr=3e-3, weight_decay=0.1, optimizer=opt_name, muon_lr=muon_lr)
        met = None
        for s in range(steps):
            opt.zero_grad()
            ids, labels = batch(s)
            logits, mtp = m(ids)
            loss, met = compute_kouun_loss(logits, mtp, labels, 0.2, z_loss=1e-4)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            for g in opt.param_groups:
                g["lr"] = 3e-3 * g.get("lr_scale", 1.0)
            opt.step()
        out[name] = {"steps": steps, "adamw_lr": 3e-3, "muon_lr": muon_lr,
                     "final_lm_loss": met["lm_loss"], "final_total_loss": met["loss"]}
    return out


def bench_logits_to_keep():
    torch.manual_seed(1)
    cfg = KouunConfig.from_preset("0.05b").with_overrides(vocab_size=16384)
    model = KouunLLM(cfg).eval()
    ids = torch.randint(4, 16000, (1, 32))
    with torch.no_grad():
        full_t, _ = timed(lambda: model(ids), reps=2)
        keep_t, _ = timed(lambda: model(ids, logits_to_keep=1), reps=2)
        small = model(ids, logits_to_keep=1)[0][:, -1]
        full_last = model(ids)[0][:, -1]
        diff = float((small - full_last).abs().max())
    res = {"seq_len": 32, "batch": 1, "vocab": 16384, "full_s": full_t, "keep1_s": keep_t,
           "speedup": full_t / max(keep_t, 1e-9), "logits_max_abs_diff": diff,
           "params": int(model.num_parameters())}
    del model
    return res


def bench_vocab():
    out = {}
    for V in (32768, 16384):
        torch.manual_seed(1)
        cfg = KouunConfig.from_preset("0.05b").with_overrides(vocab_size=V)
        t0 = time.perf_counter()
        model = KouunLLM(cfg).eval()
        build_s = time.perf_counter() - t0
        ids = torch.randint(4, V - 1, (1, 16))
        with torch.no_grad():
            t, _ = timed(lambda: model(ids), reps=2)
        summ = summarize_parameters(model, cfg)
        out[str(V)] = {"params_including_buffers": summ["total_including_buffers"],
                       "params_total": summ["total_parameters"], "embedding": summ["embedding"],
                       "build_s": build_s, "forward_s_seq16": t,
                       "logits_mb_fp32": 16 * V * 4 / 1e6}
        del model
    return out


def bench_moe():
    torch.manual_seed(1)
    out = {}
    device = torch.device("cpu")
    for name, over in (("sparse12", dict(moe_mode="sparse")),
                       ("lora64_r8", dict(moe_mode="lora", n_lora_experts=64, lora_rank=8))):
        cfg = KouunConfig.from_preset("0.05b").with_overrides(vocab_size=16384, **over)
        design = count_kouun_parameters(cfg)
        from kouun.moe import DeepSeekMoE, LoRAMoE
        from kouun.components import SwiGLU
        if cfg.moe_mode == "lora":
            layer = LoRAMoE(cfg)
        else:
            layer = DeepSeekMoE(cfg)
        layer.eval()
        x = torch.randn(4, 512, 512)
        with torch.no_grad():
            layer(x)  # warmup
            t, _ = timed(lambda: layer(x), reps=2)
        out[name] = {"moe_params_per_layer_design": design["moe_total_per_layer"],
                     "moe_active_per_layer_design": design["moe_active_per_layer"],
                     "model_total_params": design["total"],
                     "layer_forward_ms_2048tok": t * 1000.0}
    return out


def bench_4bit():
    from safetensors.torch import save_file
    from scripts.quantize_4bit import quantize_state_dict
    out = {}
    # tiny demo bundle if present
    demo = ROOT / "outputs" / "demo" / "model.safetensors"
    if demo.exists():
        with tempfile.TemporaryDirectory() as td:
            from safetensors.torch import load_file
            sd = load_file(str(demo))
            qsd, meta = quantize_state_dict(sd, group_size=128)
            p = os.path.join(td, "model-4bit.safetensors")
            save_file(qsd, p)
            out["demo_bundle"] = {"orig_bytes": demo.stat().st_size, "q4_bytes": os.path.getsize(p),
                                  "ratio": os.path.getsize(p) / demo.stat().st_size,
                                  "quantized_tensors": len(meta)}
    # realistic 0.05B vocab 16384 (random init, FP16)
    with tempfile.TemporaryDirectory() as td:
        torch.manual_seed(1)
        cfg = KouunConfig.from_preset("0.05b").with_overrides(vocab_size=16384)
        model = KouunLLM(cfg)
        sd = {}
        for k, v in model.state_dict().items():
            if k == "lm_head.weight":
                continue
            t = v.detach().cpu()
            if t.is_floating_point() and not ("e_score_correction_bias" in k or "norm" in k
                                               or "router" in k or "sink_logits" in k
                                               or k.endswith(".D") or "dt_bias" in k or "A_log" in k):
                t = t.to(torch.float16)
            sd[k] = t.contiguous()
        fp16_path = os.path.join(td, "model.safetensors")
        save_file(sd, fp16_path)
        qsd, meta = quantize_state_dict(sd, group_size=128)
        q4_path = os.path.join(td, "model-4bit.safetensors")
        save_file(qsd, q4_path)
        q_params = sum(int(m["numel"]) for m in meta.values())
        orig_q_bytes = sum(int(m["numel"]) * 2 for m in meta.values())
        q_bytes = sum(qsd[f"{k}.q4_packed"].numel() + qsd[f"{k}.q4_scale"].numel() * 2 for k in meta)
        out["0.05b_vocab16384"] = {
            "orig_bytes": os.path.getsize(fp16_path), "q4_bytes": os.path.getsize(q4_path),
            "ratio": os.path.getsize(q4_path) / os.path.getsize(fp16_path),
            "quantized_weights": int(q_params),
            "quantized_portion_ratio": q_bytes / max(1, orig_q_bytes),
            "quantized_tensors": len(meta),
        }
        del model
    return out


def bench_clean_xuexi():
    import scripts.clean_xuexi as cx
    from scripts.prepare_corpus import extract_record_text  # noqa: F401
    footer = (" サービス:&emsp;Gemini アプリ " + cx.FOOTER_REASON + ": x こうした設定はここで管理できます。")
    footer = " サービス:&emsp;Gemini アプリ " + cx.FOOTER_REASON + ": x こうした設定はこちらで管理できます。"

    def chunk(q, a):
        return f"Gemini アプリ送信したメッセージ:{q} 2026/12/01 12:00:00 JST{a}{footer}"

    chunks = []
    # 20 normal, 10 apology, 15 code-heavy
    for i in range(20):
        chunks.append(chunk(f"質問 {i}", f"京都の四季は美しいです。春は桜、秋は紅葉が楽しめます。{i}"))
    for i in range(10):
        chunks.append(chunk(f"確認 {i}", f"大変失礼いたしました。ご指摘の通り修正いたします。{i}"))
    for i in range(15):
        chunks.append(chunk(f"Write Python {i}",
                            f"```python\ndef add(a, b):\n    return a + b + {i}\n```"))
    raw = "".join(chunks)
    recs, stats = cx.parse_gemini_text(raw, drop_apology=True, drop_code_heavy=True)
    res = {"synthetic_total": 45, "kept": len(recs),
           "dropped_apology": stats["gemini_dropped_apology"],
           "dropped_code": stats["gemini_dropped_code"]}
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        inp = td / "in"
        inp.mkdir()
        (inp / "Gemini.txt").write_text(raw, encoding="utf-8")
        (inp / "code.md").write_text("```python\nimport numpy as np\nfor i in range(10):\n    print(i)\n```\n", encoding="utf-8")
        (inp / "note.md").write_text("京都の散歩道についてのメモです。四季それぞれに魅力があります。" * 2, encoding="utf-8")
        out = td / "clean.jsonl"
        st = td / "clean.stats.json"
        stats2 = cx.clean_xuexi(str(inp), str(out), stats_json=str(st), verbose=False,
                                drop_apology=True, drop_code_heavy=True)
        res["docs_dropped_code"] = stats2.get("docs_dropped_code", 0)
        res["cli_kept_records"] = stats2.get("kept_records_total", 0)
    return res


def bench_speculative():
    from kouun.io_utils import load_bundle, prepare_for_inference
    from kouun.generate import load_tokenizer
    out = {}
    demo = ROOT / "outputs" / "demo"
    if (demo / "config.json").exists() and (demo / "model.safetensors").exists():
        tok = load_tokenizer(str(demo / "tokenizer.json"))
        model, cfg, _ = load_bundle(str(demo), device="cpu")
        model = prepare_for_inference(model, torch.device("cpu"), torch.float32)
        mask = build_allowed_mask(tok, cfg.vocab_size, torch.device("cpu"),
                                  bos_id=cfg.bos_token_id, eos_id=cfg.eos_token_id, pad_id=cfg.pad_token_id)
        prompt = format_prompt("こんにちは。", "qa_ja")
        kw = dict(max_new_tokens=24, temperature=0, repetition_penalty=1.15, top_k=40,
                  allowed_mask=mask, device=torch.device("cpu"), bos_id=cfg.bos_token_id, eos_id=-1)
        cached_t, cached = timed(lambda: generate_cached(model, tok, prompt, **kw), reps=2)
        sp_t, sp = timed(lambda: generate_speculative(model, tok, prompt, verify_greedy=True, **kw), reps=1)
        out["demo_trained_tiny"] = {
            "generated_tokens": sp["generated_token_count"],
            "cached_backbone_forwards": sp["generated_token_count"] + 1,
            "spec_backbone_forwards": sp["backbone_forwards"],
            "mtp_forwards": sp["mtp_forwards"],
            "accepted_tokens": sp["accepted_tokens"],
            "rejected": sp["spec_rejected"],
            "greedy_match": sp["greedy_match"],
            "cached_s": cached_t, "spec_s": sp_t,
            "spec_effective_tok_per_s": sp["effective_tok_per_s"],
            "cached_tok_per_s": sp["generated_token_count"] / max(cached_t, 1e-9),
        }
    return out


def bench_v3_modules():
    tok = build_tiny_tokenizer(vocab_size=160)
    V = len(tok.get_vocab())
    cases = {
        "baseline": {},
        "engram": dict(use_engram=True, engram_buckets=256, engram_dim=32),
        "mhc2": dict(residual_mode="mhc2"),
        "mamba3": dict(ssm_mode="mamba3"),
        "kda": dict(ssm_mode="kda"),
        "titans_lite": dict(use_titans_lite=True, titans_dim=16),
        "remoe_relu": dict(moe_router="relu"),
        "lora_moe": dict(moe_mode="lora", n_lora_experts=16, lora_rank=4),
        "controller": dict(compute_controller=True),
    }
    out = {}
    ids = torch.randint(4, 150, (2, 24))
    for name, over in cases.items():
        model, cfg = make_tiny_model(seed=3, vocab_size=V, **over)
        model.train()
        params = sum(p.numel() for p in model.parameters())
        # warmup + measure forward+backward
        logits, mtp = model(ids)
        loss = logits.float().pow(2).mean()
        loss.backward()
        model.zero_grad()
        t, _ = timed(lambda: model(ids)[0].float().pow(2).mean().backward() or model.zero_grad(), reps=2)
        # greedy generate cached equivalence where supported
        model.eval()
        mask = build_allowed_mask(tok, cfg.vocab_size, torch.device("cpu"), bos_id=0, eos_id=1, pad_id=2)
        kw = dict(max_new_tokens=8, temperature=0, repetition_penalty=1.0, allowed_mask=mask,
                  device=torch.device("cpu"), bos_id=0, eos_id=-1)
        from kouun.model import supports_cached_decode
        cache_ok = supports_cached_decode(model)
        gen_ok = True
        try:
            a = generate(model, tok, "こんにちは。", **kw)
            if cache_ok:
                b = generate_cached(model, tok, "こんにちは。", **kw)
                gen_ok = a["generated_ids"] == b["generated_ids"]
        except Exception as e:  # noqa: BLE001
            gen_ok = f"error: {e}"
        out[name] = {"params": int(params), "fwd_bwd_s": t, "cached_supported": cache_ok, "gen_ok": gen_ok}
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description="孤雲LLM v2/v3 CPU ベンチ")
    p.add_argument("--skip-05b", action="store_true", help="0.05B (5,000 万パラメータ) の重い計測を省略")
    p.add_argument("--json", default=None)
    args = p.parse_args(argv)
    results = {}
    print(f"torch={torch.__version__} threads={torch.get_num_threads()} device=cpu", flush=True)

    print("\n=== 1) Muon vs AdamW (tiny, same data, 50 steps) ===", flush=True)
    results["muon_vs_adamw"] = bench_muon_vs_adamw()
    print(json.dumps(results["muon_vs_adamw"], ensure_ascii=False, indent=2))

    print("\n=== 2/3/4) 0.05B CPU benches ===", flush=True)
    if not args.skip_05b:
        t0 = time.time()
        results["logits_to_keep"] = bench_logits_to_keep()
        print(json.dumps(results["logits_to_keep"], ensure_ascii=False, indent=2))
        results["vocab_32768_vs_16384"] = bench_vocab()
        print(json.dumps(results["vocab_32768_vs_16384"], ensure_ascii=False, indent=2))
        results["moe_lora_vs_sparse"] = bench_moe()
        print(json.dumps(results["moe_lora_vs_sparse"], ensure_ascii=False, indent=2))
        print(f"(0.05B benches {time.time() - t0:.1f}s)")

    print("\n=== 5) 4bit PTQ size ratio ===", flush=True)
    results["quantize_4bit"] = bench_4bit()
    print(json.dumps(results["quantize_4bit"], ensure_ascii=False, indent=2))

    print("\n=== 6) clean_xuexi --drop-apology --drop-code-heavy ===", flush=True)
    results["clean_xuexi"] = bench_clean_xuexi()
    print(json.dumps(results["clean_xuexi"], ensure_ascii=False, indent=2))

    print("\n=== 7) MTP speculative diagnostics ===", flush=True)
    results["speculative"] = bench_speculative()
    print(json.dumps(results["speculative"], ensure_ascii=False, indent=2))

    print("\n=== 8) v3 modules (tiny) ===", flush=True)
    results["v3_modules"] = bench_v3_modules()
    print(json.dumps(results["v3_modules"], ensure_ascii=False, indent=2))

    if args.json:
        Path(args.json).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nJSON 保存: {args.json}")


if __name__ == "__main__":
    main()
