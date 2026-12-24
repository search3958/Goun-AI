#!/usr/bin/env python3
"""孤雲LLM v7 — CPU 実測ベンチ (ハード依存ゼロの純アルゴリズム高速化の数値比較)。

計測項目:
  1. 2 段階層 lm_head : full linear vs TwoStageLMHead (クラスタ代表 256 → 上位クラスタ内本計算)
                        計算量比・ms・argmax 一致率
  2. Prompt Lookup     : 通常 greedy vs prompt_lookup (定型文の繰り返しで下書き受理・tok/s)
  3. Early Exit / MoD  : ベースライン vs early_exit_margin / mod_threshold (ms/token・省略層数)
  4. Router Reuse      : ベースライン vs cross-layer router reuse (ms・再利用トークン数)
  5. k=0 スキップ      : Dynamic Top-K (k=0) で routed expert をスキップ (ms・スキップ数)
  6. 多段 MTP          : mtp_steps=1 vs 3 の自己投機 greedy 一致と受理数

使い方: python scripts/bench_v7.py [--out eval/bench_v7_cpu.json] [--quick]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from typing import Any, Dict, List

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from kouun.accel import (  # noqa: E402
    SpeedOptions,
    PromptLookupIndex,
    TwoStageLMHead,
    attach_two_stage_head,
)
from kouun.config import KouunConfig  # noqa: E402
from kouun.generate import (  # noqa: E402
    build_allowed_mask,
    format_prompt,
    generate_cached,
    generate_speculative,
)
from kouun.model import KouunCache, KouunLLM  # noqa: E402
from tests._common import build_tiny_tokenizer  # noqa: E402


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _time_fn(fn, iters: int = 3, warmup: int = 1) -> float:
    for _ in range(warmup):
        fn()
    _sync()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    _sync()
    return (time.perf_counter() - t0) / max(1, iters)


def _decode_speed(model, prompt_ids: torch.Tensor, steps: int, speed: SpeedOptions) -> Dict[str, Any]:
    """prefill 1 回 + decode steps 回 (T=1) の ms/step を計測。"""
    with torch.inference_mode():
        cache = KouunCache(model)
        t0 = time.perf_counter()
        logits = model.forward_with_cache(prompt_ids, cache, logits_to_keep=1, speed=speed)
        nxt = logits.argmax(-1)
        for _ in range(steps):
            logits = model.forward_with_cache(nxt, cache, logits_to_keep=1, speed=speed)
            nxt = logits.argmax(-1)
        _sync()
        dt = time.perf_counter() - t0
    return {"ms_per_decode_step": round(1000.0 * dt / (steps + 1), 3),
            "stats": dict(model.last_speed_stats or {})}


def bench_two_stage(vocab: int = 16384, d_model: int = 512, n_clusters: int = 256,
                    top_clusters: int = 2, iters: int = 3, batch: int = 8,
                    seed: int = 0) -> Dict[str, Any]:
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(vocab, d_model, generator=g)
    h = torch.randn(batch, d_model, generator=g)
    h1 = torch.randn(1, d_model, generator=g)
    t_build0 = time.perf_counter()
    head = TwoStageLMHead(W, n_clusters=n_clusters, top_clusters=top_clusters, iters=iters, seed=seed)
    t_build = time.perf_counter() - t_build0
    with torch.inference_mode():
        full = F.linear(h, W)
        full_ms = 1000.0 * _time_fn(lambda: F.linear(h, W), iters=20)
        two_ms = 1000.0 * _time_fn(lambda: head(h), iters=20)
        arg_ms = 1000.0 * _time_fn(lambda: head.argmax(h), iters=20)
        full1_ms = 1000.0 * _time_fn(lambda: F.linear(h1, W), iters=20)
        arg1_ms = 1000.0 * _time_fn(lambda: head.argmax(h1), iters=20)
        two = head(h)
        agree_by_r = {}
        for r in (2, 4, 8, 16):
            if r <= n_clusters:
                tr = head(h, top_clusters=r)
                agree_by_r[str(r)] = round(float((tr.argmax(-1) == full.argmax(-1)).float().mean().item()), 3)
    agree = float((two.argmax(-1) == full.argmax(-1)).float().mean().item())
    ratio = head.voxel_compute_ratio()
    return {
        "vocab": vocab, "d_model": d_model, "n_clusters": n_clusters, "top_clusters": top_clusters,
        "batch": batch, "cluster_build_s": round(t_build, 3),
        "full_ms": round(full_ms, 3), "two_stage_ms": round(two_ms, 3),
        "two_stage_argmax_ms": round(arg_ms, 3),
        "speedup_dense": round(full_ms / max(two_ms, 1e-9), 2),
        "speedup_argmax": round(full_ms / max(arg_ms, 1e-9), 2),
        "decode_batch1_full_ms": round(full1_ms, 3), "decode_batch1_argmax_ms": round(arg1_ms, 3),
        "decode_batch1_speedup_argmax": round(full1_ms / max(arg1_ms, 1e-9), 2),
        "compute_ratio": round(ratio, 5), "compute_compression_x": round(1.0 / max(ratio, 1e-9), 1),
        "argmax_agreement": round(agree, 3),
        "argmax_agreement_by_top_clusters": agree_by_r,
        "note": "合成ランダム重みでは語彙が無構造なので argmax 一致率は低い (一致率は trained demo / 構造化重みで評価)",
        "summary": head.cluster_summary(),
    }


def _make_dense_model(vocab_size: int = 512, seed: int = 0, **overrides) -> KouunLLM:
    """ベンチ用: d_model=512 / 4 層 SSM3+Attn1 / 語彙は小さめ (lm_head は別途計測) のモデル。"""
    cfg = KouunConfig.from_preset("0.05b").with_overrides(
        vocab_size=vocab_size, max_seq_len=256, attn_impl="sdpa", ssm_impl="torch", **overrides)
    torch.manual_seed(seed)
    m = KouunLLM(cfg)
    m.eval()
    return m


def bench_prompt_lookup(quick: bool = False) -> Dict[str, Any]:
    """trained demo モデルがあれば実モデルで、なければ tiny モデルで Prompt Lookup を比較する。"""
    demo = os.path.join(ROOT, "outputs", "demo")
    model = tok = cfg = None
    used = "tiny"
    if (os.path.exists(os.path.join(demo, "config.json"))
            and os.path.exists(os.path.join(demo, "tokenizer.json"))):
        try:
            from kouun.io_utils import load_bundle
            from kouun.generate import load_tokenizer
            model, cfg, _ = load_bundle(demo, device="cpu")
            tok = load_tokenizer(os.path.join(demo, "tokenizer.json"))
            used = "outputs/demo"
        except Exception:  # noqa: BLE001
            model = tok = cfg = None
    if model is None:
        tok = build_tiny_tokenizer(vocab_size=160)
        V = len(tok.get_vocab())
        from tests._common import make_tiny_model
        model, cfg = make_tiny_model(seed=2, vocab_size=V)
        prompt_text = "こんにちは。今日はいい天気ですね。こんにちは。今日はいい天気ですね。"
        steps = 40 if quick else 64
    else:
        prompt_text = "日本の首都はどこですか？"
        steps = 48 if quick else 96
    V = int(cfg.vocab_size)
    mask = build_allowed_mask(tok, V, torch.device("cpu"), bos_id=cfg.bos_token_id,
                              eos_id=cfg.eos_token_id, pad_id=cfg.pad_token_id)
    prompt = format_prompt(prompt_text, "qa_ja")
    kw = dict(max_new_tokens=steps, allowed_mask=mask, eos_id=-1, device=torch.device("cpu"))
    with torch.inference_mode():
        t0 = time.perf_counter(); base = generate_cached(model, tok, prompt, **kw); t_base = time.perf_counter() - t0
        t0 = time.perf_counter(); look = generate_cached(model, tok, prompt, prompt_lookup=True, **kw); t_look = time.perf_counter() - t0
    n = max(1, look["generated_token_count"])
    return {
        "model": used, "max_new_tokens": steps,
        "equal_to_greedy": bool(base["generated_ids"] == look["generated_ids"]),
        "base_tok_per_s": round(n / max(t_base, 1e-9), 1),
        "lookup_tok_per_s": round(n / max(t_look, 1e-9), 1),
        "speedup": round(t_base / max(t_look, 1e-9), 2),
        "rounds": int(look.get("prompt_lookup_rounds", 0)),
        "drafted_tokens": int(look.get("prompt_lookup_draft", 0)),
        "accepted_tokens": int(look.get("prompt_lookup_accepted", 0)),
        "backbone_forwards_base": int(base.get("backbone_forwards", 0)),
        "backbone_forwards_lookup": int(look.get("backbone_forwards", 0)),
    }


def bench_early_exit_mod(quick: bool = False) -> Dict[str, Any]:
    model = _make_dense_model(vocab_size=512, seed=1)
    prompt = torch.randint(4, 500, (1, 16 if quick else 32))
    steps = 8 if quick else 12
    base = _decode_speed(model, prompt, steps, SpeedOptions())
    ee = _decode_speed(model, prompt, steps, SpeedOptions(early_exit_margin=0.0, early_exit_min_layers=1))
    mod = _decode_speed(model, prompt, steps, SpeedOptions(mod_threshold=10.0, mod_min_layer=1, mod_max_layer=2))
    return {
        "base_ms_per_step": base["ms_per_decode_step"],
        "early_exit_ms_per_step": ee["ms_per_decode_step"],
        "early_exit_speedup": round(base["ms_per_decode_step"] / max(ee["ms_per_decode_step"], 1e-9), 2),
        "early_exit_stats": ee["stats"],
        "mod_ms_per_step": mod["ms_per_decode_step"],
        "mod_speedup": round(base["ms_per_decode_step"] / max(mod["ms_per_decode_step"], 1e-9), 2),
        "mod_stats": mod["stats"],
    }


def bench_router(quick: bool = False) -> Dict[str, Any]:
    model = _make_dense_model(vocab_size=512, seed=2)
    T = 16 if quick else 32
    ids = torch.randint(4, 500, (1, T))
    out: Dict[str, Any] = {}
    with torch.inference_mode():
        for name, sp in (
            ("base", SpeedOptions()),
            ("router_reuse", SpeedOptions(router_reuse_cos=-2.0)),
            ("k0_skip", SpeedOptions(infer_dynamic_k=True, k0_conf_thr=0.0, k1_conf_thr=0.0)),
            ("dynamic_k_default", SpeedOptions(infer_dynamic_k=True)),
            ("reuse_and_k0", SpeedOptions(router_reuse_cos=0.0, infer_dynamic_k=True, k0_conf_thr=0.0, k1_conf_thr=0.0)),
        ):
            def fn(sp=sp):
                cache = KouunCache(model)
                return model.forward_with_cache(ids, cache, logits_to_keep=1, speed=sp)
            ms = 1000.0 * _time_fn(fn, iters=4, warmup=1)
            logits = fn()
            out[name] = {"ms_prefill": round(ms, 3), "stats": dict(model.last_speed_stats or {}),
                         "argmax": int(logits.argmax(-1).item())}
    base_ms = out["base"]["ms_prefill"]
    for k in out:
        out[k]["speedup"] = round(base_ms / max(out[k]["ms_prefill"], 1e-9), 2)
    return out


def bench_multistage_mtp(quick: bool = False) -> Dict[str, Any]:
    from tests._common import make_tiny_model
    tok = build_tiny_tokenizer(vocab_size=160)
    V = len(tok.get_vocab())
    mask = build_allowed_mask(tok, V, torch.device("cpu"), bos_id=0, eos_id=1, pad_id=2)
    prompt = format_prompt("こんにちは。今日はいい天気ですね。", "qa_ja")
    steps = 24 if quick else 48
    res: Dict[str, Any] = {}
    for mtp_steps in (1, 3):
        model, _ = make_tiny_model(seed=4, vocab_size=V, mtp_steps=mtp_steps)
        kw = dict(max_new_tokens=steps, allowed_mask=mask, eos_id=-1, device=torch.device("cpu"))
        with torch.inference_mode():
            t0 = time.perf_counter(); ref = generate_cached(model, tok, prompt, **kw); t_ref = time.perf_counter() - t0
            t0 = time.perf_counter(); sp = generate_speculative(model, tok, prompt, verify_greedy=True, **kw); t_sp = time.perf_counter() - t0
        n = max(1, sp["generated_token_count"])
        res[f"tiny_mtp_steps_{mtp_steps}"] = {
            "greedy_match": bool(sp["greedy_match"]),
            "accepted": int(sp["spec_accepted"]), "rejected": int(sp["spec_rejected"]),
            "backbone_forwards": int(sp["backbone_forwards"]), "mtp_forwards": int(sp["mtp_forwards"]),
            "base_tok_per_s": round(n / max(t_ref, 1e-9), 1),
            "spec_tok_per_s": round(n / max(t_sp, 1e-9), 1),
            "speedup": round(t_ref / max(t_sp, 1e-9), 2),
            "note": "未学習の乱数重みでは MTP 下書きは当たりにくい (一致検証のみ)",
        }
    # trained demo モデル (MTP 1 段が短時間学習済み) での受理率実測
    demo = os.path.join(ROOT, "outputs", "demo")
    if (os.path.exists(os.path.join(demo, "config.json"))
            and os.path.exists(os.path.join(demo, "tokenizer.json"))):
        try:
            from kouun.io_utils import load_bundle
            from kouun.generate import load_tokenizer
            dm, dcfg, _ = load_bundle(demo, device="cpu")
            dtok = load_tokenizer(os.path.join(demo, "tokenizer.json"))
            dmask = build_allowed_mask(dtok, dcfg.vocab_size, torch.device("cpu"),
                                       bos_id=dcfg.bos_token_id, eos_id=dcfg.eos_token_id,
                                       pad_id=dcfg.pad_token_id)
            dprompt = format_prompt("日本の首都はどこですか？", "qa_ja")
            dkw = dict(max_new_tokens=64 if not quick else 48, allowed_mask=dmask, eos_id=-1,
                       device=torch.device("cpu"))
            with torch.inference_mode():
                t0 = time.perf_counter(); dref = generate_cached(dm, dtok, dprompt, **dkw); d_tref = time.perf_counter() - t0
                t0 = time.perf_counter(); dsp = generate_speculative(dm, dtok, dprompt, verify_greedy=True, **dkw); d_tsp = time.perf_counter() - t0
            dn = max(1, dsp["generated_token_count"])
            res["demo_model_mtp1"] = {
                "greedy_match": bool(dsp["greedy_match"]),
                "accepted": int(dsp["spec_accepted"]), "rejected": int(dsp["spec_rejected"]),
                "backbone_forwards": int(dsp["backbone_forwards"]), "mtp_forwards": int(dsp["mtp_forwards"]),
                "base_tok_per_s": round(dn / max(d_tref, 1e-9), 1),
                "spec_tok_per_s": round(dn / max(d_tsp, 1e-9), 1),
                "speedup": round(d_tref / max(d_tsp, 1e-9), 2),
            }
        except Exception as e:  # noqa: BLE001
            res["demo_model_mtp1"] = {"skipped": f"{e}"}
    return res


def bench_two_stage_generation() -> Dict[str, Any]:
    """trained demo モデル (outputs/demo) があれば、実モデルで 2 段 lm_head の一致率を確認。"""
    demo = os.path.join(ROOT, "outputs", "demo")
    if not (os.path.exists(os.path.join(demo, "config.json"))
            and os.path.exists(os.path.join(demo, "tokenizer.json"))):
        return {"skipped": "outputs/demo なし"}
    from kouun.io_utils import load_bundle
    from kouun.generate import load_tokenizer
    try:
        model, cfg, _ = load_bundle(demo, device="cpu")
        tok = load_tokenizer(os.path.join(demo, "tokenizer.json"))
    except Exception as e:  # noqa: BLE001
        return {"skipped": f"demo load failed: {e}"}
    model.eval()
    V = int(cfg.vocab_size)
    n_clusters = min(128, max(8, V // 8))
    ts = attach_two_stage_head(model, n_clusters=n_clusters, top_clusters=4, iters=3, seed=0)
    mask = build_allowed_mask(tok, V, torch.device("cpu"), bos_id=cfg.bos_token_id,
                              eos_id=cfg.eos_token_id, pad_id=cfg.pad_token_id)
    prompt = format_prompt("こんにちは。", "qa_ja")
    kw = dict(max_new_tokens=24, allowed_mask=mask, eos_id=-1, device=torch.device("cpu"))
    base = generate_cached(model, tok, prompt, **kw)
    with torch.inference_mode():
        t0 = time.perf_counter()
        two = generate_cached(model, tok, prompt, speed=SpeedOptions(two_stage_lm_head=True), **kw)
        t_two = time.perf_counter() - t0
        t0 = time.perf_counter()
        base2 = generate_cached(model, tok, prompt, **kw)
        t_base = time.perf_counter() - t0
    same = sum(1 for a, b in zip(base["generated_ids"], two["generated_ids"]) if a == b)
    # 実モデルの隠れ状態で full lm_head vs 2 段 (top_clusters 別) の argmax 一致率
    agree_by_r = {}
    with torch.inference_mode():
        pids = torch.tensor([[cfg.bos_token_id] + tok.encode(prompt, add_special_tokens=False).ids])
        h, _ = model(pids, output_hidden_states=True)
        full_lg = model._project(h, use_two_stage=False)
        full_arg = full_lg.argmax(-1)
        for r in (2, 4, 8, 16):
            if r <= int(ts.n_clusters):
                ts.top_clusters = r
                tr_lg = ts(h)
                agree_by_r[str(r)] = round(float((tr_lg.argmax(-1) == full_arg).float().mean().item()), 3)
        ts.top_clusters = 4
    return {
        "vocab": V, "n_clusters": int(ts.n_clusters), "top_clusters": int(ts.top_clusters),
        "compute_ratio": round(ts.voxel_compute_ratio(), 5),
        "compute_compression_x": round(1.0 / max(ts.voxel_compute_ratio(), 1e-9), 1),
        "hidden_argmax_match_by_top_clusters": agree_by_r,
        "generated_len": len(base["generated_ids"]),
        "token_position_match_rate": round(same / max(1, len(base["generated_ids"])), 3),
        "exact_sequence_match": bool(base["generated_ids"] == two["generated_ids"]),
        "base_ms": round(1000.0 * t_base, 2), "two_stage_ms": round(1000.0 * t_two, 2),
        "speedup": round(t_base / max(t_two, 1e-9), 2),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="孤雲LLM v7 CPU 実測ベンチ")
    p.add_argument("--out", default=os.path.join("eval", "bench_v7_cpu.json"))
    p.add_argument("--quick", action="store_true")
    args = p.parse_args(argv)
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    report: Dict[str, Any] = {"generated_at": datetime.now(timezone.utc).isoformat(),
                              "device": "cpu", "torch": torch.__version__}
    print("== 1) 2 段階層 lm_head ==", flush=True)
    report["two_stage_lm_head"] = bench_two_stage(
        vocab=8192 if args.quick else 16384, d_model=512, n_clusters=256,
        top_clusters=2, iters=2 if args.quick else 3),
    print(json.dumps(report["two_stage_lm_head"], ensure_ascii=False))
    print("== 2) Prompt Lookup ==", flush=True)
    report["prompt_lookup"] = bench_prompt_lookup(quick=args.quick)
    print(json.dumps(report["prompt_lookup"], ensure_ascii=False))
    print("== 3) Early Exit / MoD ==", flush=True)
    report["early_exit_mod"] = bench_early_exit_mod(quick=args.quick)
    print(json.dumps(report["early_exit_mod"], ensure_ascii=False))
    print("== 4-5) Router Reuse / k=0 ==", flush=True)
    report["router"] = bench_router(quick=args.quick)
    print(json.dumps(report["router"], ensure_ascii=False))
    print("== 6) 多段 MTP ==", flush=True)
    report["multistage_mtp"] = bench_multistage_mtp(quick=args.quick)
    print(json.dumps(report["multistage_mtp"], ensure_ascii=False))
    print("== 7) two-stage on demo model ==", flush=True)
    report["two_stage_on_demo"] = bench_two_stage_generation()
    print(json.dumps(report["two_stage_on_demo"], ensure_ascii=False))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
            f.write("\n")
        print(f"[bench_v7] → {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
