#!/usr/bin/env python3
"""最適化ベンチマーク (CPU 実測): キャッシュ生成 vs 全系列再 forward / MoE sparse vs capacity。

例:
  python scripts/bench_optimizations.py
  python scripts/bench_optimizations.py --skip-05b
  python scripts/bench_optimizations.py --max-new-tokens 24 --repeat 2

出力: 等価性 (logits max|Δ| / 生成トークン一致) と速度 (秒, ms/token, tok/s)。
環境に CUDA があれば `--device cuda` で GPU 実測も可能。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from kouun.config import KouunConfig  # noqa: E402
from kouun.generate import build_allowed_mask, generate, generate_cached  # noqa: E402
from kouun.model import KouunCache, KouunLLM  # noqa: E402
from tests._common import build_tiny_tokenizer, make_tiny_model  # noqa: E402


def build_wordlevel_tokenizer(vocab_size: int = 32768):
    """0.05b ベンチ用の軽量 WordLevel トークナイザ (特殊トークン 0..3 + w0..w{N-4})。"""
    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab = {"<|bos|>": 0, "<|eos|>": 1, "<|pad|>": 2, "<|unk|>": 3}
    for i in range(max(0, vocab_size - 4)):
        vocab[f"w{i}"] = i + 4
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<|unk|>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    return tok


def bench_generate(model, tok, prompt, max_new_tokens, device, allowed_mask=True, repeat=1):
    mask = None
    if allowed_mask:
        mask = build_allowed_mask(tok, model.cfg.vocab_size, device,
                                  bos_id=model.cfg.bos_token_id, eos_id=model.cfg.eos_token_id,
                                  pad_id=model.cfg.pad_token_id)
    kw = dict(max_new_tokens=max_new_tokens, temperature=0, top_p=0.9, top_k=0,
              repetition_penalty=1.0, allowed_mask=mask, device=device,
              bos_id=model.cfg.bos_token_id, eos_id=-1)   # EOS 停止なしで固定トークン数を生成
    t0 = time.perf_counter()
    for _ in range(repeat):
        full = generate(model, tok, prompt, **kw)
    t_full = (time.perf_counter() - t0) / repeat
    t0 = time.perf_counter()
    for _ in range(repeat):
        cached = generate_cached(model, tok, prompt, **kw)
    t_cached = (time.perf_counter() - t0) / repeat
    same_ids = full["generated_ids"] == cached["generated_ids"]
    n_full = max(1, full["generated_token_count"])
    n_cached = max(1, cached["generated_token_count"])
    return {
        "tokens_equal": same_ids,
        "n_tokens": full["generated_token_count"],
        "full_s": t_full, "cached_s": t_cached,
        "full_ms_per_token": t_full * 1000.0 / n_full,
        "cached_ms_per_token": t_cached * 1000.0 / n_cached,
        "full_tok_per_s": n_full / max(t_full, 1e-9),
        "cached_tok_per_s": n_cached / max(t_cached, 1e-9),
        "speedup": t_full / max(t_cached, 1e-9),
        "full_ids_head": full["generated_ids"][:8],
        "cached_ids_head": cached["generated_ids"][:8],
    }


def logits_equivalence(model, ids, device):
    model.eval()
    with torch.no_grad():
        full_logits, _ = model(ids)
        cache = KouunCache(model)
        out = []
        # 前半 prefill + 後半 1 トークンずつ
        half = max(1, ids.shape[1] // 2)
        out.append(model.forward_with_cache(ids[:, :half], cache))
        for t in range(half, ids.shape[1]):
            out.append(model.forward_with_cache(ids[:, t:t + 1], cache))
        cat = torch.cat(out, dim=1)
    diff = (cat - full_logits).abs().max().item()
    return {"shape": list(ids.shape), "max_abs_diff": diff}


def bench_moe(layer_moe, n_tokens, d_model, device, reps=3, batch=8):
    """同一 MoE 層で sparse / capacity を比較。"""
    T = n_tokens // batch
    x = torch.randn(batch, T, d_model, device=device)
    layer_moe.eval()
    times = {}
    with torch.no_grad():
        for mode in ("sparse", "capacity"):
            # warmup
            layer_moe(x, moe_mode=mode)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for _ in range(reps):
                layer_moe(x, moe_mode=mode)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            times[mode] = (time.perf_counter() - t0) / reps
    return {"n_tokens": n_tokens, "d_model": d_model,
            "sparse_ms": times["sparse"] * 1000.0, "capacity_ms": times["capacity"] * 1000.0,
            "capacity_speedup": times["sparse"] / max(times["capacity"], 1e-9)}


def main(argv=None):
    p = argparse.ArgumentParser(description="孤雲LLM 最適化ベンチマーク (CPU/GPU)")
    p.add_argument("--device", default="cpu", help="cpu | cuda (既定 cpu)")
    p.add_argument("--max-new-tokens", type=int, default=24)
    p.add_argument("--repeat", type=int, default=2)
    p.add_argument("--skip-05b", action="store_true", help="0.05b プリセットの重い生成ベンチを省略")
    p.add_argument("--json", default=None, help="結果 JSON の保存先 (任意)")
    args = p.parse_args(argv)
    device = torch.device(args.device)
    results = {}
    print(f"device={device}  torch={torch.__version__}  threads={torch.get_num_threads()}", flush=True)

    # ---------- 1) tiny モデル (テスト用極小) ----------
    tok_tiny = build_tiny_tokenizer(vocab_size=160)
    vocab_tiny = len(tok_tiny.get_vocab())
    model_tiny, cfg_tiny = make_tiny_model(seed=11, vocab_size=vocab_tiny)
    model_tiny.to(device)
    prompt_tiny = "こんにちは。" * 4
    g = torch.Generator().manual_seed(3)
    ids_tiny = torch.randint(4, vocab_tiny, (2, 20), generator=g).to(device)
    res_tiny = {
        "logits": logits_equivalence(model_tiny, ids_tiny, device),
        "generate": bench_generate(model_tiny, tok_tiny, prompt_tiny, args.max_new_tokens,
                                   device, repeat=args.repeat),
        "moe": bench_moe(model_tiny.layers[0].moe, n_tokens=4096, d_model=cfg_tiny.d_model,
                         device=device, reps=3, batch=16),
    }
    results["tiny"] = res_tiny
    print("\n=== tiny model (d_model=64, 4 layers, MoE 12 experts) ===", flush=True)
    print(f"  logits max|Δ| (cached vs full) : {res_tiny['logits']['max_abs_diff']:.3e}")
    gg = res_tiny["generate"]
    print(f"  generate greedy {gg['n_tokens']} tok (ids equal={gg['tokens_equal']}): "
          f"full {gg['full_s']:.3f}s ({gg['full_ms_per_token']:.1f} ms/tok, {gg['full_tok_per_s']:.1f} tok/s) vs "
          f"cached {gg['cached_s']:.3f}s ({gg['cached_ms_per_token']:.1f} ms/tok, {gg['cached_tok_per_s']:.1f} tok/s) "
          f"→ {gg['speedup']:.2f}x")
    mm = res_tiny["moe"]
    print(f"  MoE {mm['n_tokens']} tok: sparse {mm['sparse_ms']:.1f} ms / capacity {mm['capacity_ms']:.1f} ms "
          f"→ {mm['capacity_speedup']:.2f}x")

    # ---------- 2) outputs/demo バンドル (実学習済み tiny, 存在すれば) ----------
    demo_dir = ROOT / "outputs" / "demo"
    if (demo_dir / "config.json").exists() and (demo_dir / "model.safetensors").exists():
        from kouun.generate import load_tokenizer
        from kouun.io_utils import load_bundle, prepare_for_inference
        tok_demo = load_tokenizer(str(demo_dir / "tokenizer.json"))
        model_demo, cfg_demo, _ = load_bundle(str(demo_dir), device="cpu")
        model_demo = prepare_for_inference(model_demo, device, torch.float32).to(device)
        g = torch.Generator().manual_seed(5)
        ids_demo = torch.randint(4, len(tok_demo.get_vocab()), (2, 20), generator=g).to(device)
        res_demo = {
            "logits": logits_equivalence(model_demo, ids_demo, device),
            "generate": bench_generate(model_demo, tok_demo, "こんにちは。" * 4,
                                       args.max_new_tokens, device, repeat=args.repeat),
        }
        results["demo"] = res_demo
        print("\n=== outputs/demo (実学習済み 600 vocab tiny) ===", flush=True)
        print(f"  logits max|Δ| (cached vs full) : {res_demo['logits']['max_abs_diff']:.3e}")
        gg = res_demo["generate"]
        print(f"  generate greedy {gg['n_tokens']} tok (ids equal={gg['tokens_equal']}): "
              f"full {gg['full_s']:.3f}s ({gg['full_ms_per_token']:.1f} ms/tok, {gg['full_tok_per_s']:.1f} tok/s) vs "
              f"cached {gg['cached_s']:.3f}s ({gg['cached_ms_per_token']:.1f} ms/tok, {gg['cached_tok_per_s']:.1f} tok/s) "
              f"→ {gg['speedup']:.2f}x")

    # ---------- 3) 0.05b プリセット (ランダム初期化, vocab=32768) ----------
    if not args.skip_05b:
        vocab05 = 32768
        tok05 = build_wordlevel_tokenizer(vocab05)
        cfg05 = KouunConfig.from_preset("0.05b").with_overrides(vocab_size=vocab05)
        torch.manual_seed(1)
        model05 = KouunLLM(cfg05).eval().to(device)
        prompt05 = " ".join(f"w{100 + i}" for i in range(8))
        g = torch.Generator().manual_seed(7)
        ids05 = torch.randint(4, vocab05, (1, 16), generator=g).to(device)
        n05 = max(4, min(args.max_new_tokens, 8))
        res05 = {
            "logits": logits_equivalence(model05, ids05, device),
            "generate": bench_generate(model05, tok05, prompt05, n05, device, repeat=1),
            "moe": bench_moe(model05.layers[0].moe, n_tokens=1024, d_model=cfg05.d_model,
                             device=device, reps=2, batch=4),
        }
        results["0.05b"] = res05
        print("\n=== 0.05b preset (random init, vocab=32768, CPU) ===", flush=True)
        print(f"  logits max|Δ| (cached vs full) : {res05['logits']['max_abs_diff']:.3e}")
        gg = res05["generate"]
        print(f"  generate greedy {gg['n_tokens']} tok (ids equal={gg['tokens_equal']}): "
              f"full {gg['full_s']:.2f}s ({gg['full_ms_per_token']:.1f} ms/tok, {gg['full_tok_per_s']:.2f} tok/s) vs "
              f"cached {gg['cached_s']:.2f}s ({gg['cached_ms_per_token']:.1f} ms/tok, {gg['cached_tok_per_s']:.2f} tok/s) "
              f"→ {gg['speedup']:.2f}x")
        mm = res05["moe"]
        print(f"  MoE {mm['n_tokens']} tok: sparse {mm['sparse_ms']:.1f} ms / capacity {mm['capacity_ms']:.1f} ms "
              f"→ {mm['capacity_speedup']:.2f}x")

    if args.json:
        Path(args.json).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nJSON 保存: {args.json}")


if __name__ == "__main__":
    main()
