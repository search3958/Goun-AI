#!/usr/bin/env python3
"""PyTorch (Goun-AI) CPU 基準の生成速度を測る (kouun-rs ベンチと同じ条件)。

条件: greedy (temperature 0), repetition_penalty 1.0, allowed_mask あり,
      プロンプトは kouun-rs --bench と同じ (mode auto → qa_ja の "## 指示\\nこんにちは。\\n## 回答\\n")。
      cached: forward_with_cache (KV + Mamba 状態キャッシュ) の 1 トークンずつデコード
      uncached: 毎ステップ全系列 forward (chat.py 既定)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from statistics import median

def _default_repo() -> str:
    """Goun-AI リポジトリ位置。GOUN_AI_REPO → kouun-rs/ の親 (統合配置) → 旧サンドボックス既定の順。"""
    here = os.path.dirname(os.path.abspath(__file__))
    parent = os.path.dirname(os.path.dirname(here))  # kouun-rs/tools -> Goun-AI
    env = os.environ.get("GOUN_AI_REPO")
    for cand in (env, parent, "/workspace/repos/Goun-AI"):
        if cand and os.path.exists(os.path.join(cand, "kouun", "model.py")):
            return cand
    return env or parent


REPO = _default_repo()
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import torch  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

from kouun.config import KouunConfig  # noqa: E402
from kouun.generate import build_allowed_mask  # noqa: E402
from kouun.model import KouunCache, KouunLLM  # noqa: E402

PROMPT_TEXT = "こんにちは。"
PROMPT_FORMATTED = f"## 指示\n{PROMPT_TEXT}\n## 回答\n"


def load_model(bundle: str):
    torch.set_num_threads(4)
    with open(os.path.join(bundle, "config.json"), "r", encoding="utf-8") as f:
        cfg = KouunConfig.from_dict(json.load(f))
    model = KouunLLM(cfg)
    sd_path = os.path.join(bundle, "model.safetensors")
    if os.path.exists(sd_path):
        from safetensors.torch import load_file
        sd = load_file(sd_path)
        model.load_state_dict(sd, strict=False)
    model.eval()
    tok = Tokenizer.from_file(os.path.join(bundle, "tokenizer.json"))
    return model, cfg, tok


@torch.inference_mode()
def bench_cached(model, cfg, tok, max_new: int = 64):
    ids = [cfg.bos_token_id] + tok.encode(PROMPT_FORMATTED, add_special_tokens=False).ids
    mask = build_allowed_mask(tok, cfg.vocab_size, torch.device("cpu"), cfg.bos_token_id,
                              cfg.eos_token_id, cfg.pad_token_id, 3)
    t0 = time.perf_counter()
    cache = KouunCache(model)
    cur = model.forward_with_cache(torch.tensor([ids], dtype=torch.long), cache, logits_to_keep=1)[0, -1].float()
    prefill_ms = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    out = []
    steps = 0
    for _ in range(max_new):
        nxt = int(torch.argmax(cur.masked_fill(~mask, float("-inf"))).item())
        if nxt == cfg.eos_token_id:
            break
        out.append(nxt)
        steps += 1
        if len(out) >= max_new:
            break
        cur = model.forward_with_cache(torch.tensor([[nxt]], dtype=torch.long), cache, logits_to_keep=1)[0, -1].float()
    decode_ms = (time.perf_counter() - t1) * 1000.0
    return {"prompt_tokens": len(ids), "generated_tokens": len(out), "prefill_ms": prefill_ms,
            "decode_ms": decode_ms, "ms_per_token": decode_ms / max(1, len(out)),
            "tok_per_s": 1000.0 * len(out) / max(1e-9, decode_ms), "ids": out}


@torch.inference_mode()
def bench_uncached(model, cfg, tok, max_new: int = 32):
    """chat.py 既定 (キャッシュなし) の全系列 forward。"""
    ids = [cfg.bos_token_id] + tok.encode(PROMPT_FORMATTED, add_special_tokens=False).ids
    mask = build_allowed_mask(tok, cfg.vocab_size, torch.device("cpu"), cfg.bos_token_id,
                              cfg.eos_token_id, cfg.pad_token_id, 3)
    x = list(ids)
    out = []
    t0 = time.perf_counter()
    for _ in range(max_new):
        logits, _ = model(torch.tensor([x], dtype=torch.long), logits_to_keep=1)
        nxt = int(torch.argmax(logits[0, -1].float().masked_fill(~mask, float("-inf"))).item())
        if nxt == cfg.eos_token_id:
            break
        out.append(nxt)
        x.append(nxt)
        if len(out) >= max_new:
            break
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {"generated_tokens": len(out), "decode_ms": elapsed_ms,
            "ms_per_token": elapsed_ms / max(1, len(out)),
            "tok_per_s": 1000.0 * len(out) / max(1e-9, elapsed_ms), "ids": out}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--bundle", required=True)
    p.add_argument("--max-new", type=int, default=64)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--uncached", action="store_true")
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)
    model, cfg, tok = load_model(args.bundle)
    runs = []
    for r in range(args.repeats):
        runs.append(bench_cached(model, cfg, tok, args.max_new))
    cached = {
        "mode": "cached",
        "repeats": runs,
        "median_ms_per_token": median([r["ms_per_token"] for r in runs]),
        "median_tok_per_s": median([r["tok_per_s"] for r in runs]),
        "prefill_ms_warm": runs[-1]["prefill_ms"],
        "generated_ids": runs[0]["ids"],
        "n_params": sum(p.numel() for p in model.parameters()),
    }
    res = {"bundle": args.bundle, "cached": cached}
    if args.uncached:
        u = bench_uncached(model, cfg, tok, min(args.max_new, 32))
        res["uncached"] = u
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: ({kk: vv for kk, vv in v.items() if kk not in ("repeats",)} if isinstance(v, dict) else v)
                      for k, v in res.items()}, ensure_ascii=False)[:600])
    return 0


if __name__ == "__main__":
    sys.exit(main())
