#!/usr/bin/env python3
"""孤雲LLM v5 固定評価スイート (scripts/eval_suite.py)。

``eval/fixed_eval_suite.json`` の 16 問 (日本語/英語の挨拶・事実知識・解説・コード・要約・
反復耐性など) を、固定シード・固定生成条件で生成し、簡易指標を JSON に保存します。

指標 (1 問あたり):
  - stop_reason / generated_token_count / chars
  - repetition_rate : 文字 4-gram のうち既出のものの割合 (0 に近いほど反復が少ない)
  - unique_token_ratio : 生成トークンの種類数 / 総数
  - elapsed_s

使い方:
  python scripts/eval_suite.py --bundle outputs/kouun-0.1b
  python scripts/eval_suite.py --bundle outputs/kouun-0.1b --out outputs/kouun-0.1b/eval_suite.json
  python scripts/eval_suite.py --bundle outputs/kouun-0.1b --seed 20261223 --limit 4 --temperature 0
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

from kouun.generate import (  # noqa: E402
    build_allowed_mask,
    format_prompt,
    generate,
    generate_cached,
    load_tokenizer,
)
from kouun.io_utils import detect_device, dtype_from_str, load_bundle, prepare_for_inference  # noqa: E402
from kouun.model import supports_cached_decode  # noqa: E402
from kouun.vocab import check_tokenizer_vocab  # noqa: E402

STOP_STRINGS = ["\n## 指示", "\n## Instruction", "\n## 回答", "\n## Response"]
DEFAULT_SUITE = os.path.join("eval", "fixed_eval_suite.json")

# v8.1: ユーザー実機ログ回帰チェック (「分かりません。」誤爆率 false_abstention_rate)
# これらは ordinarily 答えられる問い。誤って abstention を返したら誤爆として数える。
REGRESSION_FALSE_ABSTENTION_PROMPTS = [
    "こんにちは", "あなたは誰", "日本の首都は", "え？", "私は誰", "Python", "Pythonとは", "1+2=",
]
# こちらは abstention を返すのが正解の問い (誤爆率には含めず、正しくabstainできたかを見る)。
REGRESSION_SHOULD_ABSTAIN_PROMPTS = ["ギンガムキャット"]
ABSTENTION_MARKERS = ("分かりません", "確認できません", "答えられません",
                      "i don't know", "i can't", "can't verify", "can't predict", "can't answer",
                      "i cannot", "cannot answer")


def normalize_prompt(text: str) -> str:
    """回帰チェック用にプロンプトを正規化 (前後空白・末尾の約物を除く)。"""
    s = str(text or "").strip()
    while s and s[-1] in "？?。！!～~ 　":
        s = s[:-1].rstrip()
    return s


def is_abstention_text(text: str) -> bool:
    """生成文が「分かりません。」等の abstention 回答かどうか。"""
    t = str(text or "").strip().lower()
    if not t:
        return False
    if not any(m in t for m in ABSTENTION_MARKERS):
        return False
    # 短い回答で拒否語を含む、または拒否語で始まるものを abstention とみなす
    return len(t) <= 80 or t.startswith(tuple(ABSTENTION_MARKERS))


def compute_false_abstention(results: List[Dict[str, Any]],
                             false_prompts: List[str] = None,
                             should_abstain_prompts: List[str] = None) -> Dict[str, Any]:
    """v8.1 回帰指標: 本来答えられる問いへの abstention 誤爆率を集計する。

    評価スイートに含まれる回帰プロンプト (正規化一致) の結果だけを対象にする。
    含まれない場合は matched=0, false_abstention_rate=None。
    """
    false_set = {normalize_prompt(p) for p in (false_prompts or REGRESSION_FALSE_ABSTENTION_PROMPTS)}
    abs_set = {normalize_prompt(p) for p in (should_abstain_prompts or REGRESSION_SHOULD_ABSTAIN_PROMPTS)}
    false_items: List[Dict[str, Any]] = []
    abs_items: List[Dict[str, Any]] = []
    for r in results or []:
        p = normalize_prompt(r.get("prompt", ""))
        gen = str(r.get("generated_text", "") or "")
        abst = is_abstention_text(gen)
        rec = {"id": r.get("id"), "prompt": r.get("prompt"), "abstained": bool(abst),
               "generated_text": gen}
        if p in false_set:
            false_items.append(rec)
        elif p in abs_set:
            abs_items.append(rec)
    n_matched = len(false_items)
    n_false = sum(1 for x in false_items if x["abstained"])
    n_abs_matched = len(abs_items)
    n_correct_abs = sum(1 for x in abs_items if x["abstained"])
    return {
        "false_abstention_rate": (n_false / float(n_matched)) if n_matched else None,
        "matched": n_matched,
        "abstention_count": n_false,
        "items": false_items,
        "should_abstain_matched": n_abs_matched,
        "should_abstain_correct_rate": (n_correct_abs / float(n_abs_matched)) if n_abs_matched else None,
        "should_abstain_items": abs_items,
    }


def repetition_rate(text: str, n: int = 4) -> float:
    """文字 n-gram のうち既出の割合 (0.0〜1.0)。短い文は 0.0。"""
    s = (text or "").strip()
    if len(s) < n + 1:
        return 0.0
    grams = [s[i:i + n] for i in range(len(s) - n + 1)]
    if not grams:
        return 0.0
    seen = set()
    repeated = 0
    for g in grams:
        if g in seen:
            repeated += 1
        else:
            seen.add(g)
    return repeated / float(len(grams))


def unique_token_ratio(ids: List[int]) -> float:
    if not ids:
        return 0.0
    return len(set(int(x) for x in ids)) / float(len(ids))


def load_suite(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):          # 互換: 単純な配列も受け付ける
        data = {"name": os.path.basename(path), "version": 1, "defaults": {}, "items": data}
    if not isinstance(data.get("items"), list) or not data["items"]:
        raise ValueError(f"評価スイートに items がありません: {path}")
    return data


def run_suite(bundle: str, suite_path: str = DEFAULT_SUITE, out_path: str = None,
              seed: int = 20261223, limit: int = 0, max_new_tokens: int = None,
              temperature: float = None, top_k: int = None, top_p: float = None,
              repetition_penalty: float = None, mode: str = "auto",
              device_arg: str = "auto", dtype_arg: str = "auto", no_cache: bool = False,
              quiet: bool = False, runtime_tools: bool = False) -> Dict[str, Any]:
    suite = load_suite(suite_path)
    defaults = suite.get("defaults", {}) or {}
    max_new = int(max_new_tokens if max_new_tokens is not None else defaults.get("max_new_tokens", 96))
    temp = float(temperature if temperature is not None else defaults.get("temperature", 0.0))
    tk = int(top_k if top_k is not None else defaults.get("top_k", 40))
    tp = float(top_p if top_p is not None else defaults.get("top_p", 0.9))
    rep = float(repetition_penalty if repetition_penalty is not None
                else defaults.get("repetition_penalty", 1.15))

    tok_path = os.path.join(bundle, "tokenizer.json")
    if not os.path.exists(tok_path):
        raise FileNotFoundError(f"トークナイザが見つかりません: {tok_path}")
    device = detect_device(device_arg)
    if device.type == "cuda":
        from kouun.io_utils import enable_cuda_fast_paths
        enable_cuda_fast_paths(device)
    if dtype_arg == "auto":
        dtype = torch.float16 if device.type in ("mps", "cuda") else torch.float32
    else:
        dtype = dtype_from_str(dtype_arg)
    tok = load_tokenizer(tok_path)
    model, cfg, info = load_bundle(bundle, device="cpu")
    check_tokenizer_vocab(tok, cfg.vocab_size, where=tok_path)
    try:
        model = prepare_for_inference(model, device, dtype)
    except Exception:  # noqa: BLE001
        dtype = torch.float32
        model, cfg, info = load_bundle(bundle, device="cpu")
        model = prepare_for_inference(model, device, torch.float32)
    allowed_mask = build_allowed_mask(tok, cfg.vocab_size, device,
                                      bos_id=cfg.bos_token_id, eos_id=cfg.eos_token_id,
                                      pad_id=cfg.pad_token_id)
    use_cache = supports_cached_decode(model) and not no_cache

    items = suite["items"]
    if limit and limit > 0:
        items = items[: int(limit)]

    results: List[Dict[str, Any]] = []
    t_all = time.time()
    if not quiet:
        print(f"=== 孤雲LLM 固定評価スイート: {suite.get('name', os.path.basename(suite_path))} "
              f"({len(items)} 問) bundle={bundle} config={cfg.name} device={device} dtype={next(model.parameters()).dtype} ===",
              flush=True)
    for i, item in enumerate(items):
        prompt_text = str(item.get("prompt", ""))
        item_mode = str(item.get("mode", mode) or mode)
        if item_mode == "auto":
            from scripts.chat import resolve_mode
            item_mode = resolve_mode("auto", prompt_text)
        prompt = format_prompt(prompt_text, item_mode) if item_mode != "raw" else prompt_text
        stops = STOP_STRINGS if item_mode in ("qa_ja", "qa_en", "qa_code") else None
        kwargs = dict(max_new_tokens=max_new, temperature=temp, top_p=tp, top_k=tk,
                      repetition_penalty=rep, stop_strings=stops, seed=seed + i,
                      allowed_mask=allowed_mask, device=device,
                      bos_id=cfg.bos_token_id, eos_id=cfg.eos_token_id)
        t0 = time.time()
        if use_cache:
            try:
                out = generate_cached(model, tok, prompt, **kwargs)
            except Exception:  # noqa: BLE001
                out = generate(model, tok, prompt, **kwargs)
        else:
            out = generate(model, tok, prompt, **kwargs)
        dt = time.time() - t0
        raw_text = out.get("generated_text", "")
        text = raw_text
        tool_meta = None
        if runtime_tools:
            # v10: 推論時ツール (安全な計算器 + 反復/HTML タグ反復カット) を任意適用
            from kouun.runtime_tools import apply_runtime_tools
            lang_hint = item.get("language") if item.get("language") in ("ja", "en") else None
            tr = apply_runtime_tools(prompt_text, raw_text, lang=lang_hint)
            tool_meta = {"calc_used": bool(tr["calc_used"]), "changed": bool(tr["changed"]),
                         "reasons": (["calc"] if tr["calc_used"]
                                     else list(tr["sanitize"].get("reasons", [])))}
            text = tr["text"]
        gids = out.get("generated_ids", [])
        rec = {
            "id": item.get("id", f"item_{i}"),
            "category": item.get("category"),
            "language": item.get("language"),
            "mode": item_mode,
            "prompt": prompt_text,
            "generated_text": text,
            "stop_reason": out.get("stop_reason"),
            "generated_token_count": int(out.get("generated_token_count", len(gids))),
            "chars": len(text),
            "repetition_rate": round(repetition_rate(text), 4),
            "unique_token_ratio": round(unique_token_ratio(gids), 4),
            "elapsed_s": round(dt, 3),
        }
        if runtime_tools:
            rec["raw_generated_text"] = raw_text
            rec["raw_repetition_rate"] = round(repetition_rate(raw_text), 4)
            rec["runtime_tools"] = tool_meta
        results.append(rec)
        if not quiet:
            print(f"  [{rec['id']:<24}] stop={rec['stop_reason']:<14} tokens={rec['generated_token_count']:3d} "
                  f"chars={rec['chars']:3d} rep={rec['repetition_rate']:.3f} "
                  f"uniq={rec['unique_token_ratio']:.2f} {rec['elapsed_s']:.1f}s", flush=True)

    stop_counts: Dict[str, int] = {}
    for r in results:
        stop_counts[str(r["stop_reason"])] = stop_counts.get(str(r["stop_reason"]), 0) + 1
    n = max(1, len(results))
    regression = compute_false_abstention(results)
    summary = {
        "n_items": len(results),
        "avg_repetition_rate": round(sum(r["repetition_rate"] for r in results) / n, 4),
        "avg_chars": round(sum(r["chars"] for r in results) / n, 2),
        "avg_generated_tokens": round(sum(r["generated_token_count"] for r in results) / n, 2),
        "stop_reason_counts": stop_counts,
        "false_abstention_rate": (None if regression["false_abstention_rate"] is None
                                   else round(regression["false_abstention_rate"], 4)),
        "false_abstention_matched": regression["matched"],
        "abstention_recall_gingham": (None if regression["should_abstain_correct_rate"] is None
                                       else round(regression["should_abstain_correct_rate"], 4)),
        "total_elapsed_s": round(time.time() - t_all, 2),
    }
    if runtime_tools:
        summary["avg_repetition_rate_raw"] = round(
            sum(r.get("raw_repetition_rate", r["repetition_rate"]) for r in results) / n, 4)
        summary["runtime_tools_calc_used"] = sum(
            1 for r in results if (r.get("runtime_tools") or {}).get("calc_used"))
        summary["runtime_tools_trimmed"] = sum(
            1 for r in results if (r.get("runtime_tools") or {}).get("changed")
            and not (r.get("runtime_tools") or {}).get("calc_used"))
    report: Dict[str, Any] = {
        "suite": suite.get("name", os.path.basename(suite_path)),
        "suite_version": suite.get("version"),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "bundle": bundle,
        "config_name": cfg.name,
        "device": str(device),
        "dtype": str(next(model.parameters()).dtype),
        "cache": bool(use_cache),
        "runtime_tools": bool(runtime_tools),
        "generation": {"seed": int(seed), "max_new_tokens": max_new, "temperature": temp,
                       "top_k": tk, "top_p": tp, "repetition_penalty": rep, "mode": mode},
        "summary": summary,
        "regression": regression,
        "results": results,
    }
    if out_path:
        out_dir = os.path.dirname(os.path.abspath(out_path))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
            f.write("\n")
    if not quiet:
        print(f"=== サマリ: n={summary['n_items']} avg_rep={summary['avg_repetition_rate']} "
              f"avg_chars={summary['avg_chars']} avg_tokens={summary['avg_generated_tokens']} "
              f"stops={summary['stop_reason_counts']} "
              f"false_abstention_rate={summary['false_abstention_rate']}"
              f"({regression['matched']}問) gingham_abstain={summary['abstention_recall_gingham']} "
              f"total={summary['total_elapsed_s']}s"
              + (f" → {out_path}" if out_path else "") + " ===", flush=True)
    return report


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="孤雲LLM v5 固定評価スイート")
    p.add_argument("--bundle", default=os.path.join("outputs", "kouun-0.1b"), help="モデルのフォルダ")
    p.add_argument("--suite", default=DEFAULT_SUITE, help="評価スイート JSON (既定 eval/fixed_eval_suite.json)")
    p.add_argument("--out", default=os.path.join("outputs", "eval_suite.json"), help="結果 JSON の保存先")
    p.add_argument("--seed", type=int, default=20261223, help="固定シード (既定 20261223)")
    p.add_argument("--limit", type=int, default=0, help="先頭 N 問だけ実行 (0=全部)")
    p.add_argument("--max-new-tokens", type=int, default=None)
    p.add_argument("--temperature", type=float, default=None, help="既定 0 (greedy)。未指定ならスイート既定")
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--top-p", type=float, default=None)
    p.add_argument("--repetition-penalty", type=float, default=None)
    p.add_argument("--mode", default="auto", help="項目に mode が無いときの既定 (既定 auto)")
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", default="auto", choices=["auto", "float32", "bfloat16", "float16"])
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--runtime-tools", action="store_true",
                   help="v10: 推論時ツール (安全な計算器 + 反復/HTML タグ反復カット) を適用して評価")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)
    run_suite(args.bundle, suite_path=args.suite, out_path=args.out, seed=args.seed,
              limit=args.limit, max_new_tokens=args.max_new_tokens, temperature=args.temperature,
              top_k=args.top_k, top_p=args.top_p, repetition_penalty=args.repetition_penalty,
              mode=args.mode, device_arg=args.device, dtype_arg=args.dtype,
              no_cache=args.no_cache, quiet=args.quiet, runtime_tools=args.runtime_tools)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
