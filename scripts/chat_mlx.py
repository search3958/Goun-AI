#!/usr/bin/env python3
"""孤雲LLM v6 — MLX / Metal 推論 CLI (Apple Silicon 向け)。

MLX が利用可能なら scripts/export_mlx.py で変換した MLX バンドルを読み込んで高速推論します。
MLX が未インストール (Linux / Intel Mac など) の場合は、明確な導入手順を表示して exit code 2 で終了します。

使い方 (Apple Silicon Mac):
  pip install mlx
  python scripts/export_mlx.py --bundle outputs/kouun-0.1b --out outputs/kouun-0.1b-mlx --quantize int4
  python scripts/chat_mlx.py --bundle outputs/kouun-0.1b-mlx --prompt "日本の首都は？"
  python scripts/chat_mlx.py --bundle outputs/kouun-0.1b-mlx --prompt "What is Python?" --mode qa_en
  python scripts/chat_mlx.py --bundle outputs/kouun-0.1b-mlx --bench --max-new-tokens 32

※ 正直な未検証事項: 実機 M2 Pro での tok/s (目標 3,000+ tok/s) は未計測です。
   Linux sandbox では MLX が動かないため、このスクリプトはガード (未導入時の明快な案内) と
   構文・変換ロジックのみ検証しています。
"""
from __future__ import annotations

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from kouun.mlx_model import (  # noqa: E402
    MLX_AVAILABLE,
    MLX_INSTALL_HELP,
    MLXKouun,
    load_mlx_bundle,
    mlx_available,
)

STOP_STRINGS = ["\n## 指示", "\n## Instruction", "\n## 回答", "\n## Response"]


def _has_cjk(text: str) -> bool:
    for ch in text:
        o = ord(ch)
        if 0x3040 <= o <= 0x30FF or 0x4E00 <= o <= 0x9FFF or 0xAC00 <= o <= 0xD7AF:
            return True
    return False


def _format_prompt(text: str, mode: str) -> str:
    if mode == "auto":
        mode = "qa_ja" if _has_cjk(text) else "qa_en"
    if mode == "raw":
        return text
    if mode == "qa_ja":
        return f"## 指示\n{text}\n## 回答\n"
    return f"## Instruction\n{text}\n## Response\n"


def _trim_stops(text: str, stops) -> str:
    if not stops:
        return text
    best = None
    for s in stops:
        p = text.find(s)
        if p != -1 and (best is None or p < best):
            best = p
    return text[:best] if best is not None else text


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="孤雲LLM v6 MLX 推論 CLI (Apple Silicon 向け)")
    p.add_argument("--bundle", default=os.path.join("outputs", "kouun-0.1b-mlx"),
                   help="export_mlx.py で変換した MLX バンドルフォルダ")
    p.add_argument("--prompt", default=None, help="1 回だけ生成するプロンプト")
    p.add_argument("--mode", default="auto", choices=["auto", "qa_ja", "qa_en", "raw", "qa_code"])
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--temperature", type=float, default=0.0, help="0 で greedy")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--no-stop", action="store_true")
    p.add_argument("--bench", action="store_true", help="短いプロンプトで生成速度 (tok/s) を計測")
    p.add_argument("--repl", action="store_true", help="対話ループ (簡易)")
    args = p.parse_args(argv)

    # ---- MLX ガード: 未導入なら明快な導入手順を表示して終了 ----
    if not mlx_available():
        print(MLX_INSTALL_HELP, file=sys.stderr)
        print(f"[chat_mlx] MLX_AVAILABLE={MLX_AVAILABLE} (Linux sandbox では未検証のため guard のみ動作)",
              file=sys.stderr)
        return 2

    if not os.path.isdir(args.bundle):
        print(f"エラー: MLX バンドルが見つかりません: {args.bundle}\n"
              "先に scripts/export_mlx.py で変換してください。", file=sys.stderr)
        return 1
    tok_path = os.path.join(args.bundle, "tokenizer.json")
    if not os.path.exists(tok_path):
        print(f"エラー: tokenizer.json が見つかりません: {tok_path}", file=sys.stderr)
        return 1
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tok_path)
    cfg, weights, qmeta = load_mlx_bundle(args.bundle)
    model = MLXKouun(cfg, weights, qmeta)
    print(f"孤雲LLM MLX 読込完了: bundle={args.bundle} config={cfg.get('name')} "
          f"quant={qmeta and 'int4' or 'none'}", flush=True)

    def run_one(prompt_text: str) -> None:
        prompt = _format_prompt(prompt_text, args.mode)
        ids = tok.encode(prompt, add_special_tokens=False).ids
        t0 = time.time()
        out_ids = model.generate(ids, max_new_tokens=args.max_new_tokens,
                                 temperature=args.temperature, seed=args.seed)
        dt = time.time() - t0
        text = tok.decode(out_ids, skip_special_tokens=True)
        if not args.no_stop and args.mode != "raw":
            text = _trim_stops(text, STOP_STRINGS)
        tps = (len(out_ids) / dt) if dt > 0 else 0.0
        print(text)
        print(f"\n[{len(out_ids)} tokens, {dt:.2f}s, {tps:.1f} tok/s]", file=sys.stderr)

    if args.bench:
        prompt_text = "日本の首都はどこですか？" if _has_cjk(args.prompt or "日本") else "What is Python?"
        args.prompt = prompt_text
        run_one(prompt_text)
        return 0
    if args.prompt is not None:
        run_one(args.prompt)
        return 0
    if args.repl:
        while True:
            try:
                line = input("\nあなた> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not line or line in ("/quit", "/exit"):
                break
            run_one(line)
        return 0
    print("--prompt か --bench か --repl を指定してください。", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
