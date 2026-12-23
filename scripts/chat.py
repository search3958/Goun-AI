#!/usr/bin/env python3
"""孤雲LLM ターミナル対話 CLI。

例:
  # 対話モード（入力を打つと答えてくれる）
  python scripts/chat.py --bundle outputs/kouun-0.05b

  # 1 回だけ聞く（非対話）
  python scripts/chat.py --bundle outputs/kouun-0.05b --mode qa_ja --prompt "日本の首都はどこですか？"

  # 英語 / コードのプロンプト形式
  python scripts/chat.py --bundle outputs/kouun-0.05b --mode qa_en --prompt "What is Python?"

  # 生プロンプトの続きを生成
  python scripts/chat.py --bundle outputs/kouun-0.05b --mode raw --prompt "孤雲LLMは"

デバイスは Mac なら MPS (無ければ CPU)、GPU があれば CUDA を自動選択。
対話中コマンド: /mode qa_ja|qa_en|raw, /temp 0.8, /top_p 0.9, /max 128, /seed 1234, /help, /quit
"""
from __future__ import annotations

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch  # noqa: E402

from kouun.generate import build_allowed_mask, format_prompt, generate, load_tokenizer  # noqa: E402
from kouun.io_utils import detect_device, dtype_from_str, load_bundle, prepare_for_inference  # noqa: E402

HELP_TEXT = """コマンド:
  /mode qa_ja|qa_en|raw   プロンプト形式を切替（qa_ja=「## 指示 … ## 回答」, qa_en=「## Instruction … ## Response」, raw=そのまま）
  /temp <値>              temperature (0 で greedy)
  /top_p <値>             top_p
  /max <値>               最大生成トークン数
  /seed <値>              乱数シード (none で無効)
  /raw <テキスト>         mode に関係なく raw プロンプトで生成
  /help                   このヘルプ
  /quit, /exit            終了"""


def main(argv=None):
    p = argparse.ArgumentParser(description="孤雲LLM 対話 CLI")
    p.add_argument("--bundle", type=str, default=os.path.join("outputs", "kouun-0.05b"),
                   help="モデルの保存フォルダ (config.json / 重み / tokenizer.json がある場所)")
    p.add_argument("--tokenizer", type=str, default=None, help="tokenizer.json を別の場所から読む場合")
    p.add_argument("--mode", default="qa_ja", choices=["qa_ja", "qa_en", "qa_code", "raw"],
                   help="プロンプト形式 (既定 qa_ja)")
    p.add_argument("--temperature", type=float, default=0.8, help="0 で greedy (既定 0.8)")
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", default="auto", help="auto | cpu | mps | cuda | cuda:N")
    p.add_argument("--dtype", default="auto", choices=["auto", "float32", "bfloat16", "float16"],
                   help="推論 dtype。auto は Mac/CPU → float32、CUDA は対応に応じて bfloat16/float32")
    p.add_argument("--prompt", type=str, default=None,
                   help="これを指定すると 1 回だけ生成して終了 (非対話。--mode の形式でラップされる)")
    p.add_argument("--no-format", action="store_true", help="--prompt を mode でラップせずそのまま渡す")
    args = p.parse_args(argv)

    if not os.path.isdir(args.bundle):
        print(f"エラー: バンドルフォルダが見つかりません: {args.bundle}\n"
              f"先に学習 (scripts/train.py) か demo (scripts/run_mac_demo.sh) を実行してください。", file=sys.stderr)
        sys.exit(1)
    tok_path = args.tokenizer or os.path.join(args.bundle, "tokenizer.json")
    if not os.path.exists(tok_path):
        print(f"エラー: トークナイザが見つかりません: {tok_path}", file=sys.stderr)
        sys.exit(1)

    device = detect_device(args.device)
    dtype = None if args.dtype == "auto" else dtype_from_str(args.dtype)
    tok = load_tokenizer(tok_path)
    model, cfg, info = load_bundle(args.bundle, device="cpu")
    model = prepare_for_inference(model, device, dtype)
    vocab_actual = len(tok.get_vocab())
    allowed_mask = build_allowed_mask(tok, cfg.vocab_size, device,
                                      bos_id=cfg.bos_token_id, eos_id=cfg.eos_token_id,
                                      pad_id=cfg.pad_token_id)
    print(f"孤雲LLM 読込完了: bundle={args.bundle} config={cfg.name} weights={info['format']} "
          f"device={device} dtype={next(model.parameters()).dtype} vocab={vocab_actual:,}/{cfg.vocab_size:,} "
          f"max_seq_len={cfg.max_seq_len}", flush=True)

    state = {
        "mode": args.mode, "temperature": args.temperature, "top_p": args.top_p,
        "max_new_tokens": args.max_new_tokens, "seed": args.seed,
    }

    def ask(text: str, raw: bool = False) -> str:
        prompt = text if raw else format_prompt(text, state["mode"])
        t0 = time.time()
        out = generate(
            model, tok, prompt, max_new_tokens=state["max_new_tokens"],
            temperature=state["temperature"], top_p=state["top_p"], seed=state["seed"],
            allowed_mask=allowed_mask, device=device,
            bos_id=cfg.bos_token_id, eos_id=cfg.eos_token_id,
        )
        dt = time.time() - t0
        return out, dt

    # ---- 非対話 1 回 ----
    if args.prompt is not None:
        out, dt = ask(args.prompt, raw=args.no_format)
        print(out["generated_text"])
        print(f"\n[{out['generated_token_count']} tokens, stop={out['stop_reason']}, {dt:.1f}s]", file=sys.stderr)
        return

    # ---- 標準入力がパイプ/リダイレクトなら行ごとに答える ----
    if not sys.stdin.isatty():
        for line in sys.stdin:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            if line.strip() in ("/quit", "/exit"):
                break
            out, dt = ask(line)
            print(out["generated_text"].strip(), flush=True)
        return

    # ---- 対話ループ ----
    print(f"モード={state['mode']}  temp={state['temperature']}  top_p={state['top_p']}  "
          f"max_new={state['max_new_tokens']}  (/help でコマンド一覧, /quit で終了)", flush=True)
    while True:
        try:
            line = input("\nあなた> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n終了します。")
            break
        if not line:
            continue
        if line.startswith("/"):
            cmd, _, rest = line.partition(" ")
            cmd = cmd.lower()
            rest = rest.strip()
            if cmd in ("/quit", "/exit"):
                print("終了します。")
                break
            if cmd == "/help":
                print(HELP_TEXT)
            elif cmd == "/mode":
                if rest in ("qa_ja", "qa_en", "qa_code", "raw"):
                    state["mode"] = rest
                    print(f"mode = {rest}")
                else:
                    print("mode は qa_ja | qa_en | qa_code | raw")
            elif cmd in ("/temp", "/temperature"):
                state["temperature"] = float(rest)
                print(f"temperature = {state['temperature']}")
            elif cmd == "/top_p":
                state["top_p"] = float(rest)
                print(f"top_p = {state['top_p']}")
            elif cmd == "/max":
                state["max_new_tokens"] = int(rest)
                print(f"max_new_tokens = {state['max_new_tokens']}")
            elif cmd == "/seed":
                state["seed"] = None if rest.lower() in ("none", "") else int(rest)
                print(f"seed = {state['seed']}")
            elif cmd == "/raw":
                out, dt = ask(rest, raw=True)
                print(f"\n孤雲LLM> {out['generated_text']}\n[{out['generated_token_count']} tokens, "
                      f"stop={out['stop_reason']}, {dt:.1f}s]", flush=True)
            else:
                print("不明なコマンドです。/help を確認してください。")
            continue
        if state["mode"] != "raw":
            print(f"[生成中 ({state['mode']}, max {state['max_new_tokens']} tokens) ...]", flush=True)
        out, dt = ask(line)
        print(f"\n孤雲LLM> {out['generated_text']}\n[{out['generated_token_count']} tokens, "
              f"stop={out['stop_reason']}, {dt:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
