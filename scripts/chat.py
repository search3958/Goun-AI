#!/usr/bin/env python3
"""孤雲LLM ターミナル対話 CLI。

例:
  # 対話モード（入力を打つと答えてくれる）
  python scripts/chat.py --bundle outputs/kouun-0.05b

  # 1 回だけ聞く（非対話。既定 --mode auto: 日本語なら qa_ja、英語なら qa_en）
  python scripts/chat.py --bundle outputs/kouun-0.1b --prompt "日本の首都はどこですか？"

  # 英語 / コードのプロンプト形式
  python scripts/chat.py --bundle outputs/kouun-0.05b --mode qa_en --prompt "What is Python?"

  # 生プロンプトの続きを生成
  python scripts/chat.py --bundle outputs/kouun-0.05b --mode raw --prompt "孤雲LLMは"

デバイスは Mac なら MPS (無ければ CPU)、GPU があれば CUDA を自動選択。
対話中コマンド: /mode qa_ja|qa_en|raw, /temp 0.6, /top_p 0.9, /top_k 40, /rep 1.15, /max 128, /seed 1234, /help, /quit

生成の既定値: temperature=0.6, top_p=0.9, top_k=40, repetition_penalty=1.15。
qa_ja / qa_en / qa_code では「\\n## 指示」「\\n## Instruction」「\\n## 回答」「\\n## Response」を
停止文字列として自動適用し（--no-stop で無効化）、出力が別の質問形式に混線するのを防ぎます。

v6.1: KV/Mamba キャッシュは既定で OFF (--cache を明示指定したときだけ有効。
--no-cache も互換のため受け付けます)。対話モードはトークン生成ごとに逐次表示します。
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

from kouun.generate import (  # noqa: E402
    ChatSession,
    build_allowed_mask,
    format_prompt,
    generate,
    generate_cached,
    generate_speculative,
    load_tokenizer,
)
from kouun.io_utils import detect_device, dtype_from_str, enable_cuda_fast_paths, load_bundle, prepare_for_inference  # noqa: E402
from kouun.model import supports_cached_decode  # noqa: E402
from kouun.vocab import check_tokenizer_vocab  # noqa: E402

# qa_ja / qa_en / qa_code で生成が別の質問・回答ヘッダに混線したらそこで止める停止文字列
STOP_STRINGS = ["\n## 指示", "\n## Instruction", "\n## 回答", "\n## Response"]

HELP_TEXT = """コマンド:
  /mode qa_ja|qa_en|raw   プロンプト形式を切替（qa_ja=「## 指示 … ## 回答」, qa_en=「## Instruction … ## Response」, raw=そのまま）
                          (auto: 日本語を含む入力なら qa_ja、含まなければ qa_en を自動選択)
  /temp <値>              temperature (0 で greedy, 既定 0.6)
  /top_p <値>             top_p (既定 0.9)
  /topk <値>              top_k (0 で無効, 既定 40)
  /rep <値>               repetition_penalty (1.0 で無効, 既定 1.15)
  /max <値>               最大生成トークン数
  /seed <値>              乱数シード (none で無効)
  /raw <テキスト>         mode に関係なく raw プロンプトで生成
  /stop on|off            停止文字列（## 指示 等での自動停止）の ON/OFF
  /reset                  多ターン会話キャッシュ（履歴）をリセット
  /help                   このヘルプ
  /quit, /exit            終了"""


def _has_cjk(text: str) -> bool:
    for ch in text:
        o = ord(ch)
        if 0x3040 <= o <= 0x30FF or 0x4E00 <= o <= 0x9FFF or 0xAC00 <= o <= 0xD7AF:
            return True
    return False


def resolve_mode(mode: str, text: str) -> str:
    """--mode auto: 入力に日本語 (かな/漢字)・韓国語が含まれれば "qa_ja"、それ以外は "qa_en"。"""
    if mode == "auto":
        return "qa_ja" if _has_cjk(text) else "qa_en"
    return mode


def main(argv=None):
    p = argparse.ArgumentParser(description="孤雲LLM 対話 CLI")
    p.add_argument("--bundle", type=str, default=os.path.join("outputs", "kouun-0.05b"),
                   help="モデルの保存フォルダ (config.json / 重み / tokenizer.json がある場所)")
    p.add_argument("--tokenizer", type=str, default=None, help="tokenizer.json を別の場所から読む場合")
    p.add_argument("--mode", default="auto", choices=["qa_ja", "qa_en", "qa_code", "raw", "auto"],
                   help="プロンプト形式 (v5 既定 auto: 日本語・韓国語入力なら qa_ja / 英語入力なら qa_en。"
                        "qa_ja / qa_en / qa_code / raw も指定可)")
    p.add_argument("--temperature", type=float, default=0.6, help="0 で greedy (既定 0.6)")
    p.add_argument("--top-p", type=float, default=0.9, help="top_p (既定 0.9)")
    p.add_argument("--top-k", type=int, default=40, help="上位 k トークンだけからサンプル (0 で無効, 既定 40)")
    p.add_argument("--repetition-penalty", type=float, default=1.15,
                   help="繰り返しペナルティ (1.0 で無効, 既定 1.15)")
    p.add_argument("--no-stop", action="store_true",
                   help="qa_ja/qa_en/qa_code の自動停止文字列（## 指示 等）を使わない")
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--device", default="auto", help="auto | cpu | mps | cuda | cuda:N")
    p.add_argument("--dtype", default="auto", choices=["auto", "float32", "bfloat16", "float16"],
                   help="推論 dtype。auto は Mac MPS / CUDA → float16 (帯域半減)、CPU → float32。"
                        "問題があれば --dtype float32 でフォールバック")
    p.add_argument("--cache", action="store_true",
                   help="v6.1: KV+Mamba 状態キャッシュ (ChatSession の prefix cache 含む) を有効にする。"
                        "既定はキャッシュ OFF (毎トークン全系列 forward)")
    p.add_argument("--no-cache", action="store_true",
                   help="キャッシュを使わない (既定と同じ。互換のため残している)")
    p.add_argument("--speculative", action="store_true",
                   help="MTP ヘッドによる自己投機デコード（greedy で 1 forward 2 トークン）を使う")
    p.add_argument("--prompt", type=str, default=None,
                   help="これを指定すると 1 回だけ生成して終了 (非対話。--mode の形式でラップされる)")
    p.add_argument("--no-format", action="store_true", help="--prompt を mode でラップせずそのまま渡す")
    p.add_argument("--tools", action="store_true",
                   help="v10: 推論時ツール (純粋な四則演算は安全な計算器で回答 / 反復・HTML タグ反復をカット) を有効にする")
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
    if device.type == "cuda":
        enable_cuda_fast_paths(device)
    if args.dtype == "auto":
        # MPS / CUDA は既定で float16（推論メモリ帯域を半減）。CPU は float32。
        dtype = torch.float16 if device.type in ("mps", "cuda") else torch.float32
    else:
        dtype = dtype_from_str(args.dtype)
    tok = load_tokenizer(tok_path)
    model, cfg, info = load_bundle(args.bundle, device="cpu")
    check_tokenizer_vocab(tok, cfg.vocab_size, where=tok_path)
    try:
        model = prepare_for_inference(model, device, dtype)
        if dtype != torch.float32:
            # 実デバイスで 1 forward 走らせて dtype が使えるか確認（だめなら float32 へ）
            with torch.no_grad():
                _ = model(torch.tensor([[cfg.bos_token_id]], device=device), logits_to_keep=1)
    except Exception as e:  # noqa: BLE001
        print(f"[warn] dtype={dtype} での推論に失敗したため float32 にフォールバックします: {e}",
              file=sys.stderr, flush=True)
        dtype = torch.float32
        model, cfg, info = load_bundle(args.bundle, device="cpu")
        model = prepare_for_inference(model, device, torch.float32)
    vocab_actual = len(tok.get_vocab())
    allowed_mask = build_allowed_mask(tok, cfg.vocab_size, device,
                                      bos_id=cfg.bos_token_id, eos_id=cfg.eos_token_id,
                                      pad_id=cfg.pad_token_id)
    cache_supported = supports_cached_decode(model)
    # v6.1: キャッシュは既定 OFF。--cache を明示したときだけ有効 (--no-cache は明示 OFF)
    use_cache = cache_supported and args.cache and not args.no_cache
    use_spec = args.speculative and use_cache and getattr(model, "mtp", None) is not None
    if use_cache:
        cache_label = "on (KV+Mamba state)"
    elif args.no_cache:
        cache_label = "off (--no-cache)"
    elif cache_supported:
        cache_label = "off (default; --cache で有効)"
    else:
        cache_label = "off (unsupported)"
    if use_spec:
        cache_label += " + speculative(MTP)"
    print(f"孤雲LLM 読込完了: bundle={args.bundle} config={cfg.name} weights={info['format']} "
          f"device={device} dtype={next(model.parameters()).dtype} vocab={vocab_actual:,}/{cfg.vocab_size:,} "
          f"max_seq_len={cfg.max_seq_len} cache={cache_label}", flush=True)
    print(f"生成設定: temp={args.temperature}  top_p={args.top_p}  top_k={args.top_k}  "
          f"rep={args.repetition_penalty}  max_new={args.max_new_tokens}  "
          f"stop={'off' if args.no_stop else 'on'}", flush=True)

    state = {
        "mode": args.mode, "temperature": args.temperature, "top_p": args.top_p,
        "top_k": args.top_k, "repetition_penalty": args.repetition_penalty,
        "use_stop": not args.no_stop,
        "max_new_tokens": args.max_new_tokens, "seed": args.seed,
    }
    # v6: キャッシュ + 非投機の会話では、ターンをまたいで KV/SSM 状態を再利用する
    session = None
    if use_cache and not use_spec:
        session = ChatSession(model, tok, device=device, allowed_mask=allowed_mask,
                              bos_id=cfg.bos_token_id, eos_id=cfg.eos_token_id)

    def ask(text: str, raw: bool = False, on_text=None):
        mode = "raw" if raw else resolve_mode(state["mode"], text)
        prompt = text if raw else format_prompt(text, mode)
        stops = STOP_STRINGS if (state["use_stop"] and mode in ("qa_ja", "qa_en", "qa_code")) else None
        kwargs = dict(
            max_new_tokens=state["max_new_tokens"],
            temperature=state["temperature"], top_p=state["top_p"],
            top_k=state["top_k"], repetition_penalty=state["repetition_penalty"],
            stop_strings=stops, seed=state["seed"],
            allowed_mask=allowed_mask, device=device,
            bos_id=cfg.bos_token_id, eos_id=cfg.eos_token_id,
        )
        t0 = time.time()
        if use_spec and on_text is None:
            try:
                out = generate_speculative(model, tok, prompt, **kwargs)
            except Exception as e:  # noqa: BLE001
                print(f"[warn] 投機生成に失敗したためキャッシュ生成へフォールバックします: {e}",
                      file=sys.stderr, flush=True)
                out = generate_cached(model, tok, prompt, on_text=on_text, **kwargs)
        elif use_cache:
            try:
                out = generate_cached(model, tok, prompt, on_text=on_text, **kwargs)
            except Exception as e:  # noqa: BLE001
                print(f"[warn] キャッシュ生成に失敗したため通常生成へフォールバックします: {e}",
                      file=sys.stderr, flush=True)
                out = generate(model, tok, prompt, on_text=on_text, **kwargs)
        else:
            out = generate(model, tok, prompt, on_text=on_text, **kwargs)
        dt = time.time() - t0
        if args.tools and on_text is None:
            # v10: 推論時ツール (計算器 + 反復/HTML タグ反復カット)
            from kouun.runtime_tools import apply_runtime_tools
            tr = apply_runtime_tools(text, out.get("generated_text", ""),
                                     lang=("ja" if _has_cjk(text) else "en"))
            out = dict(out)
            out["generated_text"] = tr["text"]
        return out, dt

    # ---- 非対話 1 回 ----
    if args.prompt is not None:
        out, dt = ask(args.prompt, raw=args.no_format)
        print(out["generated_text"])
        extra = ""
        if "spec_accepted" in out:
            extra = (f", spec_ok={out.get('spec_accepted', 0)}/{out.get('spec_accepted', 0) + out.get('spec_rejected', 0)}")
        print(f"\n[{out['generated_token_count']} tokens, stop={out['stop_reason']}, {dt:.1f}s{extra}]", file=sys.stderr)
        return

    def ask_session(text: str, on_text=None):
        """v6: ChatSession で 1 ターン生成 (履歴 + キャッシュ再利用)。raw や失敗時は従来経路。"""
        mode = resolve_mode(state["mode"], text)
        stops = STOP_STRINGS if (state["use_stop"] and mode in ("qa_ja", "qa_en", "qa_code")) else None
        if session is None or mode == "raw":
            return ask(text, raw=(mode == "raw"), on_text=on_text)
        turn_text = format_prompt(text, mode)
        t0 = time.time()
        try:
            out = session.generate_turn(
                turn_text, max_new_tokens=state["max_new_tokens"],
                temperature=state["temperature"], top_p=state["top_p"],
                top_k=state["top_k"], repetition_penalty=state["repetition_penalty"],
                stop_strings=stops, seed=state["seed"], on_text=on_text)
        except Exception as e:  # noqa: BLE001
            print(f"[warn] 会話キャッシュ生成に失敗したため通常経路へフォールバックします: {e}",
                  file=sys.stderr, flush=True)
            session.reset()
            return ask(text, on_text=on_text)
        return out, time.time() - t0

    # ---- 標準入力がパイプ/リダイレクトなら行ごとに答える ----
    if not sys.stdin.isatty():
        for line in sys.stdin:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            if line.strip() in ("/quit", "/exit"):
                break
            if line.strip() == "/reset":
                if session is not None:
                    session.reset()
                continue
            out, dt = ask_session(line)
            print(out["generated_text"].strip(), flush=True)
        return

    # ---- 対話ループ ----
    def config_line() -> str:
        return (f"モード={state['mode']}  temp={state['temperature']}  top_p={state['top_p']}  "
                f"top_k={state['top_k']}  rep={state['repetition_penalty']}  "
                f"max_new={state['max_new_tokens']}  stop={'on' if state['use_stop'] else 'off'}")

    def stream_answer(ask_fn):
        """v6.1: 「孤雲LLM> 」に続けてトークン生成ごとに逐次表示し、最後に計測行を出す。"""
        printed = {"text": ""}

        def on_text(delta: str):
            if not delta:
                return
            sys.stdout.write(delta)
            sys.stdout.flush()
            printed["text"] += delta

        sys.stdout.write("\n孤雲LLM> ")
        sys.stdout.flush()
        out, dt = ask_fn(on_text)
        final_text = out.get("generated_text", "")
        if len(printed["text"]) < len(final_text) and final_text.startswith(printed["text"]):
            rest = final_text[len(printed["text"]):]
            sys.stdout.write(rest)
            sys.stdout.flush()
            printed["text"] += rest
        reuse = out.get("cache_reused_tokens")
        tag = f", reuse={reuse}tok" if reuse else ""
        print(f"\n[{out['generated_token_count']} tokens, stop={out['stop_reason']}, {dt:.1f}s{tag}]", flush=True)

    print(f"{config_line()}  (/help でコマンド一覧, /quit で終了)", flush=True)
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
                if rest in ("qa_ja", "qa_en", "qa_code", "raw", "auto"):
                    state["mode"] = rest
                    print(f"mode = {rest}")
                else:
                    print("mode は qa_ja | qa_en | qa_code | raw | auto")
            elif cmd in ("/temp", "/temperature"):
                state["temperature"] = float(rest)
                print(f"temperature = {state['temperature']}")
            elif cmd == "/top_p":
                state["top_p"] = float(rest)
                print(f"top_p = {state['top_p']}")
            elif cmd in ("/topk", "/top_k"):
                state["top_k"] = int(rest)
                print(f"top_k = {state['top_k']}")
            elif cmd in ("/rep", "/repetition_penalty", "/repetition-penalty"):
                state["repetition_penalty"] = float(rest)
                print(f"repetition_penalty = {state['repetition_penalty']}")
            elif cmd == "/stop":
                if rest.lower() in ("on", "true", "1", ""):
                    state["use_stop"] = True
                elif rest.lower() in ("off", "false", "0"):
                    state["use_stop"] = False
                else:
                    print("使い方: /stop on | /stop off")
                    continue
                print(f"stop = {'on' if state['use_stop'] else 'off'}")
            elif cmd in ("/reset", "/clear"):
                if session is not None:
                    session.reset()
                print("会話履歴とキャッシュをリセットしました。")
            elif cmd == "/max":
                state["max_new_tokens"] = int(rest)
                print(f"max_new_tokens = {state['max_new_tokens']}")
            elif cmd == "/seed":
                state["seed"] = None if rest.lower() in ("none", "") else int(rest)
                print(f"seed = {state['seed']}")
            elif cmd == "/raw":
                stream_answer(lambda cb: ask(rest, raw=True, on_text=cb))
            else:
                print("不明なコマンドです。/help を確認してください。")
            continue
        if state["mode"] != "raw":
            print(f"[生成中 ({state['mode']}, max {state['max_new_tokens']} tokens) ...]", flush=True)
        stream_answer(lambda cb: ask_session(line, on_text=cb))


if __name__ == "__main__":
    main()
