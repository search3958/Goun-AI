#!/usr/bin/env python3
"""テスト・ベンチ用の合成孤雲LLMバンドルを生成する。

Goun-AI リポジトリ (read-only) の ``kouun`` パッケージを import して
``model.safetensors`` + ``config.json`` + ``tokenizer.json`` を作る。
重みは固定 seed のランダム初期化 (または --from-bundle で実モデルの重みを使用)。

使い方:
  python3 tools/make_synth_model.py --size tiny --out /path/tiny_bundle
  python3 tools/make_synth_model.py --size small --out /path/small_bundle
  python3 tools/make_synth_model.py --size 05b   --out /path/mid_bundle
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from typing import Optional

def _default_repo() -> str:
    """Goun-AI リポジトリ位置。GOUN_AI_REPO → kouun-rs/ の親 (統合配置) → 旧サンドボックス既定の順。"""
    here = os.path.dirname(os.path.abspath(__file__))
    parent = os.path.dirname(os.path.dirname(here))  # kouun-rs/tools -> Goun-AI
    env = os.environ.get("GOUN_AI_REPO")
    for cand in (env, parent, "/workspace/repos/Goun-AI"):
        if cand and os.path.exists(os.path.join(cand, "kouun", "model.py")):
            return cand
    return env or parent


REPO_DEFAULT = _default_repo()


def _import_goun(repo: str):
    if repo not in sys.path:
        sys.path.insert(0, repo)
    import torch  # noqa: F401
    from kouun.config import KouunConfig  # type: ignore
    from kouun.model import KouunLLM  # type: ignore
    return KouunConfig, KouunLLM


def build_cfg(size: str):
    KouunConfig, _ = _import_goun(REPO_DEFAULT)
    base = KouunConfig.from_preset("0.05b")
    if size == "tiny":
        return base.with_overrides(
            n_layers=4, d_model=64, n_q_heads=1, n_kv_heads=1, head_dim=64,
            expert_ff=16, vocab_size=600, max_seq_len=256,
            attn_impl="sdpa", ssm_impl="torch",
        )
    if size == "small":
        return base.with_overrides(
            n_layers=4, d_model=128, n_q_heads=2, n_kv_heads=1, head_dim=64,
            expert_ff=64, vocab_size=600, max_seq_len=512,
            attn_impl="sdpa", ssm_impl="torch",
        )
    if size == "05b":
        # 0.05b プリセットの層数・幅のまま語彙を 4096 に縮めたベンチ用 (約 16M params)
        return base.with_overrides(
            vocab_size=4096, max_seq_len=1024, attn_impl="sdpa", ssm_impl="torch",
        )
    raise ValueError(f"unknown size: {size}")


def train_tokenizer(path: str, vocab_size: int) -> None:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    text = (
        "孤雲LLMは日本語と英語とコードを学びます。こんにちは。日本の首都は東京です。"
        "京都の四季は美しいです。質問に答えるための小さな言語モデルです。"
        "What is Python? Python is a programming language. The capital of Japan is Tokyo. "
        "Hello! How can I help you today? Thank you. You are welcome. "
        "def add(a, b):\n    return a + b\n# comment\nprint('hello world')\n"
        "今日は良い天気ですね。明日の予定を教えてください。ありがとうございます。"
        "りんご、みかん、ぶどう。春は桜、夏は花火、秋は紅葉、冬は雪。"
    ) * 16
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["<|bos|>", "<|eos|>", "<|pad|>", "<|unk|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        min_frequency=1,
        show_progress=False,
    )
    tok.train_from_iterator([text], trainer=trainer)
    tok.save(path)


def create_bundle(
    out_dir: str,
    size: str = "tiny",
    seed: int = 1234,
    from_bundle: Optional[str] = None,
    repo: str = REPO_DEFAULT,
    verbose: bool = True,
) -> str:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if repo not in sys.path:
        sys.path.insert(0, repo)
    import torch
    from safetensors.torch import save_file

    KouunConfig, KouunLLM = _import_goun(repo)
    os.makedirs(out_dir, exist_ok=True)
    tok_path = os.path.join(out_dir, "tokenizer.json")
    if from_bundle:
        src_tok = os.path.join(from_bundle, "tokenizer.json")
        with open(os.path.join(from_bundle, "config.json"), "r", encoding="utf-8") as f:
            cfg = KouunConfig.from_dict(json.load(f))
        shutil.copyfile(src_tok, tok_path)
        torch.manual_seed(seed)
        model = KouunLLM(cfg)
        from safetensors.torch import load_file
        sd = load_file(os.path.join(from_bundle, "model.safetensors"))
        model.load_state_dict(sd, strict=False)
    else:
        cfg = build_cfg(size)
        vocab = int(cfg.vocab_size)
        if vocab == 600:
            # demo の tokenizer (語彙 600) を流用
            shutil.copyfile(os.path.join(repo, "outputs", "demo", "tokenizer.json"), tok_path)
        else:
            train_tokenizer(tok_path, vocab)
        torch.manual_seed(seed)
        model = KouunLLM(cfg)
    model.eval()
    cfg.to_json(os.path.join(out_dir, "config.json"))
    # state_dict を保存 (tied 重み lm_head.weight は embed_tokens と同一 storage なので 1 回だけ保存)
    sd = model.state_dict()
    sd_out = {}
    seen_ptrs = set()
    for k, v in sd.items():
        ptr = v.data_ptr()
        if ptr in seen_ptrs:
            continue
        seen_ptrs.add(ptr)
        sd_out[k] = v.detach().to(torch.float32).contiguous().clone()
    save_file(sd_out, os.path.join(out_dir, "model.safetensors"))
    n_params = sum(p.numel() for p in model.parameters())
    if verbose:
        print(f"[make_synth_model] {out_dir}: size={size} params={n_params:,} "
              f"config={cfg.name} layers={cfg.n_layers} d_model={cfg.d_model} vocab={cfg.vocab_size}")
    return out_dir


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="合成孤雲LLMバンドル生成")
    p.add_argument("--size", default="tiny", choices=["tiny", "small", "05b"])
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--from-bundle", default=None, help="この実モデルの config/重み/tokenizer を使う")
    p.add_argument("--repo", default=REPO_DEFAULT)
    args = p.parse_args(argv)
    create_bundle(args.out, args.size, args.seed, args.from_bundle, args.repo)
    return 0


if __name__ == "__main__":
    sys.exit(main())
