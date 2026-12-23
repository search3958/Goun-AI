"""テスト共通ヘルパー (テスト専用の極小モデル・トークナイザ。外部データ・重みに依存しない)。"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers  # noqa: E402

from kouun.config import KouunConfig  # noqa: E402
from kouun.model import KouunLLM  # noqa: E402

SPECIAL_TOKENS = ["<|bos|>", "<|eos|>", "<|pad|>", "<|unk|>"]

TINY_TEXT = (
    "こんにちは。日本の首都は東京です。京都の四季は美しいです。孤雲LLMは日本語と英語とコードを学びます。"
    "今日はいい天気ですね。ありがとうございます。おはようございます。おやすみなさい。"
    "What is Python? Python is a programming language. The capital of Japan is Tokyo. "
    "Hello! How can I help you today? Thank you. You are welcome. "
    "## 指示 こんにちは。 ## 回答 こんにちは！今日はいい天気ですね。 "
) * 6


def build_tiny_tokenizer(vocab_size: int = 160, save_path=None) -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=int(vocab_size), special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        min_frequency=1, show_progress=False,
    )
    tok.train_from_iterator([TINY_TEXT], trainer=trainer)
    if save_path is not None:
        tok.save(str(save_path))
    return tok


def make_tiny_config(vocab_size: int = 256, **overrides) -> KouunConfig:
    cfg = KouunConfig.from_preset("0.05b").with_overrides(
        d_model=64, n_q_heads=1, n_kv_heads=1, head_dim=64, expert_ff=16,
        attn_impl="sdpa", ssm_impl="torch", vocab_size=int(vocab_size),
        max_seq_len=128,
    )
    if overrides:
        cfg = cfg.with_overrides(**overrides)
    return cfg


def make_tiny_model(seed: int = 0, vocab_size: int = 256, **overrides):
    torch.manual_seed(int(seed))
    cfg = make_tiny_config(vocab_size=vocab_size, **overrides)
    model = KouunLLM(cfg)
    model.eval()
    return model, cfg
