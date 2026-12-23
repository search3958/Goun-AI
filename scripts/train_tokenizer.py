#!/usr/bin/env python3
"""Byte-level BPE トークナイザを学習して保存する。

例:
  # ローカルのテキスト/フォルダから（vocab 上限 65536）
  python scripts/train_tokenizer.py --data data/ --out outputs/kouun-0.05b/tokenizer.json

  # Kaggle のデータセットから
  python scripts/train_tokenizer.py --data /kaggle/input/xuexi-data-1 --out outputs/kouun-0.05b/tokenizer.json

  # Hugging Face datasets から（datasets が必要）
  python scripts/train_tokenizer.py --hf-dataset wikitext --hf-config wikitext-2-raw-v1 --out outputs/kouun-0.05b/tokenizer.json

特殊トークン: <|bos|>=0, <|eos|>=1, <|pad|>=2, <|unk|>=3（モデルの config と一致）。
埋め込みテーブルはcfg.vocab_size（既定 65536）固定で、トークナイザ語彙はその上限以下。
"""
from __future__ import annotations

import argparse
import os
import sys
import time

# リポジトリルートを sys.path に追加（どのディレクトリから実行しても kouun を import できるように）
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers  # noqa: E402

from kouun.data import add_data_args, documents_from_args  # noqa: E402

SPECIAL_TOKENS = ["<|bos|>", "<|eos|>", "<|pad|>", "<|unk|>"]
BOS_ID, EOS_ID, PAD_ID, UNK_ID = 0, 1, 2, 3


def train_tokenizer(docs_iter, vocab_size: int = 65536, min_frequency: int = 2):
    """docs_iter: テキストのイテレーター。学習済み Tokenizer と統計 dict を返す。"""
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=int(vocab_size),
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        min_frequency=int(min_frequency),
        show_progress=False,
    )

    stats = {"documents": 0, "chars": 0, "bytes": 0}

    def counted():
        for d in docs_iter:
            stats["documents"] += 1
            stats["chars"] += len(d)
            stats["bytes"] += len(d.encode("utf-8"))
            yield d

    tok.train_from_iterator(counted(), trainer=trainer)
    return tok, stats


def main(argv=None):
    p = argparse.ArgumentParser(description="孤雲LLM 用 Byte-level BPE トークナイザ学習")
    add_data_args(p)
    p.add_argument("--out", type=str, default=None,
                   help="保存先 tokenizer.json（既定: outputs/kouun-0.05b/tokenizer.json）")
    p.add_argument("--vocab-size", type=int, default=65536,
                   help="語彙サイズの上限（既定 65536。データが小さければ実際の語彙はもっと小さくなる）")
    p.add_argument("--min-frequency", type=int, default=2, help="マージの最低出現回数（既定 2）")
    p.add_argument("--out-dir", type=str, default=None, help="(互換用) 保存先ディレクトリ。tokenizer.json を置く")
    args = p.parse_args(argv)

    if args.out is None:
        if args.out_dir:
            args.out = os.path.join(args.out_dir, "tokenizer.json")
        else:
            args.out = os.path.join("outputs", "kouun-0.05b", "tokenizer.json")

    if not args.data and not args.hf_dataset:
        p.error("--data か --hf-dataset のどちらかを指定してください")

    t0 = time.time()
    print("=== トークナイザ学習 (Byte-level BPE) ===")
    docs = documents_from_args(args, verbose=True)
    tok, stats = train_tokenizer(docs, vocab_size=args.vocab_size, min_frequency=args.min_frequency)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tok.save(args.out)

    vocab = tok.get_vocab()
    print(f"  文書数            : {stats['documents']:,}")
    print(f"  文字数 / バイト数 : {stats['chars']:,} chars / {stats['bytes']:,} bytes")
    print(f"  語彙サイズ (実測) : {len(vocab):,} (上限 {args.vocab_size:,})")
    print(f"  特殊トークン ID   : bos={vocab.get('<|bos|>')} eos={vocab.get('<|eos|>')} "
          f"pad={vocab.get('<|pad|>')} unk={vocab.get('<|unk|>')}")
    print(f"  保存先            : {args.out} ({os.path.getsize(args.out):,} bytes)")
    print(f"  経過 {time.time() - t0:.1f}s")
    print("\n次のステップ: python scripts/train.py --data <同じデータ> --tokenizer " + args.out + " --out outputs/kouun-0.05b")


if __name__ == "__main__":
    main()
