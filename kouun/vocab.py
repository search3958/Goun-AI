"""語彙サイズの一元管理・不整合ガード。

tokenizer.json の語彙数 / max token id、config.vocab_size（Embedding と LM head の行数）、
Checkpoint の embed_tokens 形状の 3 者が食い違ったときに、黙って壊れるのではなく
明確なメッセージで止めるための共通チェック。
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import torch


def tokenizer_vocab_info(tokenizer: Any) -> Dict[str, int]:
    """tokenizers.Tokenizer (またはパス) から {vocab_size, max_id} を返す。"""
    if isinstance(tokenizer, str):
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(tokenizer)
    vocab = tokenizer.get_vocab()
    max_id = max(vocab.values()) if vocab else -1
    return {"vocab_size": len(vocab), "max_id": int(max_id)}


def check_tokenizer_vocab(tokenizer: Any, cfg_vocab: int, where: str = "tokenizer") -> Dict[str, int]:
    """tokenizer のトークン ID が config.vocab_size に収まっているか検証する。"""
    info = tokenizer_vocab_info(tokenizer)
    if info["max_id"] >= int(cfg_vocab):
        raise ValueError(
            f"[語彙不一致] {where}: tokenizer の最大 token id = {info['max_id']} が "
            f"config.vocab_size = {cfg_vocab} 以上です。\n"
            f"  対処: トークナイザを語彙 {cfg_vocab} 以下で学習し直す (train_tokenizer.py --vocab-size {cfg_vocab}) か、"
            f"config.vocab_size を {info['max_id'] + 1} 以上に合わせてください。"
        )
    return info


def check_state_dict_vocab(state_dict: Dict[str, torch.Tensor], cfg_vocab: int,
                           where: str = "checkpoint") -> int:
    """Checkpoint の embedding / lm_head 行数が config.vocab_size と一致するか検証する。"""
    found = None
    for key in ("embed_tokens.weight",):
        t = state_dict.get(key)
        if t is not None and t.ndim == 2:
            found = int(t.shape[0])
            break
    if found is None:
        t = state_dict.get("lm_head.weight")
        if t is not None and t.ndim == 2:
            found = int(t.shape[0])
    if found is not None and found != int(cfg_vocab):
        raise ValueError(
            f"[語彙不一致] {where}: checkpoint の埋め込み行数 = {found} ですが "
            f"config.vocab_size = {cfg_vocab} です。\n"
            f"  対処: 学習時と同じ vocab_size の設定・トークナイザを揃えてください。"
        )
    return found if found is not None else -1


def resolve_vocab_size(tokenizer: Any, requested: Optional[str] = None) -> int:
    """train.py 用: --vocab-size (数値 / auto) と tokenizer から単一の vocab_size を決める。"""
    info = tokenizer_vocab_info(tokenizer)
    vs = "auto" if requested is None else str(requested).strip().lower()
    if vs == "auto":
        return info["max_id"] + 1
    n = int(vs)
    if n < info["max_id"] + 1:
        raise ValueError(
            f"[語彙不一致] --vocab-size {n} が tokenizer の最大 token id + 1 = {info['max_id'] + 1} "
            f"より小さいです（語彙数 {info['vocab_size']}）。"
        )
    return n
