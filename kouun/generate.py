"""自己回帰生成ユーティリティ。

- 語彙外 ID と特殊トークン (bos/pad/unk) は生成時に -inf マスク（eos は終了条件）
- greedy (temperature=0) / temperature + top_p サンプリング
"""
from __future__ import annotations

from typing import List, Optional

import torch
from tokenizers import Tokenizer

BOS_ID, EOS_ID, PAD_ID, UNK_ID = 0, 1, 2, 3


def load_tokenizer(path: str) -> Tokenizer:
    return Tokenizer.from_file(path)


def build_allowed_mask(tokenizer: Tokenizer, vocab_size: int, device: torch.device,
                       bos_id: int = BOS_ID, eos_id: int = EOS_ID,
                       pad_id: int = PAD_ID, unk_id: int = UNK_ID) -> torch.Tensor:
    """生成してよいトークン ID の bool マスク [vocab_size]。

    トークナイザ語彙内の ID のうち bos / pad / unk を除く（eos は生成して終了に使うので許可）。
    """
    mask = torch.zeros(vocab_size, dtype=torch.bool)
    for _tok, tid in tokenizer.get_vocab().items():
        if tid in (bos_id, pad_id, unk_id):
            continue
        if 0 <= tid < vocab_size:
            mask[tid] = True
    return mask.to(device)


def format_prompt(text: str, mode: str = "qa_ja") -> str:
    """対話の入力文を学習時と同じフォーマットに整える。

    - qa_ja : 「## 指示 ... ## 回答」形式
    - qa_en / qa_code : 「## Instruction ... ## Response」形式
    - raw   : そのまま（続きを生成）
    """
    if mode in ("raw", "none", ""):
        return text
    if mode == "qa_ja":
        return f"## 指示\n{text}\n## 回答\n"
    if mode in ("qa_en", "qa_code", "qa"):
        return f"## Instruction\n{text}\n## Response\n"
    raise ValueError(f"unknown mode: {mode!r} (qa_ja | qa_en | raw)")


@torch.no_grad()
def generate(model, tok: Tokenizer, prompt: str, *, max_new_tokens: int = 64,
             temperature: float = 0.0, top_p: float = 0.9, seed: Optional[int] = None,
             allowed_mask: Optional[torch.Tensor] = None, device: Optional[torch.device] = None,
             bos_id: int = BOS_ID, eos_id: int = EOS_ID) -> dict:
    """自己回帰生成。戻り値: generated_ids / generated_text / stop_reason などの dict。"""
    device = device or next(model.parameters()).device
    prompt_ids: List[int] = tok.encode(prompt, add_special_tokens=False).ids
    ids = [bos_id] + prompt_ids
    x = torch.tensor([ids], dtype=torch.long, device=device)
    gen = torch.Generator(device="cpu").manual_seed(int(seed)) if seed is not None else None
    out_ids: List[int] = []
    stop_reason = "max_new_tokens"
    max_len = getattr(getattr(model, "cfg", None), "max_seq_len", None)
    was_training = model.training
    model.eval()
    for _ in range(max_new_tokens):
        if max_len is not None and x.shape[1] >= max_len:
            stop_reason = "max_seq_len"
            break
        logits, _mtp = model(x)
        step_logits = logits[0, -1].float()
        if allowed_mask is not None:
            step_logits = step_logits.masked_fill(~allowed_mask, float("-inf"))
        if temperature is None or temperature <= 0:
            next_id = int(torch.argmax(step_logits).item())
        else:
            probs = torch.softmax(step_logits / float(temperature), dim=-1)
            if top_p is not None and 0.0 < top_p < 1.0:
                sorted_probs, sorted_idx = torch.sort(probs, descending=True)
                cum = torch.cumsum(sorted_probs, dim=-1)
                keep = (cum - sorted_probs) < float(top_p)
                keep[0] = True
                sorted_probs = torch.where(keep, sorted_probs, torch.zeros_like(sorted_probs))
                sorted_probs = sorted_probs / sorted_probs.sum()
                choice = torch.multinomial(sorted_probs.cpu(), num_samples=1, generator=gen).item()
                next_id = int(sorted_idx.cpu()[choice].item())
            else:
                next_id = int(torch.multinomial(probs.cpu(), num_samples=1, generator=gen).item())
        if next_id == eos_id:
            stop_reason = "eos"
            break
        out_ids.append(next_id)
        x = torch.cat([x, torch.tensor([[next_id]], dtype=torch.long, device=device)], dim=1)
    if was_training:
        model.train()
    return {
        "generated_ids": out_ids,
        "generated_text": tok.decode(out_ids, skip_special_tokens=False),
        "generated_token_count": len(out_ids),
        "prompt_token_count": len(prompt_ids),
        "stop_reason": stop_reason,
    }
