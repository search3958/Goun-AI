"""言語モデル損失ユーティリティ。

- ``z_loss_term(logits, labels)`` : z-loss = mean(logsumexp(logits)^2)（有効トークンのみ）
- ``linear_ce_mean(hidden, lm_head, targets, ...)`` : fused chunked linear + cross entropy。
  巨大な [N, V] logits を一気に作らずチャンクごとに ``linear -> CE`` するので、
  学習ピーク VRAM を削減できる（``full`` と loss・勾配が一致）。
- Adaptive 2 段ヘッド（``AdaptiveLMHead``）にも同じインターフェースで対応。
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .head import AdaptiveLMHead


def z_loss_term(logits: torch.Tensor, labels: torch.Tensor, ignore_index: int = -100) -> torch.Tensor:
    """mean over valid tokens of logsumexp(logits)^2 (logits: [..., V], labels: [...])."""
    flat_logits = logits.float().reshape(-1, logits.size(-1))
    flat_labels = labels.reshape(-1)
    valid = flat_labels != ignore_index
    if not bool(valid.any().item()):
        return flat_logits.new_zeros(())
    lse = torch.logsumexp(flat_logits[valid], dim=-1)
    return (lse * lse).mean()


def _is_adaptive(head) -> bool:
    return isinstance(head, AdaptiveLMHead)


def _head_weight(head):
    if isinstance(head, nn.Module):
        if hasattr(head, "weight"):
            return head.weight
        return None
    return head


def linear_ce_mean(hidden: torch.Tensor, head, targets: torch.Tensor, *,
                   ignore_index: int = -100, chunk_size: Optional[int] = None,
                   z_loss: float = 0.0) -> Tuple[torch.Tensor, dict]:
    """hidden [..., D] と targets [...] から平均 CE（+ z-loss）を返す。

    head: ``nn.Linear`` / 重みテンソル [V, D] / ``AdaptiveLMHead``。
    chunk_size=None は full（一括 linear）だが、それでも 1 回の linear で [N, V] を作る。
    """
    hidden = hidden.reshape(-1, hidden.size(-1))
    targets = targets.reshape(-1)
    if _is_adaptive(head):
        loss = head.mean_nll(hidden, targets, ignore_index=ignore_index, chunk_size=chunk_size)
        return loss, {"z_loss": 0.0, "n_tokens": int((targets != ignore_index).sum().item())}
    weight = _head_weight(head)
    if weight is None:
        raise TypeError(f"unsupported lm_head type: {type(head)!r}")
    N = targets.shape[0]
    n_valid = int((targets != ignore_index).sum().item())
    if n_valid == 0:
        zero = hidden.float().sum() * 0.0
        return zero, {"z_loss": 0.0, "n_tokens": 0}
    if chunk_size is None or chunk_size >= N:
        logits = F.linear(hidden, weight)
        ce = F.cross_entropy(logits.float(), targets, ignore_index=ignore_index)
        zl = z_loss_term(logits, targets, ignore_index=ignore_index)
        total = ce + (float(z_loss) * zl if z_loss else 0.0)
        return total, {"z_loss": float(zl.detach().cpu()), "n_tokens": n_valid}
    step = int(chunk_size)
    ce_sum = hidden.new_zeros((), dtype=torch.float32)
    z_sum = hidden.new_zeros((), dtype=torch.float32)
    for s in range(0, N, step):
        e = min(N, s + step)
        hs = hidden[s:e]
        ys = targets[s:e]
        if not bool((ys != ignore_index).any().item()):
            continue
        logits = F.linear(hs, weight)
        lf = logits.float()
        ce_sum = ce_sum + F.cross_entropy(lf, ys, ignore_index=ignore_index, reduction="sum")
        if z_loss:
            valid = ys != ignore_index
            lse = torch.logsumexp(lf[valid], dim=-1)
            z_sum = z_sum + (lse * lse).sum()
    ce = ce_sum / float(n_valid)
    zl = z_sum / float(n_valid)
    total = ce + (float(z_loss) * zl if z_loss else 0.0)
    return total, {"z_loss": float(zl.detach().cpu()), "n_tokens": n_valid}
