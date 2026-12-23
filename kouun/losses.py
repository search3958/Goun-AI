"""言語モデル損失ユーティリティ。

- ``z_loss_term(logits, labels)`` : z-loss = mean(logsumexp(logits)^2)（有効トークンのみ）
- ``linear_ce_tensor(hidden, head, targets, ...)`` : fused chunked linear + cross entropy。
  巨大な [N, V] logits を一気に作らずチャンクごとに ``linear -> CE`` するので
  学習ピーク VRAM を削減できる（``full`` と loss・勾配が一致）。
  戻り値はデバイス上のテンソルのみで、ホスト同期 (.item()) を一切行わない
  （v3: 学習ループの毎 step 同期を廃止するため）。
- ``linear_ce_mean(...)`` : 従来の互換 API (情報 dict に Python の float / int を返す)。
- Adaptive 2 段ヘッド（``AdaptiveLMHead``）にも同じインターフェースで対応。
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .head import AdaptiveLMHead


def z_loss_term(logits: torch.Tensor, labels: torch.Tensor, ignore_index: int = -100) -> torch.Tensor:
    """mean over valid tokens of logsumexp(logits)^2 (logits: [..., V], labels: [...]).

    v3: 有効トークンの有無をホストで判定せず、デバイス上のマスクで平均する（同期なし）。
    """
    flat_logits = logits.float().reshape(-1, logits.size(-1))
    flat_labels = labels.reshape(-1)
    valid = flat_labels != ignore_index
    lse = torch.logsumexp(flat_logits, dim=-1)
    z = (lse * lse) * valid.to(lse.dtype)
    denom = valid.sum().clamp(min=1).to(lse.dtype)
    return z.sum() / denom


def _is_adaptive(head) -> bool:
    return isinstance(head, AdaptiveLMHead)


def _head_weight(head):
    if isinstance(head, nn.Module):
        if hasattr(head, "weight"):
            return head.weight
        return None
    return head


def linear_ce_tensor(hidden: torch.Tensor, head, targets: torch.Tensor, *,
                     ignore_index: int = -100, chunk_size: Optional[int] = None,
                     z_loss: float = 0.0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """hidden [..., D] と targets [...] から (平均 CE+z-loss, z_loss 平均, 有効トークン数) を返す。

    すべてデバイス上のテンソルで、ホスト同期は行わない。
    """
    hidden = hidden.reshape(-1, hidden.size(-1))
    targets = targets.reshape(-1)
    if _is_adaptive(head):
        loss = head.mean_nll(hidden, targets, ignore_index=ignore_index, chunk_size=chunk_size)
        zero = loss.new_zeros(())
        return loss, zero, (targets != ignore_index).sum().to(loss.dtype)
    weight = _head_weight(head)
    if weight is None:
        raise TypeError(f"unsupported lm_head type: {type(head)!r}")
    N = targets.shape[0]
    valid = targets != ignore_index
    n_valid_t = valid.sum().to(torch.float32)
    denom = n_valid_t.clamp(min=1.0)
    if chunk_size is None or chunk_size >= N:
        logits = F.linear(hidden, weight)
        lf = logits.float()
        ce_sum = F.cross_entropy(lf, targets, ignore_index=ignore_index, reduction="sum")
        if z_loss:
            zl_sum = z_loss_term(lf, targets, ignore_index=ignore_index) * n_valid_t
        else:
            zl_sum = lf.new_zeros(())
        zl = zl_sum / denom
        total = ce_sum / denom + (float(z_loss) * zl if z_loss else 0.0)
        return total, zl, n_valid_t
    step = int(chunk_size)
    ce_sum = hidden.new_zeros((), dtype=torch.float32)
    z_sum = hidden.new_zeros((), dtype=torch.float32)
    for s in range(0, N, step):
        e = min(N, s + step)
        hs = hidden[s:e]
        ys = targets[s:e]
        logits = F.linear(hs, weight)
        lf = logits.float()
        ce_sum = ce_sum + F.cross_entropy(lf, ys, ignore_index=ignore_index, reduction="sum")
        if z_loss:
            # 有効トークンだけをホストで選ばず、マスク付きで lse^2 を足す（同期なし）
            v = (ys != ignore_index).to(torch.float32)
            lse = torch.logsumexp(lf, dim=-1)
            z_sum = z_sum + ((lse * lse) * v).sum()
    ce = ce_sum / denom
    zl = z_sum / denom
    total = ce + (float(z_loss) * zl if z_loss else 0.0)
    return total, zl, n_valid_t


def linear_ce_mean(hidden: torch.Tensor, head, targets: torch.Tensor, *,
                   ignore_index: int = -100, chunk_size: Optional[int] = None,
                   z_loss: float = 0.0) -> Tuple[torch.Tensor, dict]:
    """hidden [..., D] と targets [...] から平均 CE（+ z-loss）を返す。

    head: ``nn.Linear`` / 重みテンソル [V, D] / ``AdaptiveLMHead``。
    chunk_size=None は full（一括 linear）だが、それでも 1 回の linear で [N, V] を作る。
    戻り値の info は Python の float / int（互換 API。eval / テスト用）。
    """
    total, zl, n_valid = linear_ce_tensor(hidden, head, targets, ignore_index=ignore_index,
                                          chunk_size=chunk_size, z_loss=z_loss)
    return total, {"z_loss": float(zl.detach().cpu()), "n_tokens": int(n_valid.item())}
