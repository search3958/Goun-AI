"""mHC 2-stream 残差（Manifold-constrained Hyper-Connections の軽量 2 ストリーム版）。

通常の 1 本の Residual Stream を 2 本に拡張し、
- read  : 2 ストリームを学習可能な凸結合で 1 本の計算入力へ
- write : 二重確率的（doubly stochastic）な mixing 行列でストリームを混ぜ、
          学習可能な write 重みでサブレイヤー出力を分配
- combine: 2 ストリームを平均して次の層へ

mixing 行列は Sinkhorn 反復で制約多様体（行和・列和 = 1）へ射影する。
初期化では read=平均、mix=恒等、write=[1,1] とし、1 サブレイヤーあたりの
更新が通常残差 x + f(x) にほぼ一致するようになっている。
"""
from __future__ import annotations

import torch
import torch.nn as nn


def sinkhorn_2x2(logits: torch.Tensor, iters: int = 5) -> torch.Tensor:
    """2x2 行列を二重確率的（行和・列和 ≈ 1）へ Sinkhorn 射影する。"""
    m = torch.exp(logits - logits.max())
    for _ in range(int(iters)):
        m = m / (m.sum(dim=-1, keepdim=True) + 1e-9)
        m = m / (m.sum(dim=-2, keepdim=True) + 1e-9)
    return m


class MHC2(nn.Module):
    """2-stream 残差の mixing パラメータ一式。"""

    def __init__(self):
        super().__init__()
        self.read_logits = nn.Parameter(torch.zeros(2))
        mix_init = torch.tensor([[6.0, -6.0], [-6.0, 6.0]])
        self.mix_logits = nn.Parameter(mix_init)
        self.write_logits = nn.Parameter(torch.zeros(2))

    def matrices(self):
        read = torch.softmax(self.read_logits, dim=-1)          # [2]
        mix = sinkhorn_2x2(self.mix_logits)                     # [2,2] row/col ~1
        write = 2.0 * torch.softmax(self.write_logits, dim=-1)  # [2], sum=2
        return read, mix, write

    def read(self, s0: torch.Tensor, s1: torch.Tensor) -> torch.Tensor:
        r = torch.softmax(self.read_logits, dim=-1)
        return r[0] * s0 + r[1] * s1

    def write(self, s0: torch.Tensor, s1: torch.Tensor, y: torch.Tensor):
        _read, mix, write = self.matrices()
        n0 = mix[0, 0] * s0 + mix[0, 1] * s1 + write[0] * y
        n1 = mix[1, 0] * s0 + mix[1, 1] * s1 + write[1] * y
        return n0, n1

    def combine(self, s0: torch.Tensor, s1: torch.Tensor) -> torch.Tensor:
        return 0.5 * (s0 + s1)
