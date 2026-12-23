"""Titans-Lite: 独立した長期記憶ステートを持つ軽量メモリ層。

モデルの重み自体は推論時に書き換えず、入力ごとに別管理のメモリ行列 S [B, m, m]
（fast-weight の KV メモリ）を更新する：
  - surprise / novelty gate : 予測との差 |v_t - read_t| から書込強度を決める
  - 忘却係数 f_t            : 古い記憶を指数減衰
  - 読出ゲート              : 読んだ記憶をどれだけ出力へ混ぜるか

forward(x, state=None) → (y, new_state)。state は {"S": [B, m, m]} または None。
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class TitansLite(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.d_model = int(cfg.d_model)
        self.mem_dim = int(getattr(cfg, "titans_dim", 64))
        m = self.mem_dim
        self.key_proj = nn.Linear(self.d_model, m, bias=False)
        self.val_proj = nn.Linear(self.d_model, m, bias=False)
        self.query_proj = nn.Linear(self.d_model, m, bias=False)
        self.surprise = nn.Linear(self.d_model + m, 1)
        self.write_gate = nn.Linear(self.d_model, 1)
        self.forget_gate = nn.Linear(self.d_model, 1)
        self.read_gate = nn.Linear(self.d_model + m, 1)
        self.out_proj = nn.Linear(m, self.d_model, bias=False)
        nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.02)
        self.last_state: Optional[torch.Tensor] = None

    def init_state(self, batch: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        return torch.zeros(batch, self.mem_dim, self.mem_dim, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor, state: Optional[Dict[str, torch.Tensor]] = None
                ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """x [B,T,D] → (y [B,T,D], new_state {"S": [B,m,m]})。"""
        B, T, D = x.shape
        if state is not None and "S" in state and state["S"] is not None:
            S = state["S"]
        else:
            S = self.init_state(B, x.device, torch.float32)
        outs = []
        dt = x.dtype
        for t in range(T):
            xt = x[:, t]                                          # [B,D]
            q = F.normalize(self.query_proj(xt).float(), dim=-1)  # [B,m]
            k = F.normalize(self.key_proj(xt).float(), dim=-1)    # [B,m]
            v = self.val_proj(xt).float()                         # [B,m]
            read = torch.einsum("bik,bk->bi", S, q)               # [B,m]  S @ q
            surprise = torch.sigmoid(self.surprise(torch.cat([xt.float(), torch.abs(v - read)], dim=-1)))
            w_gate = torch.sigmoid(self.write_gate(xt.float()))
            f_gate = torch.sigmoid(self.forget_gate(xt.float()))  # [B,1]
            S = f_gate.unsqueeze(-1) * S + (w_gate * surprise).unsqueeze(-1) * (
                k.unsqueeze(-1) * v.unsqueeze(-2)
            )
            read_now = torch.einsum("bik,bk->bi", S, q)
            r_gate = torch.sigmoid(self.read_gate(torch.cat([xt.float(), read_now], dim=-1)))
            y_t = self.out_proj(read_now * r_gate).to(dt)
            outs.append(y_t)
        y = torch.stack(outs, dim=1) if outs else x.new_zeros((B, 0, D))
        return y, {"S": S}
