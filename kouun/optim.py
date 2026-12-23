"""Muon (MomentUm Orthogonalized by Newton-Schulz) と AdamW のハイブリッド・オプティマイザ。

- 2D 隠れ層重み（embedding / lm_head / router / norm / bias を除く）に Muon 更新
- それ以外（embedding / lm_head / router / 1D norm / bias）は AdamW（CUDA なら fused=True）

Muon（Keller Jordan 2024）: 運動量付き勾配を Newton-Schulz 5 ステップで直交化してから
重みを更新する。直交化で特異値が均等化され、少ないステップで loss が大きく下がる。
"""
from __future__ import annotations

import math
from typing import Iterable, Optional

import torch
import torch.nn as nn


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """G [m, n] の極分解 U V^T（直交化）を Newton-Schulz 反復で近似する。"""
    assert G.ndim == 2, "Newton-Schulz は 2D 行列用です"
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16() if G.is_cuda else G.float()
    transposed = False
    if X.size(0) > X.size(1):
        X = X.T
        transposed = True
    X = X / (X.norm() + eps)
    for _ in range(int(steps)):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X


def is_muon_parameter(name: str, p: torch.Tensor) -> bool:
    """Muon を適用する 2D 隠れ層重みか（embedding / lm_head / router / norm / bias は除外）。"""
    if p.ndim != 2:
        return False
    lname = name.lower()
    if "embed_tokens" in lname or "lm_head" in lname or "router" in lname:
        return False
    if "e_score_correction_bias" in lname:
        return False
    if any("norm" in part for part in lname.split(".")):
        return False
    return True


class MuonAdamW(torch.optim.Optimizer):
    """Muon グループと AdamW グループを 1 つの Optimizer として扱うハイブリッド。

    param_groups の各 group は ``use_muon`` (bool) を持つ。
      - use_muon=True  : momentum + Newton-Schulz 直交化 + decoupled weight decay
      - use_muon=False : 通常の AdamW（CUDA なら fused AdamW に委譲）
    GradScaler.unscale_(optimizer) が全 param_groups の grad を一括でスケール解除できるよう、
    全パラメータをこのオプティマイザの param_groups に持たせる。
    """

    def __init__(self, param_groups, lr: float = 5e-4, betas=(0.9, 0.95), eps: float = 1e-8,
                 weight_decay: float = 0.1, muon_momentum: float = 0.95, muon_nesterov: bool = True,
                 ns_steps: int = 5, use_fused: Optional[bool] = None):
        groups = []
        for g in param_groups:
            g = dict(g)
            g.setdefault("lr", lr)
            g.setdefault("betas", betas)
            g.setdefault("eps", eps)
            g.setdefault("weight_decay", weight_decay)
            g.setdefault("use_muon", False)
            g.setdefault("momentum", muon_momentum)
            g.setdefault("nesterov", muon_nesterov)
            g.setdefault("ns_steps", ns_steps)
            groups.append(g)
        super().__init__(groups, defaults=dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))
        # ---- AdamW 側は torch.optim.AdamW に委譲（CUDA なら fused を試す） ----
        adam_groups = [{"params": g["params"], "lr": g["lr"], "betas": tuple(g["betas"]),
                        "eps": g["eps"], "weight_decay": g["weight_decay"]}
                       for g in self.param_groups if not g.get("use_muon", False)]
        self._has_adam = any(len(g["params"]) > 0 for g in adam_groups)
        self._adamw = None
        self._kouun_fused = False
        if self._has_adam:
            adam_groups = [g for g in adam_groups if len(g["params"]) > 0]
            if use_fused is None:
                params = [p for g in adam_groups for p in g["params"]]
                use_fused = bool(params) and all(p.is_cuda for p in params)
            if use_fused:
                try:
                    self._adamw = torch.optim.AdamW(adam_groups, lr=lr, betas=tuple(betas), eps=eps, fused=True)
                    self._kouun_fused = True
                except (TypeError, RuntimeError, ValueError):
                    self._adamw = torch.optim.AdamW(adam_groups, lr=lr, betas=tuple(betas), eps=eps)
            else:
                self._adamw = torch.optim.AdamW(adam_groups, lr=lr, betas=tuple(betas), eps=eps)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        # ---- Muon グループ ----
        for group in self.param_groups:
            if not group.get("use_muon", False):
                continue
            lr = float(group["lr"])
            mu = float(group.get("momentum", 0.95))
            nesterov = bool(group.get("nesterov", True))
            ns_steps = int(group.get("ns_steps", 5))
            wd = float(group.get("weight_decay", 0.0))
            for p in group["params"]:
                g = p.grad
                if g is None:
                    continue
                if g.is_sparse:
                    g = g.to_dense()
                state = self.state[p]
                buf = state.get("momentum_buffer")
                if buf is None:
                    buf = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state["momentum_buffer"] = buf
                buf.mul_(mu).add_(g)
                upd = g.add(buf, alpha=mu) if nesterov else buf
                X = zeropower_via_newtonschulz5(upd.float(), steps=ns_steps)
                # 行列の縦横比に応じたスケール（fan-out / fan-in）
                scale = math.sqrt(max(1.0, float(p.size(0)) / float(p.size(1))))
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(X.to(p.dtype), alpha=-lr * scale)
        # ---- AdamW グループ ----
        if self._adamw is not None:
            adam_groups_out = [g for g in self.param_groups if not g.get("use_muon", False)]
            for g_out, g_in in zip(adam_groups_out, self._adamw.param_groups):
                g_in["lr"] = g_out["lr"]
                g_in["weight_decay"] = g_out.get("weight_decay", 0.0)
            self._adamw.step()
        return loss


class HybridMuonAdamW(MuonAdamW):
    """互換用エイリアス。"""
