"""次世代 SSM 比較スイッチ用の汎用 PyTorch 実装。

- ``KouunMamba3SISO`` : Mamba-3 の簡略化 SISO 版。台形則（trapezoidal）離散化
  dt_eff_t = 0.5*(dt_t + dt_{t-1}) と再帰状態更新で Mamba-2 と比較する。
  パラメータ構成は KouunMamba2 と同じ（重みの移し替えで比較しやすい）。
- ``KouunKDA``        : Kimi Delta Attention (KDA) 風のチャネル単位ゲート付き
  Delta 則型再帰アテンション。状態 S [B,H,dk,dv] をチャネル毎の忘却ゲート f_t で減衰し、
  予測誤差 (v - S^T k) を k 方向に書き込む（delta rule）。
  どちらも torch のみで動き（T4 / Mac MPS 可）、キャッシュは非対応 (supports_cache=False)
  なので chat.py は自動で uncached 経路にフォールバックする。
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F

from .components import RMSNorm, RMSNormGated

if TYPE_CHECKING:  # pragma: no cover
    from .config import KouunConfig


class KouunMamba3SISO(nn.Module):
    """Mamba-3 簡略化 SISO 版（台形則離散化 + 再帰状態更新・torch 汎用）。"""

    supports_cache = False

    def __init__(self, cfg: "KouunConfig"):
        super().__init__()
        self.cfg = cfg
        self.d_model = cfg.d_model
        self.d_inner = cfg.d_inner
        self.nheads = cfg.ssm_nheads
        self.headdim = cfg.ssm_headdim
        self.d_state = cfg.d_state
        self.ngroups = cfg.ngroups
        self.d_conv = cfg.d_conv
        self.impl = "torch_mamba3"
        self.d_in_proj = 2 * self.d_inner + 2 * self.ngroups * self.d_state + self.nheads
        self.conv_dim = self.d_inner + 2 * self.ngroups * self.d_state
        self.in_proj = nn.Linear(self.d_model, self.d_in_proj, bias=False)
        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim, out_channels=self.conv_dim,
            kernel_size=self.d_conv, groups=self.conv_dim,
            padding=self.d_conv - 1, bias=True,
        )
        self.dt_bias = nn.Parameter(torch.empty(self.nheads, dtype=torch.float32))
        self.A_log = nn.Parameter(torch.empty(self.nheads, dtype=torch.float32))
        self.D = nn.Parameter(torch.ones(self.nheads, dtype=torch.float32))
        self.norm = RMSNormGated(self.d_inner, cfg.eps)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=False)
        with torch.no_grad():
            dt_min, dt_max = 1e-3, 1e-1
            dt = torch.exp(torch.empty(self.nheads).uniform_(math.log(dt_min), math.log(dt_max)))
            self.dt_bias.copy_(dt + torch.log(-torch.expm1(-dt)))
            self.A_log.fill_(float(torch.log(torch.arange(1, self.d_state + 1, dtype=torch.float32)).mean()))
            self.D.fill_(1.0)

    def forward(self, x: torch.Tensor, doc_ids=None) -> torch.Tensor:
        B, T, _ = x.shape
        proj = self.in_proj(x)
        z, xBC, dt = torch.split(proj, [self.d_inner, self.conv_dim, self.nheads], dim=-1)
        xBC = self.conv1d(xBC.transpose(1, 2))[:, :, :T].transpose(1, 2)
        xBC = F.silu(xBC)
        xs, Bm, Cm = torch.split(
            xBC, [self.d_inner, self.ngroups * self.d_state, self.ngroups * self.d_state], dim=-1
        )
        dtf = F.softplus(dt.float() + self.dt_bias)                # [B,T,H] FP32
        A = -torch.exp(self.A_log.float())                         # [H]
        H, P, G, Ns = self.nheads, self.headdim, self.ngroups, self.d_state
        rep = H // G
        xh = xs.view(B, T, H, P).float()
        Bx = Bm.float().view(B, T, G, Ns).repeat_interleave(rep, dim=2)     # [B,T,H,N]
        Cx = Cm.float().view(B, T, G, Ns).repeat_interleave(rep, dim=2)
        # 台形則: dt_eff_t = 0.5 * (dt_t + dt_{t-1}), dt_{-1} = dt_0
        dt_eff = dtf.clone()
        if T > 1:
            dt_eff[:, 1:, :] = 0.5 * (dtf[:, 1:, :] + dtf[:, :-1, :])
        # v5 ⑥ Boundary Mask: 文書が変わる位置で状態をリセット
        reset = None
        if doc_ids is not None:
            dd = doc_ids.to(x.device)
            if dd.dim() == 1:
                dd = dd.unsqueeze(0).expand(B, -1)
            reset = torch.ones(B, T, device=x.device, dtype=torch.float32)
            if T > 1:
                reset[:, 1:] = (dd[:, 1:] == dd[:, :-1]).to(torch.float32)
        h = xh.new_zeros(B, H, P, Ns)
        ys = []
        Dv = self.D.float().view(1, H, 1)
        Av = A.view(1, H)
        for t in range(T):
            a = torch.exp(dt_eff[:, t] * Av).view(B, H, 1, 1)
            if reset is not None:
                a = a * reset[:, t].view(B, 1, 1, 1)
            dte = dt_eff[:, t].view(B, H, 1, 1)
            h = h * a + dte * xh[:, t].unsqueeze(-1) * Bx[:, t].unsqueeze(2)
            y_t = torch.einsum("bhpn,bhn->bhp", h, Cx[:, t]) + Dv * xh[:, t]
            ys.append(y_t)
        y = torch.stack(ys, dim=1)                                # [B,T,H,P]
        y = y.to(x.dtype).reshape(B, T, self.d_inner)
        y = self.norm(y, z)
        return self.out_proj(y)

    def extra_repr(self) -> str:
        return f"Mamba3-SISO d_model={self.d_model}, nheads={self.nheads}, headdim={self.headdim}, d_state={self.d_state}"


class KouunKDA(nn.Module):
    """KDA 風: チャネル単位忘却ゲート付き Delta 則型再帰アテンション（torch 汎用）。"""

    supports_cache = False

    def __init__(self, cfg: "KouunConfig"):
        super().__init__()
        self.cfg = cfg
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_q_heads
        self.head_dim = cfg.head_dim
        self.dk = cfg.head_dim
        self.dv = cfg.head_dim
        d, H, dk, dv = self.d_model, self.n_heads, self.dk, self.dv
        self.q_proj = nn.Linear(d, H * dk, bias=False)
        self.k_proj = nn.Linear(d, H * dk, bias=False)
        self.v_proj = nn.Linear(d, H * dv, bias=False)
        self.gate_proj = nn.Linear(d, H * dk, bias=False)     # channel-wise log-decay
        self.beta_proj = nn.Linear(d, H, bias=False)          # write strength (delta rule)
        self.out_gate_proj = nn.Linear(d, H * dv, bias=False)
        self.norm = RMSNorm(d, cfg.eps)
        self.o_proj = nn.Linear(H * dv, d, bias=False)
        self.impl = "torch_kda"

    def forward(self, x: torch.Tensor, doc_ids=None) -> torch.Tensor:
        B, T, D = x.shape
        H, dk, dv = self.n_heads, self.dk, self.dv
        q = self.q_proj(x).view(B, T, H, dk).transpose(1, 2) * (dk ** -0.5)  # [B,H,T,dk]
        k = F.normalize(self.k_proj(x).view(B, T, H, dk).transpose(1, 2), dim=-1)
        v = self.v_proj(x).view(B, T, H, dv).transpose(1, 2)
        g_log = self.gate_proj(x).view(B, T, H, dk).transpose(1, 2)
        f = torch.sigmoid(g_log.float() + 1.0)               # (0,1) 忘却ゲート（初期はやや保持寄り）
        beta = torch.sigmoid(self.beta_proj(x).float()).view(B, T, H).transpose(1, 2)  # [B,H,T]
        reset = None
        if doc_ids is not None:
            dd = doc_ids.to(x.device)
            if dd.dim() == 1:
                dd = dd.unsqueeze(0).expand(B, -1)
            reset = torch.ones(B, T, device=x.device, dtype=torch.float32)
            if T > 1:
                reset[:, 1:] = (dd[:, 1:] == dd[:, :-1]).to(torch.float32)
        S = q.new_zeros(B, H, dk, dv, dtype=torch.float32)
        ys = []
        for t in range(T):
            S = S * f[:, :, t].unsqueeze(-1)                 # チャネル単位（key 次元）で減衰
            if reset is not None:
                S = S * reset[:, t].view(B, 1, 1, 1)
            kt = k[:, :, t].float()
            vt = v[:, :, t].float()
            pred = torch.einsum("bhk,bhkv->bhv", kt, S)      # 現在の記憶からの予測
            err = vt - pred                                  # delta（予測誤差）
            S = S + beta[:, :, t].view(B, H, 1, 1) * kt.unsqueeze(-1) * err.unsqueeze(-2)
            y_t = torch.einsum("bhk,bhkv->bhv", q[:, :, t].float(), S)
            ys.append(y_t)
        y = torch.stack(ys, dim=2)                           # [B,H,T,dv]
        og = torch.sigmoid(self.out_gate_proj(x).view(B, T, H, dv).transpose(1, 2))
        y = (y * og.float()).to(x.dtype).transpose(1, 2).reshape(B, T, H * dv)
        return self.o_proj(self.norm(y))

    def extra_repr(self) -> str:
        return f"KDA heads={self.n_heads}, head_dim={self.head_dim}"
