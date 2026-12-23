"""DeepSeekMoE。

- shared expert 1 個 (常時有効) + fine-grained routed experts (SwiGLU)
- group-limited routing (sigmoid スコア + FP32 正規化、2 段選択)
- aux-loss-free 負荷分散 (FP32 router bias のオンライン更新)
  ※ DDP 学習時は各 rank の負荷統計 (expert ごとのトークン数) を all_reduce で合算してから
    全 rank で同じ bias 更新を行う (update_router_bias(sync_dist=True))
- 学習時 capacity factor=1.25 / 推論時はトークンドロップなし
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Optional

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from .components import SwiGLU, autocast_disabled

if TYPE_CHECKING:  # pragma: no cover
    from .config import KouunConfig


def _world_size() -> int:
    if dist.is_available() and dist.is_initialized():
        return dist.get_world_size()
    return 1


class MoERouter(nn.Module):
    """FP32 router + group-limited routing + aux-loss-free bias。

    DeepSeek-V3 方式:
      1) logits = x @ W^T (FP32) → scores = sigmoid(logits)
      2) scores_for_choice = scores + e_score_correction_bias (bias は選択のみに使用)
      3) group_scores = 各グループ内 top-2 の scores_for_choice の和 → 上位 top_k_groups グループを選択
      4) 選択グループ内の expert から scores_for_choice 上位 top_k を選択
      5) 重み = 元の scores を正規化 (norm_topk_prob) × routed_scaling_factor
    """

    def __init__(self, cfg: "KouunConfig"):
        super().__init__()
        self.cfg = cfg
        self.n_routed = cfg.n_routed_experts
        self.top_k = cfg.top_k
        self.n_groups = cfg.n_expert_groups
        self.top_k_groups = cfg.top_k_groups
        self.group_size = self.n_routed // self.n_groups
        self.scaling = cfg.routed_scaling_factor
        self.norm_topk_prob = cfg.norm_topk_prob

        # router 重みは FP32 で保持 (設計書: router は FP32)
        self.weight = nn.Parameter(torch.empty(self.n_routed, cfg.d_model, dtype=torch.float32))
        # aux-loss-free 負荷分散用の expert ごとバイアス (オンライン更新・勾配なし)
        self.register_buffer("e_score_correction_bias", torch.zeros(self.n_routed, dtype=torch.float32))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor):
        """x: [N, D] (任意の先頭次元で flatten 済み)。戻り値 topk_idx [N,k] int64, topk_weight [N,k] fp32。

        router の行列積・sigmoid・top-k 選択は autocast を切って FP32 で計算する。
        """
        with autocast_disabled(x.device):
            xf = x.float()
            logits = F.linear(xf, self.weight)                       # [N, E] FP32
            scores = torch.sigmoid(logits)                           # [N, E] FP32
            scores_for_choice = scores + self.e_score_correction_bias.to(scores.dtype)

            N = scores.shape[0]
            g = scores_for_choice.view(N, self.n_groups, self.group_size)
            group_scores = g.topk(2, dim=-1).values.sum(dim=-1)      # [N, G]
            group_idx = group_scores.topk(self.top_k_groups, dim=-1).indices  # [N, Kg]
            group_mask = torch.zeros(N, self.n_groups, dtype=torch.bool, device=x.device)
            group_mask.scatter_(1, group_idx, True)
            expert_mask = group_mask.unsqueeze(-1).expand(N, self.n_groups, self.group_size).reshape(N, self.n_routed)

            masked = scores_for_choice.masked_fill(~expert_mask, float("-inf"))
            topk_idx = masked.topk(self.top_k, dim=-1).indices       # [N, k]
            topk_weight = scores.gather(1, topk_idx)                 # 元の sigmoid スコア (bias なし)

            if self.top_k > 1 and self.norm_topk_prob:
                topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)
            topk_weight = topk_weight * self.scaling
        return topk_idx, topk_weight

    def _counts_from_topk(self, topk_idx: torch.Tensor) -> torch.Tensor:
        # bincount は MPS で未実装のことがあるため CPU で数えてから device へ戻す
        flat = topk_idx.reshape(-1).detach().to("cpu")
        counts = torch.bincount(flat, minlength=self.n_routed).to(
            device=self.e_score_correction_bias.device, dtype=torch.float32
        )
        return counts

    @torch.no_grad()
    def update_bias(self, topk_idx: torch.Tensor, update_rate: Optional[float] = None,
                    sync_dist: bool = False) -> torch.Tensor:
        """aux-loss-free 負荷分散: b_e += γ * sign(mean_load - load_e)

        - 過負荷 (load_e > mean) の expert は bias が下がり選ばれにくくなる
        - 過小負荷の expert は bias が上がり選ばれやすくなる
        sync_dist=True かつ分散学習中なら、全 rank の負荷統計を all_reduce(SUM) で合算してから
        同じ bias 更新を全 rank で適用する。
        戻り値: 更新後の bias (detach)
        """
        counts = self._counts_from_topk(topk_idx)
        if sync_dist and _world_size() > 1:
            dist.all_reduce(counts, op=dist.ReduceOp.SUM)
        return self.update_bias_from_counts(counts, update_rate)

    @torch.no_grad()
    def update_bias_from_counts(self, counts: torch.Tensor, update_rate: Optional[float] = None) -> torch.Tensor:
        rate = self.cfg.router_bias_update_rate if update_rate is None else update_rate
        counts = counts.to(device=self.e_score_correction_bias.device, dtype=torch.float32)
        mean_load = counts.sum() / self.n_routed
        delta = torch.sign(mean_load - counts) * rate
        self.e_score_correction_bias.add_(delta.to(self.e_score_correction_bias.dtype))
        # 安定のため [-1, 1] にクランプ
        self.e_score_correction_bias.clamp_(-1.0, 1.0)
        return self.e_score_correction_bias.detach().clone()


class DeepSeekMoE(nn.Module):
    """DeepSeekMoE 型 MoE ブロック（全層に配置）。

    - routed experts: n_routed_experts 個の fine-grained SwiGLU (expert_ff)
    - shared experts: n_shared_experts 個（常時有効、ff = expert_ff * n_shared_experts）
    - dispatch 方式は 2 つ（cfg.moe_mode / forward(moe_mode=...)):
        * ``sparse``   : 従来の可変長 dispatch。学習時は capacity factor (1.25) で容量を制限
                        （超過分はドロップ）、eval 時はトークンドロップなし。
        * ``capacity`` : 固定 shape padded dispatch。全 expert に一律 [capacity, D] を渡すので
                         TPU / torch.compile 向けに shape が静的。capacity は
                         ceil(capacity_factor * N * top_k / n_routed)（train / eval 共通）。
    - forward 中に最後の topk_idx を記録し、update_router_bias() でオンライン更新する。
    """

    def __init__(self, cfg: "KouunConfig"):
        super().__init__()
        self.cfg = cfg
        self.n_routed = cfg.n_routed_experts
        self.top_k = cfg.top_k
        self.capacity_factor = cfg.capacity_factor
        self.moe_mode = getattr(cfg, "moe_mode", "sparse")
        self.router = MoERouter(cfg)
        self.experts = nn.ModuleList([SwiGLU(cfg.d_model, cfg.expert_ff) for _ in range(self.n_routed)])
        self.shared_experts = SwiGLU(cfg.d_model, cfg.expert_ff * cfg.n_shared_experts)
        self.last_topk_idx: Optional[torch.Tensor] = None
        self.last_load_counts: Optional[torch.Tensor] = None
        self.last_synced_load_counts: Optional[torch.Tensor] = None

    def _capacity_for(self, n_tokens: int) -> int:
        cf = self.capacity_factor if self.capacity_factor is not None else 1.25
        return max(1, int(math.ceil(cf * n_tokens * self.top_k / self.n_routed)))

    def _dispatch_sparse(self, flat: torch.Tensor, topk_idx: torch.Tensor,
                         topk_weight: torch.Tensor, capacity: Optional[int]) -> torch.Tensor:
        """可変長 dispatch。experts を 1 回 sort でまとめて振り分ける (旧: expert ごとに nonzero を E 回)。"""
        N, D = flat.shape
        E, k = self.n_routed, self.top_k
        out = self.shared_experts(flat)                    # shared expert は常時有効
        dtype = out.dtype
        flat_e = topk_idx.reshape(-1)                       # [N*k] expert id
        flat_w = topk_weight.reshape(-1)                    # [N*k] weight fp32
        flat_idx = torch.arange(N * k, device=flat.device, dtype=torch.int64)
        # (expert, flat index) 順に並べる。以前の (topk_idx == e).nonzero() と同じ順序を保つ。
        order = torch.argsort(flat_e * (N * k) + flat_idx)
        counts = torch.bincount(flat_e.detach().to("cpu"), minlength=E).tolist()
        offset = 0
        for e in range(E):
            c = int(counts[e])
            if c == 0:
                continue
            sel = order[offset:offset + c]
            offset += c
            token_idx = flat_idx[sel] // k
            weights = flat_w[sel].to(dtype)
            if capacity is not None and c > capacity:
                # 学習時のみ: 容量超過分をスコア上位から capacity 件だけ残す
                keep = weights.float().topk(capacity, dim=0).indices
                token_idx = token_idx[keep]
                weights = weights[keep]
            y = self.experts[e](flat[token_idx])
            out = out.index_add(0, token_idx, (y * weights.unsqueeze(-1)).to(dtype))
        return out

    def _dispatch_capacity(self, flat: torch.Tensor, topk_idx: torch.Tensor,
                           topk_weight: torch.Tensor, capacity: int) -> torch.Tensor:
        """固定 shape padded dispatch (TPU / torch.compile 向け)。

        各 expert について、割り当てトークンを重み降順で上位 capacity 件選び (超過はドロップ)、
        残りスロットは重み 0 のパディングとして一律 [capacity, D] で expert を実行する。
        ルーティング結果 (topk_idx) は sparse と完全に同じなので bias 更新・load_ratio もそのまま。
        """
        N, D = flat.shape
        E, k = self.n_routed, self.top_k
        out = self.shared_experts(flat)
        dtype = out.dtype
        flat_e = topk_idx.reshape(-1)                       # [N*k]
        flat_w = topk_weight.reshape(-1).float()            # [N*k]
        tok_ids = torch.arange(N, device=flat.device, dtype=torch.int64).repeat_interleave(k)
        n_assign = N * k
        cap = min(int(capacity), int(n_assign))
        neg_inf = torch.tensor(float("-inf"), device=flat.device, dtype=torch.float32)
        zero = torch.zeros((), device=flat.device, dtype=torch.float32)
        for e in range(E):
            mask = flat_e == e                            # [N*k] bool（固定 shape）
            key = torch.where(mask, flat_w, neg_inf)
            vals, pos = torch.topk(key, cap)               # 固定 shape [cap]
            keep = mask[pos]
            w_e = torch.where(keep, vals, zero).to(dtype)  # パディングは重み 0
            t_e = tok_ids[pos]                             # [cap]
            y = self.experts[e](flat[t_e])                 # [cap, D] 固定 shape
            out = out.index_add(0, t_e, (y * w_e.unsqueeze(-1)).to(dtype))
        return out

    def forward(self, x: torch.Tensor, use_capacity: Optional[bool] = None,
                moe_mode: Optional[str] = None) -> torch.Tensor:
        B, T, D = x.shape
        N = B * T
        flat = x.reshape(N, D)

        topk_idx, topk_weight = self.router(flat)          # [N,k] int64, [N,k] fp32
        mode = moe_mode or self.moe_mode
        if mode == "capacity":
            capacity = self._capacity_for(N)
            out = self._dispatch_capacity(flat, topk_idx, topk_weight, capacity)
        elif mode == "sparse":
            if use_capacity is None:
                use_capacity = self.training
            capacity = None
            if use_capacity and self.capacity_factor is not None:
                capacity = self._capacity_for(N)
            out = self._dispatch_sparse(flat, topk_idx, topk_weight, capacity)
        else:
            raise ValueError(f"unknown moe_mode: {mode!r} (sparse | capacity)")

        if self.training:
            self.last_topk_idx = topk_idx.detach()
            with torch.no_grad():
                self.last_load_counts = self.router._counts_from_topk(topk_idx).detach()

        return out.reshape(B, T, D).to(x.dtype)

    @torch.no_grad()
    def update_router_bias(self, update_rate: Optional[float] = None, sync_dist: bool = False):
        """学習ループの backward 後に呼ぶ: FP32 router bias をオンライン更新。

        sync_dist=True かつ分散学習中なら、全 rank の expert 負荷 (last_load_counts) を
        合算してから同じ bias 更新を全 rank に適用する。
        戻り値: 更新後の bias (detach)。last_topk_idx が無ければ None。
        """
        if self.last_topk_idx is None and self.last_load_counts is None:
            return None
        if self.last_load_counts is not None:
            counts = self.last_load_counts
        else:
            counts = self.router._counts_from_topk(self.last_topk_idx)
        if sync_dist and _world_size() > 1:
            counts = counts.clone()
            dist.all_reduce(counts, op=dist.ReduceOp.SUM)
        self.last_synced_load_counts = counts.detach()
        bias = self.router.update_bias_from_counts(counts, update_rate)
        self.last_topk_idx = None
        return bias

    def extra_repr(self) -> str:
        return (f"n_routed={self.n_routed}, n_shared={self.cfg.n_shared_experts}, top_k={self.top_k}, "
                f"expert_ff={self.cfg.expert_ff}, groups={self.cfg.n_expert_groups}/top{self.cfg.top_k_groups}, "
                f"capacity_factor={self.capacity_factor}")
