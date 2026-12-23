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
        self.router_mode = getattr(cfg, "moe_router", "softmax")

        # router 重みは FP32 で保持 (設計書: router は FP32)
        self.weight = nn.Parameter(torch.empty(self.n_routed, cfg.d_model, dtype=torch.float32))
        # aux-loss-free 負荷分散用の expert ごとバイアス (オンライン更新・勾配なし)
        self.register_buffer("e_score_correction_bias", torch.zeros(self.n_routed, dtype=torch.float32))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor, k: Optional[int] = None):
        """x: [N, D] (任意の先頭次元で flatten 済み)。

        - softmax モード: (topk_idx [N,k] int64, topk_weight [N,k] fp32)
        - relu モード (ReMoE): 密ゲート行列 gate [N, E] fp32（0 の専門家は計算スキップ）
        k を渡すと選択数を top_k の代わりに k にする（Compute Controller 用）。
        """
        if self.router_mode == "relu":
            return self.forward_relu(x)
        top_k = self.top_k if k is None else int(k)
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
            topk_idx = masked.topk(top_k, dim=-1).indices        # [N, k]
            topk_weight = scores.gather(1, topk_idx)                 # 元の sigmoid スコア (bias なし)

            if top_k > 1 and self.norm_topk_prob:
                topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)
            topk_weight = topk_weight * self.scaling
        return topk_idx, topk_weight

    def forward_relu(self, x: torch.Tensor) -> torch.Tensor:
        """ReMoE: ReLU ゲート。負のスコアは 0 になり、そのトークンは専門家を呼ばない。

        gate[n, e] = relu(x_n W_e^T + bias_e)  (bias は aux-loss-free 補正)
        0 個〜複数個の専門家が動的に選ばれる（top-k 固定なし）。
        """
        with autocast_disabled(x.device):
            xf = x.float()
            logits = F.linear(xf, self.weight)                       # [N, E]
            scores = torch.relu(logits)
            scores_for_choice = scores + self.e_score_correction_bias.to(scores.dtype)
            gate = torch.relu(scores_for_choice)
            if self.scaling != 1.0:
                gate = gate * self.scaling
        return gate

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


class ComputeController(nn.Module):
    """Adaptive Compute Controller: hidden state からトークン難易度を推定し、
    MoE の計算予算を Easy=Top-1 / Normal=Top-k / Hard=Top-k+1 に動的に調整する。

    score = sigmoid(w · h) ∈ (0,1)。しきい値で予算を決めるが、選択スロットの重みには
    sigmoid((score - thr) * 4) の微分可能なゲートを掛けるので score に勾配が流れる。
    Mamba の状態更新そのものはスキップしない（常に全トークン処理）。
    """

    def __init__(self, cfg: "KouunConfig"):
        super().__init__()
        self.cfg = cfg
        self.top_k = int(cfg.top_k)
        self.easy_thr = float(cfg.controller_easy_thr)
        self.hard_thr = float(cfg.controller_hard_thr)
        self.score = nn.Linear(cfg.d_model, 1)
        nn.init.zeros_(self.score.bias)
        nn.init.normal_(self.score.weight, mean=0.0, std=0.02)
        self.last_stats = {}

    def forward(self, flat: torch.Tensor):
        s = torch.sigmoid(self.score(flat.float()).squeeze(-1))        # [N]
        budget = torch.full_like(s, self.top_k, dtype=torch.long)
        budget = torch.where(s < self.easy_thr, torch.ones_like(budget), budget)
        budget = torch.where(s > self.hard_thr, torch.full_like(budget, self.top_k + 1), budget)
        return s, budget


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
        self.controller = ComputeController(cfg) if getattr(cfg, "compute_controller", False) else None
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

    def _dispatch_relu(self, flat: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        """ReMoE dispatch: gate > 0 の専門家だけを呼ぶ（ゼロ出力トークンは計算スキップ）。"""
        N, D = flat.shape
        E = self.n_routed
        out = self.shared_experts(flat)
        dtype = out.dtype
        for e in range(E):
            col = gate[:, e]
            token_idx = torch.nonzero(col > 0, as_tuple=False).flatten()
            if token_idx.numel() == 0:
                continue
            weights = col[token_idx].to(dtype)
            y = self.experts[e](flat[token_idx])
            out = out.index_add(0, token_idx, (y * weights.unsqueeze(-1)).to(dtype))
        return out

    def _dispatch_budget(self, flat: torch.Tensor, topk_idx: torch.Tensor,
                         topk_weight: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
        """Adaptive Compute Controller 用: トークンごとに keep された専門家だけを実行する。"""
        N, D = flat.shape
        E = self.n_routed
        k = topk_idx.shape[1]
        out = self.shared_experts(flat)
        dtype = out.dtype
        tok_ids = torch.arange(N, device=flat.device).unsqueeze(1).expand(N, k)
        sel_tok = tok_ids[keep]
        sel_exp = topk_idx[keep]
        sel_w = topk_weight[keep]
        if sel_tok.numel() == 0:
            return out, sel_exp
        order = torch.argsort(sel_exp)
        se = sel_exp[order]
        st = sel_tok[order]
        sw = sel_w[order]
        counts = torch.bincount(se.detach().to("cpu"), minlength=E).tolist()
        off = 0
        for e in range(E):
            c = int(counts[e])
            if c == 0:
                continue
            tok = st[off:off + c]
            w = sw[off:off + c].to(dtype)
            off += c
            y = self.experts[e](flat[tok])
            out = out.index_add(0, tok, (y * w.unsqueeze(-1)).to(dtype))
        return out, sel_exp

    def forward(self, x: torch.Tensor, use_capacity: Optional[bool] = None,
                moe_mode: Optional[str] = None) -> torch.Tensor:
        B, T, D = x.shape
        N = B * T
        flat = x.reshape(N, D)

        if getattr(self.router, "router_mode", "softmax") == "relu":
            gate = self.router(flat)                        # [N, E] dense
            out = self._dispatch_relu(flat, gate)
            if self.training:
                self.last_topk_idx = None
                counts = gate.detach().gt(0).sum(dim=0).to("cpu", dtype=torch.float32)
                if counts.numel() < self.n_routed:
                    counts = F.pad(counts, (0, self.n_routed - counts.numel()))
                self.last_load_counts = counts.detach()
            return out.reshape(B, T, D).to(x.dtype)

        if self.controller is not None:
            # ---- Adaptive Compute Controller: トークン難易度で予算を動的に調整 ----
            score, budget = self.controller(flat)            # [N], [N]
            k_max = self.top_k + 1
            topk_idx, topk_weight = self.router(flat, k=k_max)
            order = topk_weight.argsort(dim=-1, descending=True)
            topk_idx = topk_idx.gather(1, order)
            topk_weight = topk_weight.gather(1, order)
            slots = torch.arange(k_max, device=flat.device).unsqueeze(0)
            thr = torch.full((1, k_max), self.controller.easy_thr, device=flat.device,
                             dtype=score.dtype)
            thr[:, -1] = self.controller.hard_thr
            gate = torch.sigmoid((score.unsqueeze(1) - thr) * 4.0)
            gate = torch.where(slots == 0, torch.ones_like(gate), gate)
            topk_weight = topk_weight * gate
            keep = (slots < budget.unsqueeze(1)) & (gate > 0.5)
            keep[:, 0] = True
            out, sel_exp = self._dispatch_budget(flat, topk_idx, topk_weight, keep)
            if self.training:
                self.last_topk_idx = None
                counts = torch.bincount(sel_exp.detach().to("cpu"), minlength=self.n_routed).to(torch.float32)
                self.last_load_counts = counts.detach()
                with torch.no_grad():
                    b = budget.detach().cpu()
                    hist = {int(v): int((b == v).sum().item()) for v in torch.unique(b).tolist()}
                    self.controller.last_stats = {
                        "budget_mean": float(b.float().mean()),
                        "budget_hist": hist,
                        "score_mean": float(score.detach().mean().cpu()),
                        "kept_ratio": float(keep.float().mean().cpu()),
                    }
            return out.reshape(B, T, D).to(x.dtype)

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
                f"capacity_factor={self.capacity_factor}, router={getattr(self.cfg, 'moe_router', 'softmax')}")


class LoRAMoE(nn.Module):
    """LoRA-MoE: 共通の太いベース FFN 1 本 + 超軽量な低ランク差分アダプタ n 個を top-k 合成。

    out(x) = shared(x) + base_ffn(x) + Σ_{e ∈ top-k} w_e · (x A_e) B_e
      - A_e: [D, r], B_e: [r, D]。専門家は行列 1 本ずつではなく低ランク差分だけなので
        64 個持っても sparse 12 個の SwiGLU よりパラメータ・VRAM が小さい。
      - ルーター・負荷統計・aux-loss-free bias は DeepSeekMoE と同じ仕組みを共有する。
    """

    def __init__(self, cfg: "KouunConfig"):
        super().__init__()
        self.cfg = cfg
        self.n_routed = int(cfg.n_lora_experts)
        self.top_k = int(cfg.top_k)
        self.rank = int(cfg.lora_rank)
        self.capacity_factor = cfg.capacity_factor
        self.moe_mode = "lora"
        router_cfg = cfg.with_overrides(n_routed_experts=self.n_routed)
        self.router = MoERouter(router_cfg)
        self.base_ffn = SwiGLU(cfg.d_model, cfg.expert_ff)              # 共通の太いベース FFN
        self.shared_experts = SwiGLU(cfg.d_model, cfg.expert_ff * cfg.n_shared_experts)
        self.lora_A = nn.Parameter(torch.empty(self.n_routed, cfg.d_model, self.rank))
        self.lora_B = nn.Parameter(torch.empty(self.n_routed, self.rank, cfg.d_model))
        nn.init.normal_(self.lora_A, mean=0.0, std=0.02)
        nn.init.normal_(self.lora_B, mean=0.0, std=0.02)
        self.last_topk_idx: Optional[torch.Tensor] = None
        self.last_load_counts: Optional[torch.Tensor] = None
        self.last_synced_load_counts: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor, use_capacity: Optional[bool] = None,
                moe_mode: Optional[str] = None) -> torch.Tensor:
        B, T, D = x.shape
        N = B * T
        flat = x.reshape(N, D)
        topk_idx, topk_weight = self.router(flat)          # [N,k]
        out = self.shared_experts(flat) + self.base_ffn(flat)
        dtype = out.dtype
        E, k = self.n_routed, self.top_k
        flat_e = topk_idx.reshape(-1)
        flat_w = topk_weight.reshape(-1)
        flat_idx = torch.arange(N * k, device=flat.device, dtype=torch.int64)
        order = torch.argsort(flat_e * (N * k) + flat_idx)
        counts = torch.bincount(flat_e.detach().to("cpu"), minlength=E).tolist()
        offset = 0
        delta = torch.zeros_like(flat)
        for e in range(E):
            c = int(counts[e])
            if c == 0:
                continue
            sel = order[offset:offset + c]
            offset += c
            token_idx = flat_idx[sel] // k
            weights = flat_w[sel].to(dtype)
            x_e = flat[token_idx]
            proj = x_e @ self.lora_A[e]                     # [c, r]
            d_e = proj @ self.lora_B[e]                     # [c, D]
            delta = delta.index_add(0, token_idx, (d_e * weights.unsqueeze(-1)).to(dtype))
        out = out + delta
        if self.training:
            self.last_topk_idx = topk_idx.detach()
            with torch.no_grad():
                self.last_load_counts = self.router._counts_from_topk(topk_idx).detach()
        return out.reshape(B, T, D).to(x.dtype)

    @torch.no_grad()
    def update_router_bias(self, update_rate: Optional[float] = None, sync_dist: bool = False):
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
        return (f"LoRA-MoE n_lora_experts={self.n_routed}, rank={self.rank}, top_k={self.top_k}, "
                f"base_ff={self.cfg.expert_ff}, shared={self.cfg.n_shared_experts}")
