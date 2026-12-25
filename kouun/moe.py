"""DeepSeekMoE。

- shared expert 1 個 (常時有効) + fine-grained routed experts (SwiGLU)
- group-limited routing (sigmoid スコア + FP32 正規化、2 段選択)
- aux-loss-free 負荷分散 (FP32 router bias のオンライン更新)
  ※ DDP 学習時は各 rank の負荷統計 (expert ごとのトークン数) を all_reduce で合算してから
    全 rank で同じ bias 更新を行う (update_router_bias(sync_dist=True))
- 学習時 capacity factor=1.25 / 推論時はトークンドロップなし

v3 ボトルネック解体:
- 学習 / capacity モード: expert を 1 個ずつ Python ループで回さず、expert 昇順・重み降順に
  並べた割り当てを [E, cap, D] のパッド済みバッファへ scatter し、重みを [E, D, 2F] / [E, F, D] に
  pack して **batched bmm 1 回** で全 expert を実行する。全 expert がグラフに乗るので DDP の
  find_unused_parameters=False (未使用パラメータ無し) でも安全。
- eval (トークン落としなし): 同じ padded バッチを cap=1.5×平均で回し、溢れた割り当てだけ
  expert ループへフォールバック (通常は 0 件)。
- 生成 T=1 などの極少トークン (N*k <= 8): top_k 個の expert 重みだけ index_select して
  bmm で計算する超軽量パス (全 expert を回さない・ホスト同期なし)。
- 負荷統計 (counts) はデバイス上で計算し、毎 forward の CPU 転送 / 同期を廃止。

v4 Packed MoE:
- routed SwiGLU experts を nn.ModuleList ではなく packed パラメータ
  (gate_up [E, D, 2F] / down [E, F, D]) で直接保持 (PackedSwiGLUExperts)。
  毎 forward の torch.cat + torch.stack による pack コピーがゼロになる。
- state_dict は従来の experts.{i}.gate_proj.weight 形式と相互変換 (既存チェックポイント互換)。
"""
from __future__ import annotations

import copy
import math
from typing import TYPE_CHECKING, Optional

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from .components import SwiGLU, _is_compiling, autocast_disabled

if TYPE_CHECKING:  # pragma: no cover
    from .config import KouunConfig


def _world_size() -> int:
    if dist.is_available() and dist.is_initialized():
        return dist.get_world_size()
    return 1


def _current_autocast_dtype(device: torch.device) -> torch.dtype:
    """現在有効な autocast の計算 dtype (無効なら float32)。"""
    try:
        dev_type = device.type
        if torch.is_autocast_enabled(dev_type):
            return torch.get_autocast_dtype(dev_type)
    except Exception:  # noqa: BLE001
        pass
    return torch.float32


def _expert_compute_dtype(flat: torch.Tensor) -> torch.dtype:
    """expert bmm の計算 dtype。autocast 中はその dtype、無効時は入力の半精度 dtype に従う。"""
    ad = _current_autocast_dtype(flat.device)
    if ad != torch.float32:
        return ad
    if flat.dtype in (torch.float16, torch.bfloat16):
        return flat.dtype
    return torch.float32


def _device_bincount(idx: torch.Tensor, n: int) -> torch.Tensor:
    """idx (int) の出現回数をデバイス上で数える (CPU 転送なし)。

    v9: torch.compile トレース中は固定 shape の scatter_add_ を使う (bincount は出力 shape が
    データ依存で graph break になる)。eager では従来どおり bincount。
    """
    idx = idx.reshape(-1).to(torch.int64)
    if _is_compiling() or idx.device.type not in ("cpu", "cuda"):
        ones = torch.ones_like(idx, dtype=torch.int64)
        return torch.zeros(int(n), dtype=torch.int64, device=idx.device).scatter_add_(0, idx, ones)
    return torch.bincount(idx, minlength=n)[:n].to(torch.int64)


# v6.1: token 割り当て index [0,0,..,1,1,..] を (N,k,device) ごとにキャッシュして毎 forward の
# arange + repeat_interleave を省く (読み取り専用テンソル)。
_TOKEN_ARANGE_CACHE: dict = {}


def _token_arange(n_tokens: int, k: int, device: torch.device) -> torch.Tensor:
    if _is_compiling():
        # compile 中はグローバルキャッシュを触らない (定数はトレース時にそのまま焼き込まれる)
        return torch.arange(int(n_tokens), device=device, dtype=torch.int64).repeat_interleave(int(k))
    key = (int(n_tokens), int(k), str(device))
    cached = _TOKEN_ARANGE_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        # 推論 (inference_mode) 中に作っても学習の autograd で使える普通のテンソルにする
        with torch.inference_mode(False):
            out = torch.arange(int(n_tokens), device=device, dtype=torch.int64).repeat_interleave(int(k))
    except Exception:  # noqa: BLE001
        out = torch.arange(int(n_tokens), device=device, dtype=torch.int64).repeat_interleave(int(k))
    if len(_TOKEN_ARANGE_CACHE) > 64:
        _TOKEN_ARANGE_CACHE.clear()
    _TOKEN_ARANGE_CACHE[key] = out
    return out


def _group_sort(flat_e: torch.Tensor, flat_w: torch.Tensor, n_experts: int):
    """割り当て (expert, weight) を expert 昇順・重み降順に並べる。

    戻り値: (order, e_sorted, pos_in_group, counts)
      order: 並べ替え後の assignment index (flat_idx = token*k + slot)
      pos_in_group: 各 expert 内での 0 始まり順位 (重み降順)
    """
    M = flat_e.shape[0]
    order_w = torch.argsort(flat_w, descending=True, stable=True)
    order = order_w[torch.argsort(flat_e[order_w], stable=True)]
    e_sorted = flat_e[order]
    counts = _device_bincount(flat_e, n_experts)
    starts = torch.cumsum(counts, 0) - counts
    pos = torch.arange(M, device=flat_e.device) - starts[e_sorted]
    return order, e_sorted, pos, counts


class _PackedWeightView:
    """packed パラメータの 1 expert 分を nn.Linear.weight 風に見せる軽量ビュー。

    - ``.grad`` は packed パラメータ側の勾配スライスを返す (テスト・参照実装互換)。
    - それ以外の属性・演算はスライスした Tensor に委譲する。
    """

    __slots__ = ("_packed", "_expert", "_kind")

    def __init__(self, packed: "PackedSwiGLUExperts", expert: int, kind: str):
        self._packed = packed
        self._expert = int(expert)
        self._kind = kind

    def _slice(self) -> torch.Tensor:
        p = self._packed
        e = self._expert
        if self._kind == "gate":
            return p.gate_up[e, :, :p.ff_dim].t()
        if self._kind == "up":
            return p.gate_up[e, :, p.ff_dim:].t()
        return p.down[e].t()

    @property
    def grad(self):
        p = self._packed
        g = p.down.grad if self._kind == "down" else p.gate_up.grad
        if g is None:
            return None
        e = self._expert
        if self._kind == "gate":
            return g[e, :, :p.ff_dim].t()
        if self._kind == "up":
            return g[e, :, p.ff_dim:].t()
        return g[e].t()

    def __getattr__(self, name):
        return getattr(self._slice(), name)

    def __matmul__(self, other):
        return self._slice() @ other

    def __rmatmul__(self, other):
        return other @ self._slice()

    def __repr__(self):
        return f"PackedWeightView({self._kind}, expert={self._expert})"


class _PackedProjectionView:
    """gate_proj / up_proj / down_proj を nn.Linear 風に見せるビュー (重みは共有スライス)。"""

    __slots__ = ("_packed", "_expert", "_kind")

    def __init__(self, packed: "PackedSwiGLUExperts", expert: int, kind: str):
        self._packed = packed
        self._expert = int(expert)
        self._kind = kind

    @property
    def weight(self) -> _PackedWeightView:
        return _PackedWeightView(self._packed, self._expert, self._kind)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight
        return F.linear(x, w._slice())

    def __repr__(self):
        return f"PackedProjectionView({self._kind}, expert={self._expert})"


class _ExpertView:
    """1 個の expert を旧 SwiGLU 互換のインターフェース (``experts[e](x)`` 等) で見せるビュー。"""

    __slots__ = ("_packed", "_index")

    def __init__(self, packed: "PackedSwiGLUExperts", index: int):
        self._packed = packed
        self._index = int(index)

    @property
    def gate_proj(self) -> _PackedProjectionView:
        return _PackedProjectionView(self._packed, self._index, "gate")

    @property
    def up_proj(self) -> _PackedProjectionView:
        return _PackedProjectionView(self._packed, self._index, "up")

    @property
    def down_proj(self) -> _PackedProjectionView:
        return _PackedProjectionView(self._packed, self._index, "down")

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self._packed.expert_forward(self._index, x)

    def parameters(self):
        return iter((self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight))

    def named_parameters(self, prefix: str = ""):
        yield prefix + "gate_proj.weight", self.gate_proj.weight
        yield prefix + "up_proj.weight", self.up_proj.weight
        yield prefix + "down_proj.weight", self.down_proj.weight

    def state_dict(self):
        return {n: p._slice() for n, p in self.named_parameters()}


class PackedSwiGLUExperts(nn.Module):
    """n_experts 個の routed SwiGLU expert を **packed パラメータ** で直接保持する (v4)。

    形状:
      - ``gate_up`` : [E, D, 2F]  (前半 F 列が gate_proj.weight.T、後半 F 列が up_proj.weight.T)
      - ``down``    : [E, F, D]   (down_proj.weight.T)

    旧実装は毎 forward に ``torch.cat`` + ``torch.stack`` で重みを pack し直していたが、
    ここでは最初から packed なのでデータ並列の bmm 経路でコピーゼロ。

    state_dict 互換:
      - 保存時 (``_save_to_state_dict``) は従来の ``experts.{i}.gate_proj.weight`` /
        ``up_proj.weight`` / ``down_proj.weight`` 形式で書き出す。
      - 読み込み時はその旧形式を pre-hook で packed テンソルへ変換する
        (v2/v3 の既存チェックポイントをそのまま読み込める)。
    """

    def __init__(self, n_experts: int, d_model: int, ff_dim: int):
        super().__init__()
        self.n_experts = int(n_experts)
        self.d_model = int(d_model)
        self.ff_dim = int(ff_dim)
        self.gate_up = nn.Parameter(torch.empty(self.n_experts, self.d_model, 2 * self.ff_dim))
        self.down = nn.Parameter(torch.empty(self.n_experts, self.ff_dim, self.d_model))
        self.reset_parameters()
        self._register_load_state_dict_pre_hook(self._load_legacy_pre_hook)

    @torch.no_grad()
    def reset_parameters(self) -> None:
        # nn.Linear の既定初期化 (kaiming_uniform_, a=sqrt(5)) と同じ一様分布
        b_gu = 1.0 / math.sqrt(max(1, self.d_model))
        b_dn = 1.0 / math.sqrt(max(1, self.ff_dim))
        self.gate_up.uniform_(-b_gu, b_gu)
        self.down.uniform_(-b_dn, b_dn)

    def __len__(self) -> int:
        return self.n_experts

    def __iter__(self):
        for i in range(self.n_experts):
            yield _ExpertView(self, i)

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            return [_ExpertView(self, i) for i in range(*idx.indices(self.n_experts))]
        i = int(idx)
        if i < 0:
            i += self.n_experts
        if not 0 <= i < self.n_experts:
            raise IndexError(f"expert index out of range: {idx} (n_experts={self.n_experts})")
        return _ExpertView(self, i)

    def expert_forward(self, e: int, x: torch.Tensor) -> torch.Tensor:
        """1 expert 分の SwiGLU を packed 重みのスライス (ビュー・コピーなし) で計算する。"""
        e = int(e)
        h = x @ self.gate_up[e]                       # [n, D] @ [D, 2F] -> [n, 2F]
        g, u = h.split(self.ff_dim, dim=-1)
        return (F.silu(g) * u) @ self.down[e]         # [n, F] @ [F, D] -> [n, D]

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        gu = self.gate_up if keep_vars else self.gate_up.detach()
        dn = self.down if keep_vars else self.down.detach()
        F = self.ff_dim
        for i in range(self.n_experts):
            destination[prefix + f"{i}.gate_proj.weight"] = gu[i, :, :F].t()
            destination[prefix + f"{i}.up_proj.weight"] = gu[i, :, F:].t()
            destination[prefix + f"{i}.down_proj.weight"] = dn[i].t()

    def _load_legacy_pre_hook(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        """旧形式 (experts.{i}.gate/up/down_proj.weight) を packed テンソルへ変換してから読む。"""
        if (prefix + "0.gate_proj.weight") not in state_dict:
            return  # packed 形式 (gate_up / down) はそのまま super に任せる
        E, D, F = self.n_experts, self.d_model, self.ff_dim
        gu_list, dn_list = [], []
        try:
            for i in range(E):
                g = state_dict.pop(prefix + f"{i}.gate_proj.weight")
                u = state_dict.pop(prefix + f"{i}.up_proj.weight")
                d = state_dict.pop(prefix + f"{i}.down_proj.weight")
                if tuple(g.shape) != (F, D) or tuple(u.shape) != (F, D) or tuple(d.shape) != (D, F):
                    error_msgs.append(
                        f"PackedSwiGLUExperts: 旧形式の expert {i} の形状が config と一致しません "
                        f"(gate={tuple(g.shape)}, up={tuple(u.shape)}, down={tuple(d.shape)}, "
                        f"expected gate/up=({F}, {D}), down=({D}, {F}))")
                    return
                gu_list.append(torch.cat([g.t(), u.t()], dim=1))
                dn_list.append(d.t())
        except KeyError as e:  # noqa: PERF203
            error_msgs.append(f"PackedSwiGLUExperts: 旧形式の state_dict が不完全です ({e})")
            return
        state_dict[prefix + "gate_up"] = torch.stack(gu_list, dim=0).contiguous()
        state_dict[prefix + "down"] = torch.stack(dn_list, dim=0).contiguous()

    def extra_repr(self) -> str:
        return f"n_experts={self.n_experts}, d_model={self.d_model}, ff={self.ff_dim} (packed)"


def _padded_buffers(flat: torch.Tensor, topk_idx: torch.Tensor, topk_weight: torch.Tensor,
                    n_experts: int, top_k: int, cap: int):
    """割り当てを [E*cap] のパッド済みバッファ (token id / weight) に詰める。

    各 expert は重み降順で上位 cap 件だけ残す (capacity 超過分はドロップ)。

    v9: boolean mask のデータ依存 index (`order[keep]` → nonzero) を廃止し、破棄行は
    ダミーの末尾スロット (index = E*cap) に scatter してから切り落とす。形状が常に静的で
    torch.compile の graph break ゼロ (結果は従来と同一)。
    """
    N = flat.shape[0]
    k = top_k
    flat_e = topk_idx.reshape(-1)
    flat_w = topk_weight.reshape(-1).float()
    tok_ids = _token_arange(N, k, flat.device)
    order, e_sorted, pos, counts = _group_sort(flat_e, flat_w, n_experts)
    keep = pos < cap
    slot = e_sorted * cap + pos
    dump = torch.full_like(slot, int(n_experts * cap))
    slot_safe = torch.where(keep, slot, dump)
    tok_ord = tok_ids[order]
    w_ord = flat_w[order]
    total = int(n_experts * cap)
    buf_tok = torch.zeros(total + 1, dtype=torch.int64, device=flat.device)
    buf_tok = buf_tok.scatter_(0, slot_safe, torch.where(keep, tok_ord, torch.zeros_like(tok_ord)))
    buf_w = torch.zeros(total + 1, dtype=torch.float32, device=flat.device)
    buf_w = buf_w.scatter_(0, slot_safe, torch.where(keep, w_ord, torch.zeros_like(w_ord)))
    return buf_tok[:total], buf_w[:total], keep, order, e_sorted, pos, flat_w, counts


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

    def scores(self, x: torch.Tensor) -> torch.Tensor:
        """全 expert の sigmoid スコア [N, E] FP32 (bias なし・v6 Momentum Router 用)。"""
        with autocast_disabled(x.device):
            xf = x if x.dtype == torch.float32 else x.float()
            logits = F.linear(xf, self.weight)                       # [N, E] FP32
            return torch.sigmoid(logits)                             # [N, E] FP32

    def select_from_scores(self, scores: torch.Tensor, k: Optional[int] = None):
        """スコア行列 [N, E] から group-limited top-k を選ぶ (bias は選択のみに使用)。"""
        top_k = self.top_k if k is None else int(k)
        with autocast_disabled(scores.device):
            N = scores.shape[0]
            scores_for_choice = scores + self.e_score_correction_bias
            g = scores_for_choice.view(N, self.n_groups, self.group_size)
            group_scores = g.topk(2, dim=-1).values.sum(dim=-1)      # [N, G]
            group_idx = group_scores.topk(self.top_k_groups, dim=-1).indices  # [N, Kg]
            group_mask = torch.zeros(N, self.n_groups, dtype=torch.bool, device=scores.device)
            group_mask.scatter_(1, group_idx, True)
            expert_mask = group_mask.unsqueeze(-1).expand(N, self.n_groups, self.group_size).reshape(N, self.n_routed)

            masked = scores_for_choice.masked_fill(~expert_mask, float("-inf"))
            topk_idx = masked.topk(top_k, dim=-1).indices        # [N, k]
            topk_weight = scores.gather(1, topk_idx)                 # 元の sigmoid スコア (bias なし)

            if top_k > 1 and self.norm_topk_prob:
                topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)
            topk_weight = topk_weight * self.scaling
        return topk_idx, topk_weight

    def forward(self, x: torch.Tensor, k: Optional[int] = None):
        """x: [N, D] (任意の先頭次元で flatten 済み)。

        - softmax モード: (topk_idx [N,k] int64, topk_weight [N,k] fp32)
        - relu モード (ReMoE): 密ゲート行列 gate [N, E] fp32（0 の専門家は計算スキップ）
        k を渡すと選択数を top_k の代わりに k にする（Compute Controller 用）。
        """
        if self.router_mode == "relu":
            return self.forward_relu(x)
        scores = self.scores(x)
        return self.select_from_scores(scores, k=k)

    def forward_relu(self, x: torch.Tensor) -> torch.Tensor:
        """ReMoE: ReLU ゲート。負のスコアは 0 になり、そのトークンは専門家を呼ばない。

        gate[n, e] = relu(x_n W_e^T + bias_e)  (bias は aux-loss-free 補正)
        0 個〜複数個の専門家が動的に選ばれる（top-k 固定なし）。
        """
        with autocast_disabled(x.device):
            xf = x if x.dtype == torch.float32 else x.float()
            logits = F.linear(xf, self.weight)                       # [N, E]
            scores = torch.relu(logits)
            scores_for_choice = scores + self.e_score_correction_bias
            gate = torch.relu(scores_for_choice)
            if self.scaling != 1.0:
                gate = gate * self.scaling
        return gate

    def _counts_from_topk(self, topk_idx: torch.Tensor) -> torch.Tensor:
        # v3: CPU へ転送せずデバイス上で数える (毎 forward の同期を廃止)
        return _device_bincount(topk_idx.detach(), self.n_routed).to(
            device=self.e_score_correction_bias.device, dtype=torch.float32
        )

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
        * ``sparse``   : 学習時は capacity factor (1.25) で容量を制限（超過分はドロップ）、
                         eval 時はトークンドロップなし。
        * ``capacity`` : 固定 shape padded dispatch。全 expert に一律 [capacity, D] を渡すので
                         TPU / torch.compile 向けに shape が静的。capacity は
                         ceil(capacity_factor * N * top_k / n_routed)（train / eval 共通）。
    - forward 中に最後の topk_idx を記録し、update_router_bias() でオンライン更新する。
    """

    #: eval 時の padded バッチ容量 (平均割り当ての何倍か)。超過分だけ expert ループへ戻す。
    EVAL_CAP_FACTOR = 1.25
    #: この割り当て数 (N*k) 以下は decode 専用の top_k gather パスを使う
    DECODE_MAX_ASSIGN = 8

    def __init__(self, cfg: "KouunConfig"):
        super().__init__()
        self.cfg = cfg
        self.n_routed = cfg.n_routed_experts
        self.top_k = cfg.top_k
        self.capacity_factor = cfg.capacity_factor
        self.moe_mode = getattr(cfg, "moe_mode", "sparse")
        self.router = MoERouter(cfg)
        # v4: routed experts は packed パラメータ (gate_up [E,D,2F] / down [E,F,D]) を直接保持。
        # 毎 forward の torch.stack / torch.cat による pack コピーが無くなる。
        self.experts = PackedSwiGLUExperts(self.n_routed, cfg.d_model, cfg.expert_ff)
        self.shared_experts = SwiGLU(cfg.d_model, cfg.expert_ff * cfg.n_shared_experts)
        self.controller = ComputeController(cfg) if getattr(cfg, "compute_controller", False) else None
        self.dynamic_topk = bool(getattr(cfg, "moe_dynamic_topk", False))
        self.router_momentum = float(getattr(cfg, "moe_router_momentum", 0.0) or 0.0)
        self.dynamic_easy_thr = float(getattr(cfg, "moe_dynamic_topk_easy_thr", 0.85))
        self.dynamic_hard_thr = float(getattr(cfg, "moe_dynamic_topk_hard_thr", 0.62))
        self.last_dynamic_stats: Optional[dict] = None
        self.last_topk_idx: Optional[torch.Tensor] = None
        self.last_load_counts: Optional[torch.Tensor] = None
        self.last_synced_load_counts: Optional[torch.Tensor] = None

    def _capacity_for(self, n_tokens: int) -> int:
        cf = self.capacity_factor if self.capacity_factor is not None else 1.25
        return max(1, int(math.ceil(cf * n_tokens * self.top_k / self.n_routed)))

    # ------------------------------------------------------------ packed experts
    def _packed_weights(self, dtype: torch.dtype):
        """bmm 用の packed 重み (gate_up [E, D, 2F], down [E, F, D]) を返す。

        v4: パラメータをそのまま使うのでコピーゼロ。autocast 中は bmm 側の自動キャストに任せ、
        autocast 外で dtype がパラメータと違うとき (fp16 推論など) だけキャストする。
        """
        gu = self.experts.gate_up
        dn = self.experts.down
        if gu.dtype != dtype and _current_autocast_dtype(gu.device) == torch.float32:
            gu = gu.to(dtype)
            dn = dn.to(dtype)
        return gu, dn

    def _padded_dense(self, flat: torch.Tensor, buf_tok: torch.Tensor, buf_w: torch.Tensor,
                      cap: int, dtype: torch.dtype) -> torch.Tensor:
        """[E*cap, D] を batched bmm で一括実行し、重み付き出力 [E*cap, D] を返す。"""
        E = self.n_routed
        D = flat.shape[-1]
        gx = flat.index_select(0, buf_tok).view(E, cap, D)     # [E, cap, D]
        gate_up, down = self._packed_weights(dtype)            # packed パラメータを直接使用 (コピーなし)
        h = torch.bmm(gx, gate_up)                             # [E, cap, 2F]
        g, u = h.chunk(2, dim=-1)
        y = torch.bmm(F.silu(g) * u, down)                     # [E, cap, D]
        y = y * buf_w.view(E, cap, 1).to(y.dtype)
        return y.reshape(E * cap, D)

    # ------------------------------------------------------------------ dispatch
    def _dispatch_padded(self, flat: torch.Tensor, out: torch.Tensor,
                         topk_idx: torch.Tensor, topk_weight: torch.Tensor,
                         capacity: int) -> torch.Tensor:
        """batched padded dispatch (学習 / capacity モード)。capacity 超過分はドロップ。"""
        N, D = flat.shape
        E, k = self.n_routed, self.top_k
        dtype = out.dtype
        cap = max(1, min(int(capacity), N * k))
        buf_tok, buf_w, *_ = _padded_buffers(flat, topk_idx, topk_weight, E, k, cap)
        y = self._padded_dense(flat, buf_tok, buf_w, cap, _expert_compute_dtype(flat))
        return out.index_add(0, buf_tok, y.to(dtype))

    def _dispatch_decode(self, flat: torch.Tensor, out: torch.Tensor,
                         topk_idx: torch.Tensor, topk_weight: torch.Tensor,
                         use_cpu_path: Optional[bool] = None) -> torch.Tensor:
        """生成 (T=1 等) 専用: top_k 個の expert だけを実行する (全 expert は回さない)。

        - CPU: 選ばれた expert を直接呼ぶ (重みコピーゼロ。tolist() はホスト値なので同期なし)
        - アクセラレータ: top_k 個の expert 重みだけ index_select して bmm (デバイス同期ゼロ)
        """
        N, D = flat.shape
        k = self.top_k
        dtype = out.dtype
        if use_cpu_path is None:
            # v6.1: CPU でも top-k gather bmm 経路の方が速い (実測 74us → 60us/層)。
            # 旧 Python ループは use_cpu_path=True を明示したときだけ使う。
            use_cpu_path = False
        if use_cpu_path:
            idx_list = topk_idx.reshape(-1).tolist()
            w_all = topk_weight.reshape(-1)
            tok = _token_arange(N, k, flat.device).tolist()
            for j, e in enumerate(idx_list):
                tj = int(tok[j])
                y = self.experts.expert_forward(int(e), flat[tj:tj + 1])
                out = out.index_add(0, torch.tensor([tj], dtype=torch.int64), (y * w_all[j].to(y.dtype)).to(dtype))
            return out
        idx = topk_idx.reshape(-1)                                  # [M]
        tok = _token_arange(N, k, flat.device)
        x_sel = flat.index_select(0, tok).unsqueeze(1)              # [M, 1, D]
        gate_up, down = self._packed_weights(_expert_compute_dtype(flat))
        h = torch.bmm(x_sel, gate_up.index_select(0, idx))          # [M, 1, 2F]
        g, u = h.chunk(2, dim=-1)
        y = torch.bmm(F.silu(g) * u, down.index_select(0, idx)).squeeze(1)   # [M, D]
        w = topk_weight.reshape(-1, 1).to(y.dtype)
        return out.index_add(0, tok, (y * w).to(dtype))

    def _contrib_from_order(self, flat: torch.Tensor, order: torch.Tensor,
                            counts_list, w_s: torch.Tensor,
                            base: Optional[torch.Tensor] = None) -> torch.Tensor:
        """expert 昇順に並んだ assignment (order) を expert ごとに実行して加算する。

        base を渡すとそこに index_add で積む (shared expert 出力に直接足す)。
        """
        N, D = flat.shape
        k = self.top_k
        acc = flat.new_zeros(N, D) if base is None else base
        off = 0
        for e, c in enumerate(counts_list):
            c = int(c)
            if c == 0:
                continue
            tok_e = order[off:off + c] // k
            y = self.experts.expert_forward(e, flat.index_select(0, tok_e))
            w_e = w_s[off:off + c].unsqueeze(-1).to(y.dtype)
            acc = acc.index_add(0, tok_e, (y * w_e).to(acc.dtype))
            off += c
        return acc

    def _dispatch_exact(self, flat: torch.Tensor, out: torch.Tensor,
                        topk_idx: torch.Tensor, topk_weight: torch.Tensor,
                        capacity: Optional[int] = None) -> torch.Tensor:
        """トークン落としなし / CPU 向けの正確な dispatch。

        capacity を渡すと expert ごとに重み降順で上位 capacity 件だけ残す (従来の容量ドロップと同義)。
        余分なパッド行を作らないので CPU では padded バッチより速い。学習時 (grad 有効) は
        全 expert パラメータをグラフに繋ぐためのゼロ寄与ダミーを足す (DDP find_unused=False 用)。
        """
        N, D = flat.shape
        E, k = self.n_routed, self.top_k
        M = N * k
        flat_e = topk_idx.reshape(-1)
        flat_w = topk_weight.reshape(-1).float()
        order, e_sorted, pos, counts = _group_sort(flat_e, flat_w, E)
        if capacity is not None:
            keep = pos < int(capacity)
            order_k = order[keep]
            w_k = flat_w[order_k]
            counts_list = _device_bincount(e_sorted[keep], E).tolist()
        else:
            order_k = order
            w_k = flat_w[order]
            counts_list = counts.tolist()
        delta = self._contrib_from_order(flat, order_k, counts_list, w_k, base=out)
        out = delta
        if (torch.is_grad_enabled() and self.training and dist.is_available()
                and dist.is_initialized() and dist.get_world_size() > 1):
            # 分散学習 (DDP find_unused_parameters=False) では未使用 expert の param.grad を
            # None ではなく 0 テンソルにする必要がある。重み sum のゼロ倍なら backward は
            # expand ビューだけで済み安い (要素 1 個の slice は密な zero 勾配を作って重い)。
            terms = [p.sum() for p in self.experts.parameters()]
            out = out + torch.stack(terms).sum() * 0.0
        return out

    def _dispatch_eval(self, flat: torch.Tensor, out: torch.Tensor,
                       topk_idx: torch.Tensor, topk_weight: torch.Tensor) -> torch.Tensor:
        """アクセラレータの eval dispatch: padded バッチ + 溢れた割り当てだけ expert ループ (落としなし)。"""
        N = flat.shape[0]
        E, k = self.n_routed, self.top_k
        M = N * k
        dtype = out.dtype
        if flat.device.type == "cpu":
            return self._dispatch_exact(flat, out, topk_idx, topk_weight, capacity=None)
        cap = max(1, int(math.ceil(self.EVAL_CAP_FACTOR * M / E)))
        buf_tok, buf_w, keep, order, e_sorted, pos, flat_w, _ = _padded_buffers(
            flat, topk_idx, topk_weight, E, k, cap)
        y = self._padded_dense(flat, buf_tok, buf_w, cap, _expert_compute_dtype(flat))
        out = out.index_add(0, buf_tok, y.to(dtype))
        if not bool(keep.all().item()):
            ov_mask = ~keep
            ov_order = order[ov_mask]
            ov_w = flat_w[ov_order]
            ov_counts = _device_bincount(e_sorted[ov_mask], E).tolist()
            out = out + self._contrib_from_order(flat, ov_order, ov_counts, ov_w)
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
            y = self.experts.expert_forward(e, flat[token_idx])
            out = out.index_add(0, token_idx, (y * weights.unsqueeze(-1)).to(dtype))
        return out

    def _dispatch_budget(self, flat: torch.Tensor, topk_idx: torch.Tensor,
                         topk_weight: torch.Tensor, keep: torch.Tensor):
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
        order = torch.argsort(sel_exp, stable=True)
        se = sel_exp[order]
        st = sel_tok[order]
        sw = sel_w[order]
        counts = _device_bincount(se, E).tolist()
        off = 0
        for e in range(E):
            c = int(counts[e])
            if c == 0:
                continue
            tok = st[off:off + c]
            w = sw[off:off + c].to(dtype)
            off += c
            y = self.experts.expert_forward(e, flat[tok])
            out = out.index_add(0, tok, (y * w.unsqueeze(-1)).to(dtype))
        return out, sel_exp

    # ------------------------------------------------------ v6 routing helpers
    def _route(self, flat: torch.Tensor, B: int, T: int, doc_ids: Optional[torch.Tensor] = None,
               k: Optional[int] = None):
        """v6 ⑤ Momentum Router 込みの routing。T==1 (decode) や momentum=0 は通常経路。"""
        if self.router_momentum > 0.0 and T > 1:
            scores = self.router.scores(flat).view(B, T, self.n_routed)
            prev = torch.zeros_like(scores)
            prev[:, 1:, :] = scores[:, :-1, :].detach()
            if doc_ids is not None:
                same = torch.ones_like(doc_ids, dtype=torch.bool)
                same[:, 1:] = doc_ids[:, 1:] == doc_ids[:, :-1]
                prev = prev * same.unsqueeze(-1).to(prev.dtype)
            m = self.router_momentum
            mixed = (1.0 - m) * scores + m * prev
            return self.router.select_from_scores(mixed.reshape(B * T, self.n_routed), k=k)
        return self.router(flat, k=k)

    def _forward_dynamic_topk(self, x: torch.Tensor, flat: torch.Tensor, B: int, T: int, D: int,
                              doc_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        """v6 ③ Token-Difficulty Dynamic Top-K。

        - 簡単トークン (top-1 重み >= easy_thr): 0 expert（shared expert のみ）
        - 通常トークン (hard_thr < w < easy_thr): top-1 expert
        - 難しいトークン (w <= hard_thr): top-2 expert
        しきい値ゲートは sigmoid で微分可能にして router へ勾配を流す。
        """
        N = flat.shape[0]
        k_max = 2 if self.top_k >= 2 else self.top_k
        topk_idx, topk_weight = self._route(flat, B, T, doc_ids=doc_ids, k=k_max)
        w0 = topk_weight[:, 0]
        conf = w0.detach().float()
        easy = conf >= self.dynamic_easy_thr
        hard = conf <= self.dynamic_hard_thr
        normal = ~(easy | hard)
        tau = 20.0
        g_easy = torch.sigmoid((conf - self.dynamic_easy_thr) * tau)
        g_hard = torch.sigmoid((self.dynamic_hard_thr - conf) * tau)
        g_normal = (1.0 - g_easy) * (1.0 - g_hard)
        scale = float(self.router.scaling)
        w0_eff = topk_weight[:, 0] * g_hard.to(topk_weight.dtype) + scale * g_normal.to(topk_weight.dtype)
        if k_max >= 2:
            w1_eff = topk_weight[:, 1] * g_hard.to(topk_weight.dtype)
        else:
            w1_eff = torch.zeros_like(w0_eff)
        keep0 = ~easy
        keep1 = hard & (k_max >= 2)
        tok0 = torch.nonzero(keep0, as_tuple=False).squeeze(-1)
        tok1 = torch.nonzero(keep1, as_tuple=False).squeeze(-1)
        sel_tok = torch.cat([tok0, tok1], dim=0)
        sel_exp = torch.cat([topk_idx[tok0, 0], topk_idx[tok1, 1]], dim=0) if tok1.numel() > 0 \
            else topk_idx[tok0, 0]
        sel_w = torch.cat([w0_eff[tok0], w1_eff[tok1]], dim=0) if tok1.numel() > 0 else w0_eff[tok0]
        out = self.shared_experts(flat)
        if sel_tok.numel() > 0:
            if self.training and self.capacity_factor is not None:
                routed = self._dynamic_dispatch_padded(flat, sel_tok, sel_exp, sel_w.float(), N, D)
            else:
                routed = self._dynamic_dispatch_assign(flat, sel_tok, sel_exp, sel_w.float(), N, D)
            out = out + routed
        if self.training:
            self.last_topk_idx = None
            if sel_tok.numel() > 0:
                self.last_load_counts = _device_bincount(sel_exp.detach(), self.n_routed).to(torch.float32)
            else:
                self.last_load_counts = torch.zeros(self.n_routed, dtype=torch.float32, device=flat.device)
            with torch.no_grad():
                self.last_dynamic_stats = {
                    "easy_frac": easy.float().mean(),
                    "normal_frac": normal.float().mean(),
                    "hard_frac": hard.float().mean(),
                    "active_experts_per_token": (keep0.float() + keep1.float()).mean(),
                }
        return out.reshape(B, T, D).to(x.dtype)

    def _dynamic_dispatch_padded(self, flat: torch.Tensor, sel_tok: torch.Tensor,
                                 sel_exp: torch.Tensor, sel_w: torch.Tensor,
                                 N: int, D: int) -> torch.Tensor:
        """難易度選択済みの割り当てを [E, cap] の padded バッチで一括実行 (全 expert がグラフに乗る)。"""
        E = self.n_routed
        cap = max(1, min(self._capacity_for(N), int(sel_tok.numel())))
        order, e_sorted, pos, _counts = _group_sort(sel_exp, sel_w, E)
        keep = pos < cap
        slot = e_sorted[keep] * cap + pos[keep]
        buf_tok = torch.zeros(E * cap, dtype=torch.int64, device=flat.device)
        buf_tok.scatter_(0, slot, sel_tok[keep])
        buf_w = torch.zeros(E * cap, dtype=torch.float32, device=flat.device)
        buf_w.scatter_(0, slot, sel_w[keep].float())
        y = self._padded_dense(flat, buf_tok, buf_w, cap, _expert_compute_dtype(flat))
        return flat.new_zeros(N, D).index_add(0, buf_tok, y.to(flat.dtype))

    def _dynamic_dispatch_assign(self, flat: torch.Tensor, sel_tok: torch.Tensor,
                                 sel_exp: torch.Tensor, sel_w: torch.Tensor,
                                 N: int, D: int) -> torch.Tensor:
        """eval / capacity 無し用: 選択された expert だけを gather bmm で実行 (落としなし)。"""
        dtype = _expert_compute_dtype(flat)
        gate_up, down = self._packed_weights(dtype)
        x_sel = flat.index_select(0, sel_tok).unsqueeze(1)
        h = torch.bmm(x_sel, gate_up.index_select(0, sel_exp))
        g, u = h.chunk(2, dim=-1)
        y = torch.bmm(F.silu(g) * u, down.index_select(0, sel_exp)).squeeze(1)
        w = sel_w.to(y.dtype).unsqueeze(-1)
        return flat.new_zeros(N, D).index_add(0, sel_tok, (y * w).to(flat.dtype))

    def forward(self, x: torch.Tensor, use_capacity: Optional[bool] = None,
                moe_mode: Optional[str] = None,
                doc_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, D = x.shape
        N = B * T
        flat = x.reshape(N, D)

        if self.dynamic_topk and getattr(self.router, "router_mode", "softmax") != "relu" \
                and self.controller is None:
            return self._forward_dynamic_topk(x, flat, B, T, D, doc_ids=doc_ids)

        if getattr(self.router, "router_mode", "softmax") == "relu":
            gate = self.router(flat)                        # [N, E] dense
            out = self._dispatch_relu(flat, gate)
            if self.training:
                self.last_topk_idx = None
                counts = gate.detach().gt(0).sum(dim=0).to(dtype=torch.float32)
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
                counts = _device_bincount(sel_exp.detach(), self.n_routed).to(torch.float32)
                self.last_load_counts = counts.detach()
                with torch.no_grad():
                    # 統計はデバイス上のテンソルのまま (同期なし)。表示時に .item()/tolist()。
                    b = budget.detach()
                    self.controller.last_stats = {
                        "budget_mean": b.float().mean(),
                        "budget_hist": _device_bincount(b, k_max + 1).to(torch.float32),
                        "score_mean": score.detach().float().mean(),
                        "kept_ratio": keep.float().mean(),
                    }
            return out.reshape(B, T, D).to(x.dtype)

        topk_idx, topk_weight = self._route(flat, B, T, doc_ids=doc_ids)  # [N,k] int64, [N,k] fp32
        out = self.shared_experts(flat)                    # shared expert は常時有効
        mode = moe_mode or self.moe_mode
        if mode not in ("sparse", "capacity"):
            raise ValueError(f"unknown moe_mode: {mode!r} (sparse | capacity)")
        if use_capacity is None:
            use_capacity = self.training
        if mode == "capacity":
            capacity = self._capacity_for(N)
        else:   # sparse
            capacity = (self._capacity_for(N)
                        if (use_capacity and self.capacity_factor is not None) else None)
        on_cpu = flat.device.type == "cpu" and not _is_compiling()
        if (not self.training) and capacity is None and N * self.top_k <= self.DECODE_MAX_ASSIGN:
            # 生成 (T=1 等): 選ばれた top_k 個の expert だけ実行
            out = self._dispatch_decode(flat, out, topk_idx, topk_weight)
        elif capacity is not None:
            # 学習 / capacity モード: capacity 超過分はドロップ
            if on_cpu:
                out = self._dispatch_exact(flat, out, topk_idx, topk_weight, capacity=capacity)
            else:
                out = self._dispatch_padded(flat, out, topk_idx, topk_weight, capacity)
        else:
            # トークン落としなしの eval
            if on_cpu:
                out = self._dispatch_exact(flat, out, topk_idx, topk_weight, capacity=None)
            else:
                out = self._dispatch_eval(flat, out, topk_idx, topk_weight)

        if self.training:
            self.last_topk_idx = topk_idx.detach()
            with torch.no_grad():
                self.last_load_counts = self.router._counts_from_topk(topk_idx).detach()

        return out.reshape(B, T, D).to(x.dtype)

    # ------------------------------------------------------------ v7 speed path
    @staticmethod
    def _acc(ctx: dict, key: str, value: torch.Tensor) -> None:
        acc = ctx.setdefault("acc", {})
        v = value.detach().float().sum()
        acc[key] = acc[key] + v if key in acc else v

    def forward_speed(self, x: torch.Tensor, ctx: dict) -> torch.Tensor:
        """v7 推論専用の軽量ルーティング経路（Cross-Layer Router Reuse + Dynamic Top-K k=0/1/2）。

        - Cross-Layer Router Reuse: 直前層の routing 入力 (norm2(x)) と現在の入力のコサイン類似度が
          ``speed.router_reuse_cos`` 以上なら、前層の routing 候補・重みをそのまま再利用し、
          router のスコア計算と top-k 選択を省く。
        - Dynamic Top-K (推論時): 正規化 top-1 重みが ``k0_conf_thr`` 以上なら routed expert を
          k=0（shared expert のみ）でスキップ、``k1_conf_thr`` 以上なら k=1、それ以外は k=2。
        - ルーティング候補を保存するので、層をまたいで同じトークンの再利用ができる。

        学習経路 (``forward``) とは分離されており、既定では一切呼ばれない。
        """
        B, T, D = x.shape
        N = B * T
        flat = x.reshape(N, D)
        speed = ctx["speed"]
        reuse_cos = speed.router_reuse_cos
        dynk = bool(getattr(speed, "infer_dynamic_k", False))
        k_max = 2 if self.top_k >= 2 else self.top_k

        cur_dir = None
        reuse_mask = None
        if reuse_cos is not None:
            cur_dir = F.normalize(flat.float(), dim=-1, eps=1e-6)
            prev_dir = ctx.get("prev_dir")
            if prev_dir is not None and prev_dir.shape == cur_dir.shape:
                cos = (cur_dir * prev_dir).sum(dim=-1)
                mask = cos >= float(reuse_cos)
                if bool(mask.any()):
                    reuse_mask = mask

        idx_full = torch.zeros(N, k_max, dtype=torch.long, device=flat.device)
        w_full = torch.zeros(N, k_max, dtype=torch.float32, device=flat.device)
        have_route = torch.zeros(N, dtype=torch.bool, device=flat.device)
        if reuse_mask is not None and ctx.get("prev_idx") is not None:
            pi = ctx["prev_idx"].to(idx_full.device)
            pw = ctx["prev_w"].to(w_full.device)
            idx_full[reuse_mask] = pi[reuse_mask][:, :k_max]
            w_full[reuse_mask] = pw[reuse_mask][:, :k_max]
            have_route = have_route | reuse_mask
            self._acc(ctx, "router_reused", reuse_mask.float())
        need = ~have_route
        if bool(need.any()):
            rows = torch.nonzero(need, as_tuple=False).squeeze(-1)
            sub = flat.index_select(0, rows)
            scores = self.router.scores(sub)                       # 再利用分はスコア計算を省く
            si, sw = self.router.select_from_scores(scores, k=k_max)
            idx_full[rows] = si
            w_full[rows] = sw.float()

        # ---- Dynamic Top-K (k=0/1/2): 確信度の高いトークンは routed expert を間引く ----
        keep_slots = torch.ones(N, k_max, dtype=torch.bool, device=flat.device)
        if dynk:
            conf = w_full[:, 0]
            k0 = conf >= float(speed.k0_conf_thr)
            k1 = (~k0) & (conf >= float(speed.k1_conf_thr))
            k2 = ~(k0 | k1)
            keep_slots.zero_()
            keep_slots[:, 0] = ~k0
            if k_max >= 2:
                # slot 1 は top_k>=2 のときだけ。k=2 トークンは 2 スロットとも使う。
                keep_slots[:, 1] = k2
            self._acc(ctx, "k_zero", k0.float())
            self._acc(ctx, "k_one", (k1 & (k_max == 1)).float() + (k1 & (k_max >= 2)).float())
            self._acc(ctx, "k_two", (k2 & (k_max >= 2)).float())

        out = self.shared_experts(flat)
        if k_max >= 2:
            tok_ids = torch.arange(N, device=flat.device).unsqueeze(1).expand(N, k_max)
        else:
            tok_ids = torch.arange(N, device=flat.device).unsqueeze(1)
        valid = keep_slots.clone()
        if k_max >= 2:
            valid[:, 1] = valid[:, 1] & keep_slots[:, 0]   # slot0 が無効なら slot1 も無効 (k=0)
        sel_tok = tok_ids[valid]
        if sel_tok.numel() > 0:
            sel_exp = idx_full[valid]
            sel_w = w_full[valid]
            if flat.device.type == "cpu":
                # CPU: expert ごとにまとめて実行 (N が大きくても gather bmm より速い)
                order, _e_sorted, _pos, counts = _group_sort(sel_exp, sel_w, self.n_routed)
                counts_list = counts.tolist()
                routed_acc = flat.new_zeros(N, D).to(flat.dtype)
                off = 0
                for e, c in enumerate(counts_list):
                    c = int(c)
                    if c == 0:
                        continue
                    a_idx = order[off:off + c]
                    tok_e = sel_tok[a_idx]
                    y = self.experts.expert_forward(e, flat.index_select(0, tok_e))
                    w_e = sel_w[a_idx].to(y.dtype).unsqueeze(-1)
                    routed_acc = routed_acc.index_add(0, tok_e, (y * w_e).to(routed_acc.dtype))
                    off += c
                routed = routed_acc
            else:
                routed = self._dynamic_dispatch_assign(flat, sel_tok, sel_exp, sel_w, N, D)
            out = out + routed

        # 次層用の routing 文脈を保存
        if cur_dir is not None:
            ctx["prev_dir"] = cur_dir.detach()
        ctx["prev_idx"] = idx_full.detach()
        ctx["prev_w"] = w_full.detach()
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

    v3: Python ループを廃止し、学習時は [E, cap, D] の padded バッチを bmm 1 回で処理。
        eval / 生成時は割り当てごとに A/B を gather する bmm パス (ループゼロ・同期ゼロ)。
    """

    EVAL_CAP_FACTOR = 1.5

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

    def _capacity_for(self, n_tokens: int) -> int:
        cf = self.capacity_factor if self.capacity_factor is not None else 1.25
        return max(1, int(math.ceil(cf * n_tokens * self.top_k / self.n_routed)))

    def _lora_cast(self, w: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """autocast 中は bmm 側に任せて余分なキャストコピーを作らない。"""
        if w.dtype != dtype and _current_autocast_dtype(w.device) == torch.float32:
            return w.to(dtype)
        return w

    def _lora_padded(self, flat: torch.Tensor, buf_tok: torch.Tensor, buf_w: torch.Tensor,
                     cap: int, dtype: torch.dtype) -> torch.Tensor:
        E = self.n_routed
        D = flat.shape[-1]
        gx = flat.index_select(0, buf_tok).view(E, cap, D)          # [E, cap, D]
        a = self._lora_cast(self.lora_A, dtype)
        b = self._lora_cast(self.lora_B, dtype)
        proj = torch.bmm(gx, a)                                      # [E, cap, r]
        y = torch.bmm(proj, b)                                       # [E, cap, D]
        y = y * buf_w.view(E, cap, 1).to(y.dtype)
        return y.reshape(E * cap, D)

    def _lora_assignment(self, flat: torch.Tensor, out: torch.Tensor,
                         topk_idx: torch.Tensor, topk_weight: torch.Tensor) -> torch.Tensor:
        """割り当て (N*k) ごとに A/B を gather して bmm。Python ループ・同期なし。"""
        N, D = flat.shape
        k = self.top_k
        dtype = out.dtype
        idx = topk_idx.reshape(-1)                                   # [M]
        tok = _token_arange(N, k, flat.device)
        x_sel = flat.index_select(0, tok).unsqueeze(1)               # [M, 1, D]
        dt = _expert_compute_dtype(flat)
        a_param = self._lora_cast(self.lora_A, dt)
        b_param = self._lora_cast(self.lora_B, dt)
        a_sel = a_param.index_select(0, idx)                         # [M, D, r]
        b_sel = b_param.index_select(0, idx)                         # [M, r, D]
        h = torch.bmm(x_sel, a_sel)                                  # [M, 1, r]
        y = torch.bmm(h, b_sel).squeeze(1)                           # [M, D]
        w = topk_weight.reshape(-1, 1).to(y.dtype)
        return out.index_add(0, tok, (y * w).to(dtype))

    def _lora_padded_dispatch(self, flat: torch.Tensor, out: torch.Tensor,
                              topk_idx: torch.Tensor, topk_weight: torch.Tensor,
                              capacity: int) -> torch.Tensor:
        N = flat.shape[0]
        E, k = self.n_routed, self.top_k
        dtype = out.dtype
        cap = max(1, min(int(capacity), N * k))
        buf_tok, buf_w, *_ = _padded_buffers(flat, topk_idx, topk_weight, E, k, cap)
        y = self._lora_padded(flat, buf_tok, buf_w, cap, _expert_compute_dtype(flat))
        return out.index_add(0, buf_tok, y.to(dtype))

    def _lora_eval(self, flat: torch.Tensor, out: torch.Tensor,
                   topk_idx: torch.Tensor, topk_weight: torch.Tensor) -> torch.Tensor:
        """eval dispatch: 少トークンは assignment gather、それ以上は padded バッチ + 溢れフォールバック。"""
        N, D = flat.shape
        E, k = self.n_routed, self.top_k
        M = N * k
        dtype = out.dtype
        if M <= 8:
            return self._lora_assignment(flat, out, topk_idx, topk_weight)
        cap = max(1, int(math.ceil(self.EVAL_CAP_FACTOR * M / E)))
        buf_tok, buf_w, keep, order, e_sorted, pos, flat_w, _ = _padded_buffers(
            flat, topk_idx, topk_weight, E, k, cap)
        y = self._lora_padded(flat, buf_tok, buf_w, cap, _expert_compute_dtype(flat))
        out = out.index_add(0, buf_tok, y.to(dtype))
        if not bool(keep.all().item()):
            ov_mask = ~keep
            ov_order = order[ov_mask]
            ov_w = flat_w[ov_order]
            ov_counts = _device_bincount(e_sorted[ov_mask], E).tolist()
            dt = _expert_compute_dtype(flat)
            ys = []
            off = 0
            for e, c in enumerate(ov_counts):
                c = int(c)
                if c == 0:
                    continue
                tok_e = ov_order[off:off + c] // k
                xe = flat.index_select(0, tok_e)
                ae = self._lora_cast(self.lora_A, dt)[e]
                be = self._lora_cast(self.lora_B, dt)[e]
                ys.append((xe @ ae @ be) * ov_w[off:off + c].unsqueeze(-1).to(dt))
                off += c
            if ys:
                y_all = torch.cat(ys, dim=0)
                buf = y_all.new_zeros(N * k, D).index_copy(0, ov_order, y_all)
                out = out + buf.view(N, k, D).sum(dim=1)
        return out

    def forward(self, x: torch.Tensor, use_capacity: Optional[bool] = None,
                moe_mode: Optional[str] = None,
                doc_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, D = x.shape
        N = B * T
        flat = x.reshape(N, D)
        topk_idx, topk_weight = self.router(flat)          # [N,k]
        out = self.shared_experts(flat) + self.base_ffn(flat)
        if self.training:
            # 学習時は padded batched (capacity 超過分はドロップ)。capacity_factor=None なら落としなし
            if self.capacity_factor is None:
                out = self._lora_assignment(flat, out, topk_idx, topk_weight)
            else:
                out = self._lora_padded_dispatch(flat, out, topk_idx, topk_weight, self._capacity_for(N))
        else:
            out = self._lora_eval(flat, out, topk_idx, topk_weight)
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


# ===========================================================================
# v6 ① Shared-Trunk + Micro-LoRA Experts
# ===========================================================================
class MicroLoRAMoE(LoRAMoE):
    """共通 SwiGLU 幹 (base_ffn) + 超軽量 LoRA Expert 64〜128 個 (rank 4 既定)。

    LoRAMoE の実装 (packed padded bmm 学習 / gather bmm eval) をそのまま使う。
    ルーター・負荷統計・aux-loss-free bias は親と同じく DeepSeekMoE 互換。
    """

    def __init__(self, cfg: "KouunConfig"):
        sub = copy.copy(cfg)
        sub.n_lora_experts = int(getattr(cfg, "moe_micro_lora_experts", 64))
        sub.lora_rank = int(getattr(cfg, "moe_micro_lora_rank", 4))
        super().__init__(sub)
        self.cfg = cfg
        self.trunk = self.base_ffn
        self.moe_mode = getattr(cfg, "moe_mode", "sparse")

    def extra_repr(self) -> str:
        return (f"MicroLoRA-MoE experts={self.n_routed}, rank={self.rank}, top_k={self.top_k}, "
                f"trunk_ff={self.cfg.expert_ff}, shared={self.cfg.n_shared_experts}")


# ===========================================================================
# v6 ② Split-Dim / Multi-Head MoE
# ===========================================================================
def _packed_weights_of(experts: PackedSwiGLUExperts, dtype: torch.dtype):
    gu = experts.gate_up
    dn = experts.down
    if gu.dtype != dtype and _current_autocast_dtype(gu.device) == torch.float32:
        gu = gu.to(dtype)
        dn = dn.to(dtype)
    return gu, dn


class _SplitRouterProxy:
    """SplitDimMoE の複数ルーターを model.update_router_bias の 1 router 風に見せる。"""

    def __init__(self, routers):
        self.routers = routers

    @property
    def e_score_correction_bias(self) -> torch.Tensor:
        return torch.cat([r.e_score_correction_bias for r in self.routers])

    @torch.no_grad()
    def update_bias_from_counts(self, counts: torch.Tensor, update_rate: Optional[float] = None):
        for r in self.routers:
            r.update_bias_from_counts(counts, update_rate)
        return self.e_score_correction_bias

    def _counts_from_topk(self, topk_idx: torch.Tensor) -> torch.Tensor:
        return self.routers[0]._counts_from_topk(topk_idx)


class SplitDimMoE(nn.Module):
    """v6 ② Split-Dim / Multi-Head MoE。

    隠れ次元 D を H 個のサブベクトル [D/H] に分割し、各サブベクトルが独立に
    group-limited top-k routing を行う。担当 expert はサブ次元用の [D/H, F] 行列なので、
    1 トークンあたりの FLOPs (H × k × 3 × (D/H) × F = k × 3DF) とパラメータ数は
    通常 MoE と同等のままで、routing の組み合わせが E^H 通りに増える。
    """

    def __init__(self, cfg: "KouunConfig"):
        super().__init__()
        self.cfg = cfg
        self.n_heads = int(cfg.moe_split_heads)
        self.d_model = int(cfg.d_model)
        self.d_head = self.d_model // self.n_heads
        self.n_routed = int(cfg.n_routed_experts)
        self.top_k = int(cfg.top_k)
        self.capacity_factor = cfg.capacity_factor
        self.moe_mode = getattr(cfg, "moe_mode", "sparse")
        sub = copy.copy(cfg)
        sub.d_model = self.d_head
        self.routers = nn.ModuleList([MoERouter(sub) for _ in range(self.n_heads)])
        self.experts = nn.ModuleList([
            PackedSwiGLUExperts(self.n_routed, self.d_head, cfg.expert_ff)
            for _ in range(self.n_heads)
        ])
        self.shared_experts = SwiGLU(cfg.d_model, cfg.expert_ff * cfg.n_shared_experts)
        self.router = _SplitRouterProxy(self.routers)
        self.last_topk_idx: Optional[torch.Tensor] = None
        self.last_load_counts: Optional[torch.Tensor] = None
        self.last_synced_load_counts: Optional[torch.Tensor] = None

    def _capacity_for(self, n_tokens: int) -> int:
        cf = self.capacity_factor if self.capacity_factor is not None else 1.25
        return max(1, int(math.ceil(cf * n_tokens * self.top_k / self.n_routed)))

    def _head_padded(self, xh: torch.Tensor, idx: torch.Tensor, w: torch.Tensor,
                     cap: int, head: int) -> torch.Tensor:
        N = xh.shape[0]
        E, k = self.n_routed, self.top_k
        cap = max(1, min(int(cap), N * k))
        flat_e = idx.reshape(-1)
        flat_w = w.reshape(-1).float()
        tok_ids = _token_arange(N, k, xh.device)
        order, e_sorted, pos, _counts = _group_sort(flat_e, flat_w, E)
        keep = pos < cap
        sel = order[keep]
        slot = e_sorted[keep] * cap + pos[keep]
        buf_tok = torch.zeros(E * cap, dtype=torch.int64, device=xh.device)
        buf_tok.scatter_(0, slot, tok_ids[sel])
        buf_w = torch.zeros(E * cap, dtype=torch.float32, device=xh.device)
        buf_w.scatter_(0, slot, flat_w[sel])
        dtype = _expert_compute_dtype(xh)
        gu, dn = _packed_weights_of(self.experts[head], dtype)
        gx = xh.index_select(0, buf_tok).view(E, cap, self.d_head)
        h = torch.bmm(gx, gu)
        g, u = h.chunk(2, dim=-1)
        y = torch.bmm(F.silu(g) * u, dn)
        y = y * buf_w.view(E, cap, 1).to(y.dtype)
        return xh.new_zeros(N, self.d_head).index_add(
            0, buf_tok, y.reshape(E * cap, self.d_head).to(xh.dtype))

    def _head_assign(self, xh: torch.Tensor, idx: torch.Tensor, w: torch.Tensor,
                     head: int) -> torch.Tensor:
        N = xh.shape[0]
        k = self.top_k
        flat_i = idx.reshape(-1)
        tok = _token_arange(N, k, xh.device)
        dtype = _expert_compute_dtype(xh)
        gu, dn = _packed_weights_of(self.experts[head], dtype)
        x_sel = xh.index_select(0, tok).unsqueeze(1)
        h = torch.bmm(x_sel, gu.index_select(0, flat_i))
        g, u = h.chunk(2, dim=-1)
        y = torch.bmm(F.silu(g) * u, dn.index_select(0, flat_i)).squeeze(1)
        ww = w.reshape(-1, 1).to(y.dtype)
        return xh.new_zeros(N, self.d_head).index_add(0, tok, (y * ww).to(xh.dtype))

    def forward(self, x: torch.Tensor, use_capacity: Optional[bool] = None,
                moe_mode: Optional[str] = None,
                doc_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, D = x.shape
        N = B * T
        flat = x.reshape(N, D)
        out = self.shared_experts(flat)
        parts = []
        counts_total = flat.new_zeros(self.n_routed, dtype=torch.float32)
        use_cap = self.training if use_capacity is None else bool(use_capacity)
        cap = (self._capacity_for(N)
               if (self.training and use_cap and self.capacity_factor is not None) else None)
        for h in range(self.n_heads):
            s = h * self.d_head
            xh = flat[:, s:s + self.d_head]
            idx, w = self.routers[h](xh)
            if self.training and cap is not None:
                yh = self._head_padded(xh, idx, w, cap, h)
            else:
                yh = self._head_assign(xh, idx, w, h)
            parts.append(yh)
            if self.training:
                counts_total = counts_total + _device_bincount(idx.detach(), self.n_routed).to(torch.float32)
        out = out + torch.cat(parts, dim=-1)
        if self.training:
            self.last_topk_idx = None
            self.last_load_counts = counts_total.detach()
        return out.reshape(B, T, D).to(x.dtype)

    @torch.no_grad()
    def update_router_bias(self, update_rate: Optional[float] = None, sync_dist: bool = False):
        if self.last_load_counts is None:
            return None
        counts = self.last_load_counts
        if sync_dist and _world_size() > 1:
            counts = counts.clone()
            dist.all_reduce(counts, op=dist.ReduceOp.SUM)
        self.last_synced_load_counts = counts.detach()
        bias = self.router.update_bias_from_counts(counts, update_rate)
        self.last_topk_idx = None
        return bias

    def extra_repr(self) -> str:
        return (f"SplitDimMoE heads={self.n_heads} (d_head={self.d_head}), n_routed={self.n_routed}, "
                f"top_k={self.top_k}, expert_ff={self.cfg.expert_ff}")
