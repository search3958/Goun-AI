"""孤雲LLM v7 — ハードウェア独立（純アルゴリズム）の推論高速化モジュール。

すべて追加学習ゼロ・既存チェックポイント互換の「フラグ切替」オプションです。
既定では無効（``SpeedOptions()`` は全項目 off）なので、従来の生成結果・性能は変わりません。

収録:
  - ``SpeedOptions``          : 推論高速化オプションの単一データクラス
  - ``next_token_margin``     : top1 - top2 確率マージン（Early Exit / GCDD 用）
  - ``PromptLookupIndex``     : Prompt Lookup Decoding の n-gram 索引（追加学習なしの投機）
  - ``TwoStageLMHead``        : 語彙重みを球面 k-means クラスタリングした 2 段階 lm_head
                                （代表 256 クラスタ → 上位クラスタ内だけ本計算）
  - ``cluster_lm_head_weights`` / ``save_two_stage_head`` / ``load_two_stage_head``

MoD（Margin-Driven MoD / GCDD 一体化）・Cross-Layer Router Reuse・Dynamic Top-K (k=0/1/2) の
実際の配線は ``kouun.model`` / ``kouun.moe`` 側で ``SpeedOptions`` を見て行います。
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, fields
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# SpeedOptions
# ---------------------------------------------------------------------------
@dataclass
class SpeedOptions:
    """推論高速化オプション（すべて既定 off = 従来と完全同一の計算）。"""

    # --- 拡張 Adaptive Early Exit (GCDD) ---
    # top1 - top2 確率マージンがしきい値以上なら、残り層を飛ばして出力する。
    # 深い層ほどしきい値を (1 - early_exit_max_skip * depth_frac) 倍に下げて「大胆に」する。
    early_exit_margin: Optional[float] = None
    early_exit_min_layers: int = 1
    early_exit_max_skip: float = 0.6

    # --- Margin-Driven MoD (残差変化量ゲート) ---
    # 残差変化量 (||Δlayer|| / ||x||) がしきい値未満のトークンは中間層の
    # Attention / Expert をスキップする軽量ゲート（状態キャッシュは整合を保つ）。
    mod_threshold: Optional[float] = None
    mod_min_layer: int = 1
    mod_max_layer: Optional[int] = None

    # --- Cross-Layer Router Reuse ---
    # 直前層のルーティング入力とコサイン類似度がこれ以上のトークンは前層の routing を再利用。
    router_reuse_cos: Optional[float] = None

    # --- Dynamic Top-K (推論時 k=0/1/2) ---
    # 確信度の高いトークンは routed expert を k=0 (共有幹のみ) / k=1 に減らす。
    infer_dynamic_k: bool = False
    k0_conf_thr: float = 0.85
    k1_conf_thr: float = 0.62

    # --- 2 段階層 lm_head（model.two_stage_head が attach されているときだけ有効） ---
    two_stage_lm_head: bool = False

    def enabled(self) -> bool:
        return bool(
            self.early_exit_margin is not None
            or self.mod_threshold is not None
            or self.router_reuse_cos is not None
            or self.infer_dynamic_k
            or self.two_stage_lm_head
        )

    @classmethod
    def from_dict(cls, d: Optional[Dict]) -> "SpeedOptions":
        if not d:
            return cls()
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    def to_dict(self) -> Dict:
        return asdict(self)


def speed_options_from_spec(spec: Optional[str]) -> SpeedOptions:
    """カンマ区切りの簡易スペック (例 ``early_exit_margin=0.6,infer_dynamic_k=1``) を SpeedOptions に。

    JSON 文字列 (``{...}``) も受け付ける。空 / None なら全て off。
    """
    if not spec:
        return SpeedOptions()
    s = str(spec).strip()
    if not s:
        return SpeedOptions()
    if s.startswith("{"):
        return SpeedOptions.from_dict(json.loads(s))
    out: Dict[str, object] = {}
    types = {
        "early_exit_margin": float, "early_exit_min_layers": int, "early_exit_max_skip": float,
        "mod_threshold": float, "mod_min_layer": int, "mod_max_layer": int,
        "router_reuse_cos": float, "infer_dynamic_k": bool,
        "k0_conf_thr": float, "k1_conf_thr": float, "two_stage_lm_head": bool,
    }
    for part in s.split(","):
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        k = k.strip()
        v = v.strip()
        if k not in types:
            raise ValueError(f"unknown speed option: {k!r}")
        if types[k] is bool:
            out[k] = v.lower() in ("1", "true", "yes", "on")
        else:
            out[k] = types[k](v)
    return SpeedOptions.from_dict(out)


# ---------------------------------------------------------------------------
# Margin / entropy helpers
# ---------------------------------------------------------------------------
def next_token_margin(logits_last: torch.Tensor) -> torch.Tensor:
    """確率マージン (top1 - top2) を返す。[V] or [N,V] -> [N] (float32)。

    AdaptiveLMHead の密 logits（log 確率 + -inf）や 2 段ヘッドの -inf マスクにも対応
    （softmax で確率に直してから上位 2 つを引く）。
    """
    lf = logits_last.float()
    if lf.dim() == 1:
        lf = lf.unsqueeze(0)
    if lf.shape[-1] < 2:
        return torch.ones(lf.shape[0], device=lf.device, dtype=torch.float32)
    # 全要素 -inf / NaN 行は 0 で埋めてから softmax（NaN を出さない）
    bad = ~torch.isfinite(lf).any(dim=-1, keepdim=True)
    lf = torch.where(bad, torch.zeros_like(lf), lf)
    p = torch.softmax(lf, dim=-1)
    p = torch.nan_to_num(p, nan=0.0, posinf=0.0, neginf=0.0)
    top2 = p.topk(2, dim=-1).values
    return (top2[:, 0] - top2[:, 1]).clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# Prompt Lookup Decoding (n-gram / suffix 投機・追加学習ゼロ)
# ---------------------------------------------------------------------------
class PromptLookupIndex:
    """プロンプト＋生成済みトークン列から n-gram 一致の続きを下書きする索引。

    ある長さ k (min_ngram..max_ngram) の末尾 n-gram が過去に出現していれば、
    その直後に続いたトークン列 (最大 max_draft 個) を下書きとして返す。
    追加の学習・重みは一切不要で、定型文・コード・日本語の繰り返しでよく当たる。
    """

    def __init__(self, min_ngram: int = 2, max_ngram: int = 4):
        self.min_ngram = max(1, int(min_ngram))
        self.max_ngram = max(self.min_ngram, int(max_ngram))
        self.history: List[int] = []
        self._last: Dict[int, Dict[Tuple[int, ...], int]] = {
            k: {} for k in range(self.min_ngram, self.max_ngram + 1)
        }
        # 現在の末尾 n-gram の「1 つ前の出現位置」
        self._prev: Dict[int, Dict[Tuple[int, ...], int]] = {k: {} for k in self._last}

    def __len__(self) -> int:
        return len(self.history)

    def add(self, token: int) -> None:
        self.history.append(int(token))
        n = len(self.history)
        for k, table in self._last.items():
            if n >= k:
                key = tuple(self.history[n - k:n])
                prev_pos = table.get(key)
                if prev_pos is not None:
                    self._prev[k][key] = prev_pos
                table[key] = n - k

    def add_many(self, tokens: Sequence[int]) -> None:
        for t in tokens:
            self.add(int(t))

    def draft(self, max_draft: int = 4) -> List[int]:
        """末尾 n-gram に一致する過去出現の続き (最大 max_draft 個) を返す。無ければ空。"""
        n = len(self.history)
        if max_draft <= 0 or n < self.min_ngram + 1:
            return []
        hi = min(self.max_ngram, n - 1)
        for k in range(hi, self.min_ngram - 1, -1):
            key = tuple(self.history[n - k:n])
            pos = self._prev[k].get(key)
            if pos is None:
                continue
            start = pos + k
            cont = self.history[start:start + int(max_draft)]
            if cont:
                return list(cont)
        return []


# ---------------------------------------------------------------------------
# 2 段階層 lm_head (語彙重みの球面 k-means クラスタリング)
# ---------------------------------------------------------------------------
@torch.no_grad()
def cluster_lm_head_weights(weight: torch.Tensor, n_clusters: int = 256, iters: int = 4,
                            seed: int = 0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """語彙重み [V, D] を球面 k-means で n_clusters 個にクラスタリングする。

    戻り値: (centroids [C, D] float32, cluster_tokens [V] int64, cluster_offsets [C+1] int64)
      - cluster_tokens はクラスタ昇順に並べたトークン ID
      - cluster_offsets[c]:c+1 がクラスタ c のトークン ID スライス
    決定的（seed 固定）。V が大きい場合はチャンク行列積で CPU でも現実的な時間に収める。
    """
    W = weight.detach().float().cpu()
    if W.dim() != 2:
        raise ValueError(f"lm_head weight must be [V, D], got {tuple(W.shape)}")
    V, D = W.shape
    C = max(1, min(int(n_clusters), V))
    g = torch.Generator().manual_seed(int(seed) + 17)
    Wn = F.normalize(W, dim=-1)
    Wn = torch.nan_to_num(Wn, nan=0.0)

    def _assign(cent: torch.Tensor) -> torch.Tensor:
        assign = torch.empty(V, dtype=torch.long)
        step = 4096
        for s in range(0, V, step):
            e = min(V, s + step)
            sim = Wn[s:e] @ cent.t()
            assign[s:e] = sim.argmax(dim=-1)
        return assign

    init_idx = torch.randperm(V, generator=g)[:C]
    cent = Wn[init_idx].clone()
    assign = _assign(cent)
    for _ in range(max(0, int(iters))):
        new_cent = torch.zeros(C, D, dtype=torch.float32)
        cnt = torch.zeros(C, dtype=torch.float32)
        new_cent.index_add_(0, assign, Wn)
        cnt.index_add_(0, assign, torch.ones(V, dtype=torch.float32))
        empty = cnt <= 0
        if bool(empty.any()):
            r = torch.randperm(V, generator=g)[:int(empty.sum())]
            new_cent[empty] = Wn[r]
            cnt[empty] = 1.0
        cent = F.normalize(new_cent / cnt.unsqueeze(-1), dim=-1)
        cent = torch.nan_to_num(cent, nan=0.0)
        assign = _assign(cent)
    # 最終割り当てでトークンをクラスタ昇順に並べる
    order = torch.argsort(assign, stable=True).to(torch.int64)
    counts = torch.bincount(assign, minlength=C).to(torch.int64)
    offsets = torch.cumsum(counts, 0).to(torch.int64)
    offsets = torch.cat([torch.zeros(1, dtype=torch.int64), offsets])
    cent = cent.contiguous().float()
    return cent, order.contiguous(), offsets.contiguous()


class TwoStageLMHead(nn.Module):
    """2 段階層 lm_head: 代表クラスタ (既定 256) → 上位クラスタ内だけ本計算。

    1) Stage 1: 隠れ状態 h と クラスタ代表 centroids [C, D] の内積 → 上位 top_clusters を選択
    2) Stage 2: 選ばれたクラスタに属するトークン行だけ W から gather して logits を計算

    全語彙 V の行列積を避けるので、計算量はおよそ (C + r * V/C) / V で、
    V=16384, C=256, r=2 なら約 1/42、V=65536 なら約 1/85 に圧縮される。
    ``forward(h)`` は AdaptiveLMHead と同じく「選ばれなかった語彙は -inf」の密 logits を返す。
    """
    MAX_CLUSTERS = 65536

    def __init__(self, weight: Optional[torch.Tensor], n_clusters: int = 256, top_clusters: int = 2,
                 iters: int = 4, seed: int = 0,
                 centroids: Optional[torch.Tensor] = None,
                 cluster_tokens: Optional[torch.Tensor] = None,
                 cluster_offsets: Optional[torch.Tensor] = None):
        super().__init__()
        if weight is None and centroids is None:
            raise ValueError("TwoStageLMHead needs either weight or precomputed clusters")
        if centroids is None:
            cent, order, offsets = cluster_lm_head_weights(weight, n_clusters=n_clusters,
                                                           iters=iters, seed=seed)
            # weight の形状 [V, D] からクラスタ情報を保存
            self.vocab_size = int(weight.shape[0])
            self.d_model = int(weight.shape[1])
            self.n_clusters = int(cent.shape[0])
            self.top_clusters = max(1, min(int(top_clusters), self.n_clusters))
        else:
            if cluster_tokens is None or cluster_offsets is None:
                raise ValueError("precomputed clusters require cluster_tokens and cluster_offsets")
            cent, order, offsets = centroids.float(), cluster_tokens.long(), cluster_offsets.long()
            self.vocab_size = int(order.numel())
            self.d_model = int(cent.shape[1])
            self.n_clusters = int(cent.shape[0])
            self.top_clusters = max(1, min(int(top_clusters), self.n_clusters))
        self.register_buffer("centroids", cent.contiguous().float(), persistent=False)
        self.register_buffer("cluster_tokens", order.contiguous(), persistent=False)
        self.register_buffer("cluster_offsets", offsets.contiguous(), persistent=False)
        # 重み本体はモデル側の tied 重みを参照する（複製しない・state_dict に重複登録しない）
        if weight is not None:
            object.__setattr__(self, "_weight", weight)

    # ------------------------------------------------------------------ config
    def cluster_summary(self) -> Dict[str, object]:
        return {
            "vocab_size": int(self.vocab_size), "d_model": int(self.d_model),
            "n_clusters": int(self.n_clusters), "top_clusters": int(self.top_clusters),
            "max_cluster_size": int((self.cluster_offsets[1:] - self.cluster_offsets[:-1]).max().item())
            if self.cluster_offsets.numel() > 1 else 0,
        }

    def _cluster_token_ids(self, cluster_ids: Sequence[int]) -> torch.Tensor:
        off = self.cluster_offsets
        toks = self.cluster_tokens
        parts = [toks[int(off[int(c)]):int(off[int(c) + 1])] for c in cluster_ids]
        if not parts:
            return torch.zeros(0, dtype=torch.long, device=toks.device)
        return torch.cat(parts, dim=0)

    def _select_clusters(self, h2: torch.Tensor, top_clusters: Optional[int] = None):
        r = max(1, min(int(top_clusters if top_clusters is not None else self.top_clusters),
                       self.n_clusters))
        cs = F.linear(h2.float(), self.centroids.to(h2.device).float())
        topc = cs.topk(min(r, self.n_clusters), dim=-1).indices
        return topc

    # ------------------------------------------------------------------ decode
    def _top_cluster_logits(self, h2: torch.Tensor, top_clusters: Optional[int] = None):
        """Stage 1 で上位クラスタを選び、選ばれたクラスタの和集合トークンで Stage 2 を一括計算する。

        戻り値: (lg [N, K] 非選択位置は -inf のロジット, idx [K] 和集合トークンID)
        バッチ内の全行の上位クラスタの和集合 (最大 N*r クラスタ) で 1 回の行列積にするので、
        行ごとの Python ループより高速。argmax は K 列だけ見れば密 [N,V] を作らない。
        """
        N = h2.shape[0]
        if N == 0:
            return h2.new_zeros((0, 0)), None
        W = object.__getattribute__(self, "_weight")
        Wf = W if W.dtype == h2.dtype else W.to(h2.dtype)
        topc = self._select_clusters(h2, top_clusters)            # [N, r]
        uniq = torch.unique(topc).tolist()                        # 昇順 (cluster_tokens も昇順)
        idx = self._cluster_token_ids(uniq).to(h2.device)         # [K] (クラスタ昇順)
        if idx.numel() == 0:
            return h2.new_zeros((N, 0)), idx
        lg = F.linear(h2, Wf.index_select(0, idx))                # [N, K]
        allowed = torch.zeros(N, idx.numel(), dtype=torch.bool, device=h2.device)
        off = self.cluster_offsets
        cursor = 0
        for c in uniq:
            clen = int(off[int(c) + 1].item() - off[int(c)].item())
            rows = (topc == int(c)).any(dim=1)
            allowed[rows, cursor:cursor + clen] = True
            cursor += clen
        lg = torch.where(allowed, lg, torch.full_like(lg, float("-inf")))
        return lg, idx

    def forward(self, h: torch.Tensor, top_clusters: Optional[int] = None) -> torch.Tensor:
        """密 logits [*lead, V]（選ばれたクラスタに属するトークンのみ実値、他は -inf）。"""
        lead = h.shape[:-1]
        D = h.shape[-1]
        h2 = h.reshape(-1, D)
        N = h2.shape[0]
        V = int(self.vocab_size)
        out = h2.new_full((N, V), float("-inf"))
        if N > 0:
            lg, idx = self._top_cluster_logits(h2, top_clusters)
            if idx is not None and idx.numel() > 0:
                out[:, idx] = lg.to(out.dtype)
        return out.reshape(*lead, V)

    def argmax(self, h: torch.Tensor, top_clusters: Optional[int] = None) -> torch.Tensor:
        """密 logits を作らずに argmax トークン ID [*lead] を返す（greedy 用の超軽量経路）。"""
        lead = h.shape[:-1]
        D = h.shape[-1]
        h2 = h.reshape(-1, D)
        N = h2.shape[0]
        if N == 0:
            return torch.zeros(lead, dtype=torch.long, device=h2.device)
        lg, idx = self._top_cluster_logits(h2, top_clusters)
        if idx is None or idx.numel() == 0:
            best = torch.zeros(N, dtype=torch.long, device=h2.device)
        else:
            best = idx[lg.argmax(dim=-1)]
        return best.reshape(*lead)

    def voxel_compute_ratio(self, top_clusters: Optional[int] = None) -> float:
        """全語彙一括計算に対するおおよその計算量比 (1/N に圧縮)。"""
        r = int(top_clusters if top_clusters is not None else self.top_clusters)
        avg_cluster = float(self.vocab_size) / float(max(1, self.n_clusters))
        return float((self.n_clusters + r * avg_cluster) / max(1, float(self.vocab_size)))


def attach_two_stage_head(model: nn.Module, n_clusters: int = 256, top_clusters: int = 2,
                          iters: int = 4, seed: int = 0) -> TwoStageLMHead:
    """モデルの full lm_head 重みから TwoStageLMHead を作って ``model.two_stage_head`` に付ける。"""
    head = model.lm_head
    weight = getattr(head, "weight", None)
    if weight is None:
        raise ValueError("attach_two_stage_head requires a full nn.Linear lm_head with .weight")
    ts = TwoStageLMHead(weight, n_clusters=n_clusters, top_clusters=top_clusters,
                        iters=iters, seed=seed)
    ts.to(device=weight.device)
    model.two_stage_head = ts
    return ts


def save_two_stage_head(head: TwoStageLMHead, path: str, meta: Optional[Dict] = None) -> str:
    """TwoStageLMHead のクラスタ情報を保存する (重み本体は保存しない)。"""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    payload = {
        "format": "kouun_two_stage_head_v7",
        "centroids": head.centroids.detach().cpu().float(),
        "cluster_tokens": head.cluster_tokens.detach().cpu().long(),
        "cluster_offsets": head.cluster_offsets.detach().cpu().long(),
        "config": {"vocab_size": int(head.vocab_size), "d_model": int(head.d_model),
                   "n_clusters": int(head.n_clusters), "top_clusters": int(head.top_clusters)},
        "meta": dict(meta or {}),
    }
    torch.save(payload, path)
    return path


def load_two_stage_head(path: str, weight: torch.Tensor) -> TwoStageLMHead:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or payload.get("format") != "kouun_two_stage_head_v7":
        raise ValueError(f"not a kouun two-stage head file: {path}")
    cfg = payload.get("config", {})
    head = TwoStageLMHead(
        weight, n_clusters=cfg.get("n_clusters", 256), top_clusters=cfg.get("top_clusters", 2),
        centroids=payload["centroids"], cluster_tokens=payload["cluster_tokens"],
        cluster_offsets=payload["cluster_offsets"],
    )
    head.to(device=weight.device)
    return head
