"""2 段 Adaptive / Clustered LM head。

頻出コア語彙（ID 0..core_size-1）と、低頻度語彙（tail）を cluster_size ごとのクラスタに
分けた 2 段の softmax ヘッド。全語彙 [N, V] の行列積を避け、
  core:    N x core_size            (直接)
  gate:    N x n_clusters           (どのクラスタか)
  within:  N x cluster_size         (選ばれた/正解のクラスタ内だけ)
の計算で済ませられる。

- ``forward(h)``        : デコード用の密 logits [.., V]（core は全要素、tail は上位
                          ``top_clusters`` クラスタのみ計算し、残りは -inf）。argmax は
                          階層的 softmax と一致する log 確率空間で行う。
- ``mean_nll(h, y)``    : 学習用の厳密な階層的 NLL（正解トークンを含むクラスタの
                          中だけ low-rank 計算する）。勾配はそのまま逆伝播できる。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class AdaptiveLMHead(nn.Module):
    """core + tail clusters の 2 段ヘッド（tied embedding とは別重み）。"""

    def __init__(self, vocab_size: int, d_model: int, core_size: int = 2048,
                 cluster_size: int = 256, init_std: float = 0.02):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.core_size = int(min(core_size, self.vocab_size))
        self.cluster_size = int(cluster_size)
        self.tail_size = self.vocab_size - self.core_size
        if self.tail_size < 0 or self.cluster_size < 1:
            raise ValueError(f"invalid adaptive head sizes: vocab={vocab_size}, core={core_size}, cluster={cluster_size}")
        self.n_clusters = (self.tail_size + self.cluster_size - 1) // self.cluster_size
        self.tail_padded = self.n_clusters * self.cluster_size
        self.d_model = int(d_model)
        self.core_weight = nn.Parameter(torch.empty(self.core_size, d_model))
        self.cluster_weight = nn.Parameter(torch.empty(max(1, self.n_clusters), d_model))
        self.tail_weight = nn.Parameter(torch.empty(max(1, self.tail_padded), d_model))
        self.reset_parameters(init_std)

    @torch.no_grad()
    def reset_parameters(self, std: float = 0.02) -> None:
        for p in (self.core_weight, self.cluster_weight, self.tail_weight):
            nn.init.normal_(p, mean=0.0, std=std)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    # ------------------------------------------------------------------ decode
    def forward(self, h: torch.Tensor, top_clusters: int = 1) -> torch.Tensor:
        """密 logits [*lead, V]（core 全要素 + 上位 top_clusters クラスタの tail のみ）。"""
        lead = h.shape[:-1]
        h2 = h.reshape(-1, self.d_model)
        N = h2.shape[0]
        V = self.vocab_size
        C = self.core_size
        K = self.cluster_size
        M = self.n_clusters
        out = h2.new_full((N, V), float("-inf"))
        if N == 0:
            return out.reshape(*lead, V)
        k = max(1, min(int(top_clusters), max(1, M)))
        chunk = 256
        tail_w = self.tail_weight.view(M, K, self.d_model) if M > 0 else None
        k_range = torch.arange(K, device=h.device) if M > 0 else None
        for s in range(0, N, chunk):
            e = min(N, s + chunk)
            hc = h2[s:e]
            core = F.linear(hc, self.core_weight)                    # [n, C]
            if M == 0:
                logZ = torch.logsumexp(core.float(), dim=-1, keepdim=True)
                out[s:e, :C] = (core.float() - logZ).to(out.dtype)
                continue
            cluster = F.linear(hc, self.cluster_weight)              # [n, M]
            z = torch.cat([core.float(), cluster.float()], dim=-1)   # [n, C+M]
            logZ = torch.logsumexp(z, dim=-1, keepdim=True)          # [n, 1]
            out[s:e, :C] = (core.float() - logZ).to(out.dtype)
            # 上位 k クラスタの tail logits だけ計算
            _vals, cids = cluster.float().topk(k, dim=-1)            # [n, k]
            hc_col = hc.float().unsqueeze(-1)
            cluster_f = cluster.float()
            for j in range(k):
                cid = cids[:, j]                                     # [n]
                w_sel = tail_w[cid]                                  # [n, K, D]
                tl = torch.bmm(w_sel, hc_col).squeeze(-1)            # [n, K]
                cols = cid.unsqueeze(1) * K + k_range.unsqueeze(0) + C
                valid_cols = cols < V
                tl = tl.masked_fill(~valid_cols, float("-inf"))
                lse = torch.logsumexp(tl, dim=-1, keepdim=True)
                logp = cluster_f.gather(1, cid.unsqueeze(1)) + tl - logZ - lse
                safe_cols = cols.clamp(max=V - 1)
                logp = torch.where(valid_cols, logp, torch.full_like(logp, float("-inf")))
                out[s:e].scatter_(1, safe_cols, logp.to(out.dtype))
        return out.reshape(*lead, V)

    # ------------------------------------------------------------------ train
    def mean_nll(self, h: torch.Tensor, labels: torch.Tensor, ignore_index: int = -100,
                 chunk_size: int | None = None) -> torch.Tensor:
        """階層的 softmax の平均 NLL（ignore_index は除外）。h:[..., D], labels:[...]

        v3: ホスト同期 (.item()/tolist()/bool(tensor)) とクラスタごとの Python ループを
            廃止。tail トークンは全行を小ブロックで gather した重み [n,K,D] との bmm で
            一括計算し、有効トークン数もデバイステンソルのまま割り算に使う。
        """
        D = self.d_model
        h2 = h.reshape(-1, D)
        y = labels.reshape(-1)
        N = y.shape[0]
        C = self.core_size
        K = self.cluster_size
        M = self.n_clusters
        valid = y != ignore_index
        n_valid = valid.sum().to(torch.float32)
        step = int(chunk_size) if (chunk_size and chunk_size > 0) else 512
        total = h2.new_zeros((), dtype=torch.float32)
        tail_w = self.tail_weight.view(M, K, D) if M > 0 else None
        # tail 計算の 1 マイクロブロック行数 (gather する重み [n,K,D] のメモリ上限 ~32MB 目安)
        tail_block = max(8, min(step, int(8_000_000 // max(1, K * D))))
        k_range = torch.arange(K, device=h.device).unsqueeze(0) if M > 0 else None
        zero_i = torch.zeros((), dtype=torch.int64, device=h.device)
        for s in range(0, N, step):
            e = min(N, s + step)
            hs = h2[s:e]
            ys = y[s:e]
            vm = valid[s:e]
            n_blk = e - s
            ys_safe = torch.where(vm, ys, zero_i)
            core = F.linear(hs, self.core_weight).float()             # [n, C]
            if M > 0:
                cluster = F.linear(hs, self.cluster_weight).float()   # [n, M]
                logZ = torch.logsumexp(torch.cat([core, cluster], dim=-1), dim=-1)  # [n]
            else:
                cluster = None
                logZ = torch.logsumexp(core, dim=-1)
            # core token の NLL
            in_core = vm & (ys_safe < C)
            c_logit = core.gather(1, ys_safe.clamp(max=C - 1).unsqueeze(1)).squeeze(1)
            total = total + torch.where(in_core, logZ - c_logit, torch.zeros_like(logZ)).sum()
            if M > 0:
                # tail token の NLL: 正解クラスタの重みを gather してブロックごとに bmm
                in_tail = vm & (ys_safe >= C)
                for bs in range(0, n_blk, tail_block):
                    be = min(n_blk, bs + tail_block)
                    hsub = hs[bs:be]
                    ysub = ys_safe[bs:be]
                    rel = (ysub - C).clamp(min=0)
                    cid = torch.div(rel, K, rounding_mode="floor").clamp(max=M - 1)   # [n]
                    in_c = (rel - cid * K).clamp(max=K - 1)
                    tw = tail_w.index_select(0, cid)                    # [n, K, D]
                    tl = torch.bmm(tw, hsub.float().unsqueeze(-1)).squeeze(-1)       # [n, K]
                    valid_k = (self.tail_size - cid * K).unsqueeze(1)   # 最終クラスタのパディング除外
                    tl = tl.masked_fill(k_range >= valid_k, float("-inf"))
                    lse = torch.logsumexp(tl, dim=-1)
                    t_logit = tl.gather(1, in_c.unsqueeze(1)).squeeze(1)
                    c_logit_t = cluster[bs:be].gather(1, cid.unsqueeze(1)).squeeze(1)
                    nll_t = logZ[bs:be] - c_logit_t + lse - t_logit
                    mask_t = in_tail[bs:be]
                    total = total + torch.where(mask_t, nll_t, torch.zeros_like(nll_t)).sum()
        # 有効トークン 0 件でも勾配が繋がるよう、0 は total 側で保持される
        return total / n_valid.clamp(min=1.0)
