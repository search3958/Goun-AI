"""Engram-Lite: 決定的 N-gram ハッシュ表による「知識専用メモリ」。

DeepSeek Engram の軽量プロトタイプ。2/3/4-gram のトークン列から決定的ハッシュで
バケットを引き、学習可能な Hash Table Embedding を取得して、小さな Projection と
Sigmoid Gate で初期層 hidden state に融合する。

- 静的知識はテーブルに、計算は MoE/SSM に、という役割分担の検証用。
- ハッシュは tokenizer の語彙 ID に紐づくため、`vocab_version` / `tokenizer_vocab_size` を
  config と metadata に記録する（語彙変更時はインデックスを作り直す）。
- ログ用ヘルパー: collision 率・取得頻度・gate 平均値。
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

_PRIMES = (1000003, 1000033, 1000037, 1000039, 1000081)


def _hash_ngram(window: torch.Tensor, buckets: int) -> torch.Tensor:
    """window [..., n] int64 → bucket index [...] (決定的・デバイス非依存の混合ハッシュ)。"""
    h = torch.zeros(window.shape[:-1], dtype=torch.int64, device=window.device)
    n = window.shape[-1]
    for i in range(n):
        h = (h * _PRIMES[i] + window[..., i] + 1) % buckets
    # 追加の混合で低次元の偏りを崩す
    h = (h * 2654435761 + 12345) % buckets
    return h


class EngramLite(nn.Module):
    """N-gram ハッシュ表 + Projection + Sigmoid Gate。"""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.d_model = int(cfg.d_model)
        self.buckets = int(getattr(cfg, "engram_buckets", 8192))
        self.engram_dim = int(getattr(cfg, "engram_dim", 128))
        self.n_grams: Tuple[int, ...] = tuple(getattr(cfg, "engram_n_grams", (2, 3, 4)))
        self.vocab_version = str(getattr(cfg, "engram_vocab_version", "v1"))
        self.table = nn.ModuleList([nn.Embedding(self.buckets, self.engram_dim) for _ in self.n_grams])
        self.proj = nn.Linear(self.engram_dim * len(self.n_grams), self.d_model, bias=False)
        self.gate = nn.Linear(self.d_model + self.engram_dim * len(self.n_grams), self.d_model)
        # gate は控えめに始める (初期は Engram の寄与を小さく)
        nn.init.zeros_(self.gate.bias)
        for t in self.table:
            nn.init.normal_(t.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.gate.weight, mean=0.0, std=0.02)
        self.last_stats: Dict[str, float] = {}

    def _bucket_ids(self, input_ids: torch.Tensor, n: int,
                    hist: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """bucket index [B,T] と有効マスク [B,T] (先頭で n-gram が足りない位置は False)。"""
        B, T = input_ids.shape
        if hist is not None and hist.numel() > 0:
            ctx = hist[:, -(n - 1):]
            if ctx.shape[1] < n - 1:
                pad = torch.zeros(B, n - 1 - ctx.shape[1], dtype=ctx.dtype, device=ctx.device)
                ctx = torch.cat([pad, ctx], dim=1)
            seq = torch.cat([ctx, input_ids], dim=1)
            valid = torch.ones(B, T, dtype=torch.bool, device=input_ids.device)
        else:
            pad = torch.zeros(B, n - 1, dtype=input_ids.dtype, device=input_ids.device)
            seq = torch.cat([pad, input_ids], dim=1)
            valid = torch.zeros(B, T, dtype=torch.bool, device=input_ids.device)
            if T >= n:
                valid[:, n - 1:] = True
        wins = seq.unfold(1, n, 1)                       # [B, T, n]
        ids = _hash_ngram(wins.to(torch.int64), self.buckets)
        return ids, valid

    def forward(self, input_ids: torch.Tensor, hidden: torch.Tensor,
                hist: Optional[torch.Tensor] = None,
                collect_stats: bool = False) -> torch.Tensor:
        """hidden [B,T,D] に Engram 記憶を融合して返す（形状同じ）。"""
        B, T = input_ids.shape
        parts: List[torch.Tensor] = []
        collision_rates: List[float] = []
        lookups = 0
        with torch.no_grad():
            pass
        for gi, n in enumerate(self.n_grams):
            ids, valid = self._bucket_ids(input_ids, n, hist)
            emb = self.table[gi](ids)                     # [B,T,E]
            m = valid.unsqueeze(-1).to(emb.dtype)
            emb = emb * m
            parts.append(emb)
            if collect_stats:
                flat = ids[valid].detach().cpu()
                lookups += int(flat.numel())
                if flat.numel() > 0:
                    uniq = torch.unique(flat).numel()
                    collision_rates.append(1.0 - uniq / float(flat.numel()))
        e = torch.cat(parts, dim=-1)                      # [B,T,E*len]
        delta = self.proj(e)
        g = torch.sigmoid(self.gate(torch.cat([hidden, e], dim=-1)))
        out = hidden + g * delta
        if collect_stats:
            with torch.no_grad():
                self.last_stats = {
                    "lookups": lookups,
                    "mean_collision_rate": float(sum(collision_rates) / max(1, len(collision_rates))),
                    "mean_gate": float(g.detach().mean().cpu()),
                    "max_gate": float(g.detach().max().cpu()),
                    "unique_ratio": float(1.0 - sum(collision_rates) / max(1, len(collision_rates))),
                    "vocab_version": self.vocab_version,
                    "buckets": self.buckets,
                    "n_grams": list(self.n_grams),
                }
        return out

    def metadata(self) -> Dict[str, object]:
        return {
            "type": "engram_lite",
            "buckets": self.buckets,
            "engram_dim": self.engram_dim,
            "n_grams": list(self.n_grams),
            "vocab_version": self.vocab_version,
            "tables": len(self.table),
            "params": int(sum(p.numel() for p in self.parameters())),
        }
