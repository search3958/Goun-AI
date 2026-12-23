"""Adaptive Dataset Mixer: ソース別 Validation Loss の改善量と学習回数から比率を動的調整する軽量ミキサー。

- 各ソース（ファイル / ディレクトリ）のトークン配列を別々に持ち、比率に従って
  バッチ内トークン数を多項分布で割り当ててサンプリングする。
- ``update(val_losses)``: ソース別 val loss を受け取り
    - 改善量 (prev - cur, 0 未満は 0)
    - 現在 loss の高さ（改善余地）
    - 既に学習した epoch 数（重複ペナルティ）
  から目標比率を計算し、EMA で滑らかに更新する（最小比率・合計 1 を維持）。
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import torch

from .data import CorpusSampler


class AdaptiveMixer:
    def __init__(self, source_arrays: Dict[str, np.ndarray], seq_len: int, seed: int = 0,
                 device=None, weights: Optional[Dict[str, float]] = None,
                 min_weight: float = 0.02, repeat_penalty: float = 0.15, ema: float = 0.5,
                 gain_weight: float = 1.0, loss_weight: float = 0.5):
        self.names: List[str] = []
        self.arrays: Dict[str, np.ndarray] = {}
        self.samplers: Dict[str, CorpusSampler] = {}
        self.val_batches: Dict[str, tuple] = {}
        self.seq_len = int(seq_len)
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        self.min_weight = float(min_weight)
        self.repeat_penalty = float(repeat_penalty)
        self.ema = float(ema)
        self.gain_weight = float(gain_weight)
        self.loss_weight = float(loss_weight)
        self.rng = np.random.default_rng(int(seed))
        for name, arr in source_arrays.items():
            arr = np.asarray(arr, dtype=np.int32)
            if arr.size < self.seq_len + 3:
                continue
            self.names.append(name)
            self.arrays[name] = arr
            self.samplers[name] = CorpusSampler(arr, self.seq_len, seed=seed + len(self.names),
                                                device=self.device, gpu_sampler="off")
            # 固定の validation バッチ (先頭 2 窓) を CPU テンソルで保持
            v1 = torch.from_numpy(arr[: self.seq_len].astype(np.int64)).unsqueeze(0)
            v2 = torch.from_numpy(arr[self.seq_len: 2 * self.seq_len].astype(np.int64)).unsqueeze(0)
            self.val_batches[name] = (torch.cat([v1, v2], dim=0),
                                      torch.cat([v1, v2], dim=0).clone())
        if not self.names:
            raise ValueError("AdaptiveMixer: 有効なソースがありません (seq_len より短い)")
        raw = np.array([float(weights.get(n, 1.0)) if weights else 1.0 for n in self.names], dtype=np.float64)
        raw = np.maximum(raw, 1e-6)
        self.weights = (raw / raw.sum()).astype(np.float64)
        self.tokens_used: Dict[str, int] = {n: 0 for n in self.names}
        self.prev_loss: Dict[str, float] = {}
        self.history: List[dict] = []

    # ------------------------------------------------------------------ sample
    def sample(self, batch_size: int, device=None):
        target = torch.device(device) if device is not None else self.device
        counts = self.rng.multinomial(int(batch_size), self.weights)
        ids_list, lab_list = [], []
        for name, c in zip(self.names, counts.tolist()):
            if c <= 0:
                continue
            ids, labels = self.samplers[name].sample(int(c), target)
            ids_list.append(ids)
            lab_list.append(labels)
            self.tokens_used[name] += int(c) * self.seq_len
        if not ids_list:   # 念のため
            top = self.names[int(np.argmax(self.weights))]
            ids, labels = self.samplers[top].sample(int(batch_size), target)
            return ids, labels
        if len(ids_list) == 1 and ids_list[0].shape[0] == batch_size:
            return ids_list[0], lab_list[0]
        return torch.cat(ids_list, dim=0), torch.cat(lab_list, dim=0)

    # ------------------------------------------------------------------ update
    def update(self, val_losses: Dict[str, float]) -> Dict[str, float]:
        """ソース別 val loss から新しい比率を計算して更新する。戻り値: {name: weight}"""
        cur = {n: float(val_losses[n]) for n in self.names if n in val_losses}
        if len(cur) < 2:
            return dict(zip(self.names, self.weights.tolist()))
        gains: Dict[str, float] = {}
        for n in self.names:
            if n in cur:
                p = self.prev_loss.get(n)
                gains[n] = max(0.0, p - cur[n]) if p is not None else 0.0
            else:
                gains[n] = 0.0
        mean_gain = float(np.mean(list(gains.values()))) + 1e-9
        mean_loss = float(np.mean([cur.get(n, 0.0) for n in self.names])) + 1e-9
        scores = np.zeros(len(self.names), dtype=np.float64)
        for i, n in enumerate(self.names):
            loss_n = cur.get(n, mean_loss)
            gain_n = gains[n]
            epochs = self.tokens_used[n] / max(1, int(self.arrays[n].size))
            score = (1.0 + self.gain_weight * (gain_n / mean_gain)) \
                * (1.0 - self.loss_weight + self.loss_weight * (loss_n / mean_loss)) \
                / (1.0 + self.repeat_penalty * max(0.0, epochs - 1.0))
            scores[i] = max(score, 1e-6)
        target = scores / scores.sum()
        new_w = (1.0 - self.ema) * self.weights + self.ema * target
        # 最小比率を保証して正規化
        new_w = np.maximum(new_w, self.min_weight)
        new_w = new_w / new_w.sum()
        self.weights = new_w
        self.prev_loss.update(cur)
        out = {n: float(w) for n, w in zip(self.names, new_w)}
        self.history.append({"val_losses": dict(cur), "gains": dict(gains), "weights": out})
        return out

    def describe(self) -> str:
        return ", ".join(f"{n}={w:.3f}" for n, w in zip(self.names, self.weights.tolist()))
