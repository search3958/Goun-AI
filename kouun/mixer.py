"""Adaptive Dataset Mixer: ソース別 Validation Loss の改善量と学習回数から比率を動的調整する軽量ミキサー。

- 各ソース（ファイル / ディレクトリ）のトークン配列を別々に持ち、比率に従って
  バッチ内トークン数を多項分布で割り当ててサンプリングする。
- ``update(val_losses, progress=None)``: ソース別 val loss を受け取り
    - 改善量 (prev - cur, 0 未満は 0)
    - 現在 loss の高さ（改善余地）
    - 既に学習した epoch 数（重複ペナルティ）
  から目標比率を計算し、EMA で滑らかに更新する（最小比率・合計 1 を維持）。

v5 ① Adaptive Data Curriculum:
  ``curriculum=True`` にすると、学習の進行度 (progress 0→1) に応じてロール別の配分を
  ステージ進行させる:
    - 初期 (progress < 0.35)        : 一般文中心 (general 80% / dialogue 20%)
    - 中盤 (0.35 <= progress < 0.70): 説明・会話混合 (general 50% / dialogue 50%)
    - 後半 (progress >= 0.70)       : SFT・会話 80% (dialogue 80% / general 20%)
  ステージ内のソース別配分は val loss による適応比率 (self.weights) をそのまま使うので、
  「ステージ進行」と「ソース別 val loss による自動調整」が両立する。
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from .data import CorpusSampler, DifficultyBlockSampler

#: ロール (ソース分類)
ROLE_GENERAL = "general"
ROLE_DIALOGUE = "dialogue"

#: カリキュラムのステージ定義: (ステージ名, この progress 未満が対象, ロール別目標比率)
CURRICULUM_STAGES: Tuple[Tuple[str, float, Dict[str, float]], ...] = (
    ("general", 0.35, {ROLE_GENERAL: 0.80, ROLE_DIALOGUE: 0.20}),
    ("mixed", 0.70, {ROLE_GENERAL: 0.50, ROLE_DIALOGUE: 0.50}),
    ("sft", 1.01, {ROLE_GENERAL: 0.20, ROLE_DIALOGUE: 0.80}),
)

_DIALOGUE_HINTS = ("sft", "oasst", "dolly", "alpaca", "instruction", "instruct", "qa", "dialogue", "chat", "conv")
_GENERAL_HINTS = ("wiki", "fineweb", "tinystories", "stack", "corpus", "web", "edu")


def classify_source_role(name: str) -> str:
    """ソース名からロール (general / dialogue) を判定する。"""
    n = str(name).lower()
    if any(k in n for k in _DIALOGUE_HINTS):
        return ROLE_DIALOGUE
    return ROLE_GENERAL


def curriculum_stage(progress: float) -> Tuple[str, Dict[str, float]]:
    """progress (0→1) に対する (ステージ名, ロール別目標比率)。"""
    p = float(min(max(progress, 0.0), 1.0))
    for name, upper, targets in CURRICULUM_STAGES:
        if p < upper:
            return name, dict(targets)
    name, _upper, targets = CURRICULUM_STAGES[-1]
    return name, dict(targets)


class AdaptiveMixer:
    def __init__(self, source_arrays: Dict[str, np.ndarray], seq_len: int, seed: int = 0,
                 device=None, weights: Optional[Dict[str, float]] = None,
                 min_weight: float = 0.02, repeat_penalty: float = 0.15, ema: float = 0.5,
                 gain_weight: float = 1.0, loss_weight: float = 0.5,
                 curriculum: bool = False, repetition_aware: bool = False,
                 roles: Optional[Dict[str, str]] = None,
                 sft_blend: float = 0.1,
                 difficulty_sampling: bool = False, difficulty_gamma: float = 0.5,
                 difficulty_ema: float = 0.9, difficulty_update_every: int = 1):
        self.names: List[str] = []
        self.arrays: Dict[str, np.ndarray] = {}
        self.samplers: Dict[str, object] = {}
        self.diff_samplers: Dict[str, DifficultyBlockSampler] = {}
        self.difficulty_sampling = bool(difficulty_sampling)
        self.difficulty_update_every = max(1, int(difficulty_update_every))
        self.last_sample_ranges: List[Tuple[str, int]] = []
        self.val_batches: Dict[str, tuple] = {}
        self.seq_len = int(seq_len)
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        self.min_weight = float(min_weight)
        self.repeat_penalty = float(repeat_penalty)
        self.ema = float(ema)
        self.gain_weight = float(gain_weight)
        self.loss_weight = float(loss_weight)
        self.curriculum = bool(curriculum)
        self.sft_blend = float(sft_blend)
        self.rng = np.random.default_rng(int(seed))
        self.last_progress = 0.0
        self.last_stage = "general"
        for name, arr in source_arrays.items():
            arr = np.asarray(arr, dtype=np.int32)
            if arr.size < self.seq_len + 3:
                continue
            self.names.append(name)
            self.arrays[name] = arr
            if self.difficulty_sampling:
                ds = DifficultyBlockSampler(arr, self.seq_len, seed=seed + len(self.names),
                                            device=self.device, repetition_aware=repetition_aware,
                                            gamma=difficulty_gamma, ema_decay=difficulty_ema,
                                            update_every=self.difficulty_update_every)
                self.diff_samplers[name] = ds
                self.samplers[name] = ds
            else:
                self.samplers[name] = CorpusSampler(arr, self.seq_len, seed=seed + len(self.names),
                                                    device=self.device, gpu_sampler="off",
                                                    repetition_aware=repetition_aware)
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
        self.roles: Dict[str, str] = {}
        for n in self.names:
            if roles and n in roles:
                self.roles[n] = str(roles[n])
            else:
                self.roles[n] = classify_source_role(n)
        self.tokens_used: Dict[str, int] = {n: 0 for n in self.names}
        self.prev_loss: Dict[str, float] = {}
        self.history: List[dict] = []

    # ------------------------------------------------------------------ roles
    def role_of(self, name: str) -> str:
        return self.roles.get(name, ROLE_GENERAL)

    def role_totals(self, weights: Optional[np.ndarray] = None) -> Dict[str, float]:
        w = self.weights if weights is None else np.asarray(weights, dtype=np.float64)
        out: Dict[str, float] = {}
        for n, x in zip(self.names, w):
            r = self.role_of(n)
            out[r] = out.get(r, 0.0) + float(x)
        return out

    def curriculum_weights(self, progress: float, base: Optional[np.ndarray] = None) -> np.ndarray:
        """ステージ目標比率 × ソース別適応比率 → 新しい重みベクトル (合計 1)。"""
        base_w = np.asarray(self.weights if base is None else base, dtype=np.float64).copy()
        base_w = np.maximum(base_w, 1e-9)
        base_w = base_w / base_w.sum()
        stage, targets = curriculum_stage(progress)
        present = sorted(set(self.roles.values()))
        tgt = {r: float(targets.get(r, 0.0)) for r in present}
        if sum(tgt.values()) <= 0:
            tgt = {r: 1.0 for r in present}
        tsum = sum(tgt.values())
        tgt = {r: v / tsum for r, v in tgt.items()}
        out = np.zeros_like(base_w)
        for r in present:
            idx = [i for i, n in enumerate(self.names) if self.role_of(n) == r]
            role_sum = float(base_w[idx].sum()) if idx else 0.0
            if role_sum <= 0:
                # そのロールに重みが無ければ source 数で等分
                for i in idx:
                    out[i] = tgt[r] / max(1, len(idx))
            else:
                for i in idx:
                    out[i] = tgt[r] * base_w[i] / role_sum
        # 適応比率を少し混ぜて exploration を残す
        b = float(min(max(self.sft_blend, 0.0), 1.0))
        out = (1.0 - b) * out + b * base_w
        out = np.maximum(out, self.min_weight)
        out = out / out.sum()
        return out

    def apply_curriculum(self, progress: float) -> Dict[str, float]:
        """progress に応じてステージ配分を適用する (重みを更新)。"""
        self.last_progress = float(progress)
        stage, _t = curriculum_stage(progress)
        self.last_stage = stage
        if self.curriculum:
            self.weights = self.curriculum_weights(progress)
        return {n: float(w) for n, w in zip(self.names, self.weights.tolist())}

    def curriculum_info(self, progress: Optional[float] = None) -> dict:
        p = self.last_progress if progress is None else float(progress)
        stage, targets = curriculum_stage(p)
        return {"progress": p, "stage": stage, "role_targets": targets,
                "role_totals": self.role_totals(),
                "roles": dict(self.roles)}

    # ------------------------------------------------------------------ sample
    def sample(self, batch_size: int, device=None):
        target = torch.device(device) if device is not None else self.device
        counts = self.rng.multinomial(int(batch_size), self.weights)
        ids_list, lab_list = [], []
        ranges: List[Tuple[str, int]] = []
        for name, c in zip(self.names, counts.tolist()):
            if c <= 0:
                continue
            ids, labels = self.samplers[name].sample(int(c), target)
            ids_list.append(ids)
            lab_list.append(labels)
            ranges.append((name, int(c)))
            self.tokens_used[name] += int(c) * self.seq_len
        if not ids_list:   # 念のため
            top = self.names[int(np.argmax(self.weights))]
            ids, labels = self.samplers[top].sample(int(batch_size), target)
            self.last_sample_ranges = [(top, int(batch_size))]
            return ids, labels
        self.last_sample_ranges = ranges
        if len(ids_list) == 1 and ids_list[0].shape[0] == batch_size:
            return ids_list[0], lab_list[0]
        return torch.cat(ids_list, dim=0), torch.cat(lab_list, dim=0)

    # ------------------------------------------------------- v6 difficulty
    def update_difficulty(self, row_losses) -> int:
        """最後に sample() した行の per-row loss を各ソースの DifficultyBlockSampler に渡す。"""
        if not self.difficulty_sampling:
            return 0
        if hasattr(row_losses, "detach"):
            vals = row_losses.detach().float().reshape(-1)
        else:
            vals = torch.tensor([float(x) for x in row_losses], dtype=torch.float32)
        off = 0
        n_total = 0
        for name, c in self.last_sample_ranges:
            seg = vals[off:off + c]
            off += c
            ds = self.diff_samplers.get(name)
            if ds is not None and seg.numel() > 0:
                ds.last_rows = ds.last_rows[: c]
                n_total += ds.update(seg, rows=ds.last_rows)
        return n_total

    def flush_difficulty(self) -> int:
        """v9: update_every でためた難度更新の残りを反映する (学習終了 / checkpoint 保存時)。"""
        if not self.difficulty_sampling:
            return 0
        return sum(ds.flush() for ds in self.diff_samplers.values())

    def sync_difficulty_dist(self, device=None) -> int:
        if not self.difficulty_sampling:
            return 0
        out = 0
        for ds in self.diff_samplers.values():
            out += ds.sync_dist(device=device)
        return out

    def set_seq_len(self, seq_len: int) -> None:
        """v6 Progressive SeqLen: 全ソースのサンプラーと val バッチを新しい窓長に差し替える。"""
        seq_len = int(seq_len)
        if seq_len == self.seq_len:
            return
        self.seq_len = seq_len
        for name in self.names:
            self.samplers[name].set_seq_len(seq_len)
            arr = self.arrays[name]
            if arr.size >= 2 * seq_len:
                v1 = torch.from_numpy(arr[:seq_len].astype(np.int64)).unsqueeze(0)
                v2 = torch.from_numpy(arr[seq_len:2 * seq_len].astype(np.int64)).unsqueeze(0)
                self.val_batches[name] = (torch.cat([v1, v2], dim=0),
                                          torch.cat([v1, v2], dim=0).clone())

    # ------------------------------------------------------------------ update
    def update(self, val_losses: Dict[str, float], progress: Optional[float] = None) -> Dict[str, float]:
        """ソース別 val loss から新しい比率を計算して更新する。戻り値: {name: weight}

        progress が与えられ、curriculum=True のときはステージ配分を適用する。
        """
        cur = {n: float(val_losses[n]) for n in self.names if n in val_losses}
        if len(cur) < 2:
            if progress is not None and self.curriculum:
                self.apply_curriculum(progress)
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
        if progress is not None and self.curriculum:
            self.apply_curriculum(progress)
        self.prev_loss.update(cur)
        out = {n: float(w) for n, w in zip(self.names, self.weights.tolist())}
        self.history.append({"val_losses": dict(cur), "gains": dict(gains), "weights": out,
                             "progress": progress, "stage": self.last_stage})
        return out

    def set_weights_from_vector(self, vec) -> None:
        """DDP 同期用: 重みベクトル (list / np / tensor) をそのまま設定する。"""
        arr = np.asarray(vec.detach().cpu().numpy() if torch.is_tensor(vec) else vec, dtype=np.float64)
        if arr.size == len(self.names):
            arr = np.maximum(arr, 1e-9)
            self.weights = arr / arr.sum()

    def weights_tensor(self, device=None, dtype=torch.float64) -> torch.Tensor:
        return torch.tensor(self.weights.tolist(), dtype=dtype,
                            device=device if device is not None else self.device)

    def describe(self) -> str:
        return ", ".join(f"{n}={w:.3f}" for n, w in zip(self.names, self.weights.tolist()))
