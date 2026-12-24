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
    """G [m, n] (またはバッチ [..., m, n]) の極分解 U V^T（直交化）を Newton-Schulz 反復で近似する。

    v3: 先頭次元をバッチとしてまとめて反復する (bmm / baddbmm)。
        2D 入力は従来と完全に同じ計算で、3D 以上のパラメータは行列ごとに直交化する。
        a*X + B@X は addmm / baddbmm で 1 回のカーネルにまとめ、中間テンソルの生成を減らす。
    """
    if G.ndim < 2:
        raise AssertionError("Newton-Schulz は 2D 以上の行列用です")
    work_dtype = torch.bfloat16 if G.is_cuda else torch.float32
    X = G.to(work_dtype)
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.transpose(-1, -2).contiguous()
    if X.ndim == 2:
        X = X / (X.norm() + eps)
    else:
        norms = X.flatten(-2).norm(dim=-1)
        X = X / (norms.unsqueeze(-1).unsqueeze(-1) + eps)
    a, b, c = 3.4445, -4.7750, 2.0315
    if X.ndim == 2:
        for _ in range(int(steps)):
            A = X @ X.T
            B = torch.addmm(A * b, A, A, alpha=c)
            X = torch.addmm(X * a, B, X, alpha=1.0)
    else:
        for _ in range(int(steps)):
            A = torch.bmm(X, X.transpose(-1, -2))
            B = torch.baddbmm(A * b, A, A, alpha=c)
            X = torch.baddbmm(X * a, B, X, alpha=1.0)
    if transposed:
        X = X.transpose(-1, -2)
    return X


def is_muon_parameter(name: str, p: torch.Tensor) -> bool:
    """Muon を適用する 2D 隠れ層重みか（embedding / lm_head / router / norm / bias は除外）。

    v4: packed routed experts (``experts.gate_up`` / ``experts.down``) は [E, ...] の 3D だが、
    末尾 2 次元を 1 行列としてバッチ Newton-Schulz で直交化するので Muon 対象に含める。
    """
    if p.ndim == 3:
        lname = name.lower()
        return lname.endswith("experts.gate_up") or lname.endswith("experts.down")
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
                # foreach=True: 1 パラメータずつ step_t.item() を呼ぶ単体実装 (1 step に数百回の同期) を避ける
                try:
                    self._adamw = torch.optim.AdamW(adam_groups, lr=lr, betas=tuple(betas), eps=eps, foreach=True)
                except (TypeError, RuntimeError, ValueError):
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
                # 行列の縦横比に応じたスケール（fan-out / fan-in。バッチ付き 3D は末尾 2 次元）
                scale = math.sqrt(max(1.0, float(p.size(-2)) / float(p.size(-1))))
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

    # ------------------------------------------------------------ state_dict (v5 ⑨ 完全 Resume)
    def state_dict(self):
        """Muon state (momentum_buffer) + 委譲先 AdamW state の両方を保存する。"""
        sd = super().state_dict()
        sd["_adamw_state"] = self._adamw.state_dict() if self._adamw is not None else None
        return sd

    def load_state_dict(self, state_dict):
        sd = dict(state_dict)
        adam_sd = sd.pop("_adamw_state", None)
        super().load_state_dict(sd)
        if adam_sd is not None and self._adamw is not None:
            self._adamw.load_state_dict(adam_sd)
        if self._adamw is not None:
            adam_groups_out = [g for g in self.param_groups if not g.get("use_muon", False)]
            for g_out, g_in in zip(adam_groups_out, self._adamw.param_groups):
                g_in["lr"] = g_out["lr"]
                g_in["weight_decay"] = g_out.get("weight_decay", 0.0)
        return self


class HybridMuonAdamW(MuonAdamW):
    """互換用エイリアス。"""


# ---------------------------------------------------------------------------
# v8: 省メモリ AdamW（optimizer states を FP16/BF16 または 8-bit ブロック量子化で保持）
# ---------------------------------------------------------------------------
def quantize_state_int8(t: torch.Tensor, block_size: int = 256):
    """テンソルをブロック単位の対称 int8 量子化で (q int8, scales float32) にする。"""
    flat = t.detach().reshape(-1).float()
    n = flat.numel()
    bs = max(1, int(block_size))
    nblocks = (n + bs - 1) // bs
    pad = nblocks * bs - n
    if pad:
        flat = torch.cat([flat, flat.new_zeros(pad)])
    blocks = flat.view(nblocks, bs)
    absmax = blocks.abs().amax(dim=1).clamp(min=1e-12)
    scales = (absmax / 127.0).to(torch.float32)
    q = torch.round(blocks / scales.unsqueeze(1)).clamp(-127.0, 127.0).to(torch.int8)
    q = q.reshape(-1)[:n].reshape(t.shape)
    return q.contiguous(), scales.to(t.device).contiguous()


def dequantize_state_int8(q: torch.Tensor, scales: torch.Tensor, block_size: int = 256,
                          dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """quantize_state_int8 の逆変換 (元の形状に戻す)。"""
    shape = q.shape
    flat = q.reshape(-1)
    n = flat.numel()
    bs = max(1, int(block_size))
    nblocks = (n + bs - 1) // bs
    pad = nblocks * bs - n
    if pad:
        flat = torch.cat([flat, flat.new_zeros(pad, dtype=flat.dtype)])
    blocks = flat.view(nblocks, bs).float()
    out = blocks * scales.to(device=flat.device, dtype=torch.float32).unsqueeze(1)
    out = out.reshape(-1)[:n].reshape(shape)
    return out.to(dtype)


class LowMemoryAdamW(torch.optim.Optimizer):
    """v8: optimizer states (exp_avg / exp_avg_sq) を軽量に保持する AdamW。

    - bits=16: exp_avg / exp_avg_sq を bfloat16 で保存（範囲が広く underflow しにくい）
    - bits=8 : ブロック (既定 256 要素) ごとの対称 int8 量子化 + FP32 scale で保存
      （bitsandbytes 互換の発想の自前実装。追加依存なし・CPU/CUDA 共通）
    更新計算は FP32 で行い、更新後に軽量形式へ書き戻す。
    FP32 の標準 AdamW (8 bytes/param) に対し 16bit=4 bytes/param, 8bit≈2.05 bytes/param。

    0.25B (254M params) の例: 状態 2.03GB → 8bit で約 0.52GB (1.5GB 節約)。
    """

    def __init__(self, params, lr: float = 1e-3, betas=(0.9, 0.999), eps: float = 1e-8,
                 weight_decay: float = 0.0, bits: int = 8, block_size: int = 256):
        if int(bits) not in (8, 16):
            raise ValueError(f"LowMemoryAdamW bits must be 8 or 16 (got {bits!r})")
        self.bits = int(bits)
        self.block_size = int(block_size)
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    def _init_state(self, p: torch.Tensor) -> dict:
        st = self.state[p]
        if len(st) == 0:
            st["step"] = 0
            z = torch.zeros_like(p, dtype=torch.float32)
            if self.bits == 8:
                q, scales = quantize_state_int8(z, self.block_size)
                st["exp_avg"] = q
                st["exp_avg_scale"] = scales
                st["exp_avg_sq"] = q.clone()
                st["exp_avg_sq_scale"] = scales.clone()
            else:
                st["exp_avg"] = z.to(torch.bfloat16)
                st["exp_avg_sq"] = z.to(torch.bfloat16)
        return st

    def _load_exp(self, st: dict, key: str, scale_key: str) -> torch.Tensor:
        t = st[key]
        if self.bits == 8:
            out = dequantize_state_int8(t, st[scale_key], self.block_size, dtype=torch.float32)
            # exp_avg_sq は sqrt (RMS) で量子化保存しているので二乗して戻す
            # (v を直接 int8 にすると小さい値が 0 に丸められ sqrt(v) の逆数で発散しやすい)
            if key == "exp_avg_sq":
                out = out.clamp(min=0.0) ** 2
            return out
        return t.to(torch.float32)

    def _store_exp(self, st: dict, key: str, scale_key: str, t: torch.Tensor) -> None:
        if self.bits == 8:
            src = t.clamp(min=0.0).sqrt() if key == "exp_avg_sq" else t
            q, scales = quantize_state_int8(src, self.block_size)
            st[key] = q
            st[scale_key] = scales
        else:
            st[key] = t.to(torch.bfloat16)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            wd = float(group.get("weight_decay", 0.0))
            for p in group["params"]:
                g = p.grad
                if g is None:
                    continue
                if g.is_sparse:
                    g = g.to_dense()
                st = self._init_state(p)
                st["step"] += 1
                step = int(st["step"])
                bc1 = 1.0 - beta1 ** step
                bc2 = 1.0 - beta2 ** step
                g32 = g.float()
                m = self._load_exp(st, "exp_avg", "exp_avg_scale")
                v = self._load_exp(st, "exp_avg_sq", "exp_avg_sq_scale")
                m.mul_(beta1).add_(g32, alpha=1.0 - beta1)
                v.mul_(beta2).addcmul_(g32, g32, value=1.0 - beta2)
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                denom = (v.sqrt() / math.sqrt(bc2)).add_(eps)
                p.addcdiv_(m, denom, value=-lr / bc1)
                self._store_exp(st, "exp_avg", "exp_avg_scale", m)
                self._store_exp(st, "exp_avg_sq", "exp_avg_sq_scale", v)
        return loss

    def state_bytes(self) -> dict:
        """現在の optimizer state のメモリ量 (bytes) と tensor 数を返す。"""
        total = 0
        n_tensors = 0
        for st in self.state.values():
            for k, v in st.items():
                if torch.is_tensor(v):
                    total += v.numel() * v.element_size()
                    n_tensors += 1
        return {"bytes": int(total), "tensors": n_tensors, "bits": self.bits}

    @staticmethod
    def bytes_per_param(bits: int, block_size: int = 256) -> float:
        """1 パラメータあたりの optimizer state バイト数 (exp_avg + exp_avg_sq)。"""
        if int(bits) == 32:
            return 8.0
        if int(bits) == 16:
            return 4.0
        # int8 ×2 + 各ブロックの fp32 scale ×2 (block_size 要素ごと)
        return 2.0 + 2.0 * 4.0 / max(1, int(block_size))
