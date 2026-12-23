"""基本コンポーネント。

RMSNorm (FP32) / RotaryEmbedding (RoPE) / SwiGLU /
KouunAttention (GQA + QK-Norm + attention sink 1token + FA3 or SDPA fallback) /
KouunMamba2 (Mamba-2 SSD: mamba_ssm official 優先、未導入時は純粋 PyTorch chunked SSD fallback)
"""
from __future__ import annotations

import contextlib
import math
import warnings
from typing import TYPE_CHECKING, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

if TYPE_CHECKING:  # pragma: no cover
    from .config import KouunConfig


def autocast_disabled(device: torch.device):
    """autocast (mixed precision) を無効化する context manager。

    router / attention sink など「常に FP32 で厳密計算する」部分で使う。
    CPU のみの環境では no-op に近い（autocast が有効でないため）。
    """
    dev_type = "cpu"
    if isinstance(device, torch.device):
        if device.type == "cuda":
            dev_type = "cuda"
        elif device.type == "mps":
            dev_type = "mps"
        elif device.type == "xla":
            try:
                return torch.autocast(device_type="xla", enabled=False)
            except Exception:  # noqa: BLE001
                return contextlib.nullcontext()
    return torch.autocast(device_type=dev_type, enabled=False)


# ---------------------------------------------------------------------------
# 推論デコード用キャッシュ (KV / Mamba-2 conv+SSM 状態)
# ---------------------------------------------------------------------------
class AttentionCache:
    """GQA Attention の KV キャッシュ。[B, n_kv_heads, L, head_dim] を蓄積する。"""

    __slots__ = ("k", "v")

    def __init__(self):
        self.k = None
        self.v = None


class Mamba2Cache:
    """Mamba-2 の状態キャッシュ。conv_state: [B, conv_dim, d_conv-1], ssm_state: [B, H, P, N] (FP32)。"""

    __slots__ = ("conv_state", "ssm_state")

    def __init__(self):
        self.conv_state = None
        self.ssm_state = None


# ---- optional kernels ----
try:  # Mamba-2 公式実装 (mamba_ssm)
    from mamba_ssm import Mamba2 as _OfficialMamba2
    MAMBA_SSM_AVAILABLE = True
except Exception:  # noqa: BLE001
    _OfficialMamba2 = None
    MAMBA_SSM_AVAILABLE = False

try:  # FlashAttention v2 API
    from flash_attn import flash_attn_func as _flash_attn_v2_func
    FLASH_ATTN_V2_AVAILABLE = True
except Exception:  # noqa: BLE001
    _flash_attn_v2_func = None
    FLASH_ATTN_V2_AVAILABLE = False

try:  # FlashAttention v3 (sinks= 対応) / gpt-oss 系インターフェース
    from flash_attn_interface import flash_attn_func as _flash_attn_v3_func
    FLASH_ATTN_V3_AVAILABLE = True
except Exception:  # noqa: BLE001
    _flash_attn_v3_func = None
    FLASH_ATTN_V3_AVAILABLE = False

try:
    import safetensors  # noqa: F401
    SAFETENSORS_AVAILABLE = True
except Exception:  # noqa: BLE001
    SAFETENSORS_AVAILABLE = False


# ---------------------------------------------------------------------------
# RMSNorm (Pre-Norm, FP32 統計 & FP32 重み)
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    """RMSNorm: 統計と重みを FP32 で計算し、出力を入力 dtype に戻す。"""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        y = xf * rms * self.weight  # FP32
        return y.to(in_dtype)

    def extra_repr(self) -> str:
        return f"dim={self.dim}, eps={self.eps}, weight_dtype=float32"


# ---------------------------------------------------------------------------
# RoPE
# ---------------------------------------------------------------------------
def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class RotaryEmbedding(nn.Module):
    """RoPE (half-split 回転)。cos/sin は FP32 で計算する。"""

    def __init__(self, head_dim: int, theta: float = 10000.0):
        super().__init__()
        self.head_dim = head_dim
        self.theta = theta
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def cos_sin(self, seq_len: int, device: torch.device, offset: int = 0, dtype: torch.dtype = torch.float32
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        t = torch.arange(offset, offset + seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device))          # [T, head_dim/2]
        cos = torch.cat([freqs.cos(), freqs.cos()], dim=-1)        # [T, head_dim]
        sin = torch.cat([freqs.sin(), freqs.sin()], dim=-1)
        return cos.to(dtype), sin.to(dtype)

    @staticmethod
    def apply(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        # x: [B, H, T, D]; cos/sin: [T, D]
        cos = cos.unsqueeze(0).unsqueeze(0)
        sin = sin.unsqueeze(0).unsqueeze(0)
        return x * cos + _rotate_half(x) * sin


# ---------------------------------------------------------------------------
# SwiGLU expert (bias なし)
# ---------------------------------------------------------------------------
class SwiGLU(nn.Module):
    def __init__(self, d_model: int, ff_dim: int):
        super().__init__()
        self.d_model = d_model
        self.ff_dim = ff_dim
        self.gate_proj = nn.Linear(d_model, ff_dim, bias=False)
        self.up_proj = nn.Linear(d_model, ff_dim, bias=False)
        self.down_proj = nn.Linear(ff_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    def extra_repr(self) -> str:
        return f"d_model={self.d_model}, ff={self.ff_dim}"


# ---------------------------------------------------------------------------
# GQA Attention (RoPE + QK-Norm + attention sink 1 token)
# ---------------------------------------------------------------------------
class KouunAttention(nn.Module):
    """GQA attention。

    - RoPE, QK-Norm (per-head RMSNorm over head_dim, FP32)
    - attention sink: head ごとに 1 個の学習可能ロジット `sink_logits` を softmax 分母へ追加
      (sink は value=0 の仮想トークンとして寄与するため出力には足されず、確率質量だけ吸う)
    - 実装: FlashAttention-3 (sinks= 対応時) → 未導入/非対応なら PyTorch SDPA fallback
      (zero value の sink key を 1 本連結し additive mask で sink ロジットを注入。数値厳密)
    """

    def __init__(self, cfg: "KouunConfig"):
        super().__init__()
        self.cfg = cfg
        self.n_q_heads = cfg.n_q_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.n_rep = self.n_q_heads // self.n_kv_heads
        self.n_sink = cfg.attention_sink_tokens  # 1 トークン

        self.q_proj = nn.Linear(cfg.d_model, cfg.n_q_heads * cfg.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_q_heads * cfg.head_dim, cfg.d_model, bias=False)

        self.q_norm = RMSNorm(cfg.head_dim, cfg.eps) if cfg.qk_norm else None
        self.k_norm = RMSNorm(cfg.head_dim, cfg.eps) if cfg.qk_norm else None

        # attention sink: 1 token = head ごとに学習可能なロジット 1 個
        self.sink_logits = nn.Parameter(torch.zeros(cfg.n_q_heads, dtype=torch.float32))

        self.rotary = RotaryEmbedding(cfg.head_dim, cfg.rope_theta)

        # 実装選択
        impl = cfg.attn_impl
        if impl == "auto":
            impl = "flash_attn" if FLASH_ATTN_V3_AVAILABLE else "sdpa"
        elif impl == "flash_attn" and not FLASH_ATTN_V3_AVAILABLE:
            warnings.warn("flash_attn (sinks 対応) が利用できないため SDPA fallback を使います")
            impl = "sdpa"
        self.impl = impl
        self._sink_mask_cache = {}

    # ------------------------------------------------------------------ mask
    def _sink_base_mask(self, T: int, device: torch.device) -> torch.Tensor:
        """[1, 1, T, T+1]: キー 0..T-1 は causal、最後の列 T は sink 用に常に 0。"""
        key = (T, str(device))
        if key in self._sink_mask_cache:
            return self._sink_mask_cache[key]
        neg_inf = torch.tensor(float("-inf"), dtype=torch.float32, device=device)
        bias = torch.full((T, T + 1), float("-inf"), dtype=torch.float32, device=device)
        rows = torch.arange(T, device=device).unsqueeze(1)
        cols = torch.arange(T, device=device).unsqueeze(0)
        causal_ok = cols <= rows  # [T, T]
        bias[:, :T] = torch.where(causal_ok, torch.zeros((), dtype=torch.float32, device=device), neg_inf)
        bias[:, T] = 0.0
        mask = bias.view(1, 1, T, T + 1)
        if len(self._sink_mask_cache) > 4:
            self._sink_mask_cache.clear()
        self._sink_mask_cache[key] = mask
        return mask

    # ------------------------------------------------------------ attention
    def _attend_sdpa_sink(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """PyTorch SDPA fallback。sink を zero-value key として分母に厳密に含める。"""
        B, H, T, D = q.shape
        kf = k.repeat_interleave(self.n_rep, dim=1).float()
        vf = v.repeat_interleave(self.n_rep, dim=1).float()
        qf = q.float()
        # sink: value 0 の仮想キー (head ごとに n_sink 本)
        s = self.n_sink
        zeros_k = torch.zeros(B, H, s, D, device=q.device, dtype=torch.float32)
        zeros_v = torch.zeros(B, H, s, D, device=q.device, dtype=torch.float32)
        k_aug = torch.cat([kf, zeros_k], dim=2)   # [B,H,T+s,D]
        v_aug = torch.cat([vf, zeros_v], dim=2)
        # causal + sink 列バイアス
        base = self._sink_base_mask(T, q.device)  # [1,1,T,T+1]
        if s == 1:
            sink_col = torch.zeros(1, H, 1, T + 1, device=q.device, dtype=torch.float32)
            sink_col[..., -1] = self.sink_logits.float().view(1, H, 1)
            mask = (base + sink_col).expand(B, H, T, T + 1)
        else:  # 将来 sink を複数にした場合（先頭 n_sink 列を使う）
            base = base[..., :T]
            extra = self.sink_logits.float().view(1, H, 1, 1).expand(B, H, T, s)
            mask = torch.cat([base.expand(B, H, T, T), extra], dim=-1)
        # sink を含む softmax 分母は FP32 のまま計算する (autocast の fp16/bf16 化を避ける)
        with autocast_disabled(q.device):
            out = F.scaled_dot_product_attention(qf, k_aug, v_aug, attn_mask=mask, scale=1.0 / math.sqrt(D))
        return out.to(q.dtype)

    def _attend_flash_attn(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """FlashAttention v3 (sinks= 対応)。q:[B,Hq,T,D], k/v:[B,Hkv,T,D]。"""
        qf = q.transpose(1, 2)
        kf = k.transpose(1, 2)
        vf = v.transpose(1, 2)
        out = _flash_attn_v3_func(
            qf, kf, vf, causal=True, sinks=self.sink_logits.float().contiguous(),
        )
        return out.transpose(1, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_q_heads, self.head_dim).transpose(1, 2)   # [B,Hq,T,D]
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)  # [B,Hkv,T,D]
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        cos, sin = self.rotary.cos_sin(T, x.device, dtype=torch.float32)
        q = self.rotary.apply(q.float(), cos, sin).to(v.dtype)
        k = self.rotary.apply(k.float(), cos, sin).to(v.dtype)

        if self.impl == "flash_attn":
            try:
                out = self._attend_flash_attn(q, k, v)
            except Exception as e:  # noqa: BLE001
                warnings.warn(f"flash_attn forward に失敗したため SDPA fallback を使用: {e}")
                out = self._attend_sdpa_sink(q, k, v)
        else:
            out = self._attend_sdpa_sink(q, k, v)

        out = out.transpose(1, 2).contiguous().view(B, T, self.n_q_heads * self.head_dim)
        return self.o_proj(out)

    # ------------------------------------------------------- cached decode
    def _attend_sdpa_sink_cached(self, q: torch.Tensor, k_all: torch.Tensor, v_all: torch.Tensor,
                                 past_len: int) -> torch.Tensor:
        """キャッシュ済み K/V 全体に対する SDPA。q:[B,Hq,Tq,D], k_all/v_all:[B,Hkv,L,D]。

        L = past_len + Tq。causal (past オフセット付き) + attention sink 列を FP32 で厳密に適用する。
        """
        B, H, Tq, D = q.shape
        L = k_all.shape[2]
        s = self.n_sink
        kf = k_all.repeat_interleave(self.n_rep, dim=1).float()
        vf = v_all.repeat_interleave(self.n_rep, dim=1).float()
        qf = q.float()
        zeros_k = torch.zeros(B, H, s, D, device=q.device, dtype=torch.float32)
        zeros_v = torch.zeros(B, H, s, D, device=q.device, dtype=torch.float32)
        k_aug = torch.cat([kf, zeros_k], dim=2)   # [B,H,L+s,D]
        v_aug = torch.cat([vf, zeros_v], dim=2)
        K = L + s
        neg_inf = torch.tensor(float("-inf"), dtype=torch.float32, device=q.device)
        zero = torch.zeros((), dtype=torch.float32, device=q.device)
        base = torch.zeros(Tq, K, device=q.device, dtype=torch.float32)
        cols = torch.arange(L, device=q.device).unsqueeze(0)                        # [1, L]
        rows = torch.arange(past_len, past_len + Tq, device=q.device).unsqueeze(1)  # [Tq, 1]
        base[:, :L] = torch.where(cols <= rows, zero, neg_inf)
        sink_add = torch.zeros(1, H, 1, K, device=q.device, dtype=torch.float32)
        sink_add[..., L:] = self.sink_logits.float().view(1, H, 1, s)
        mask = (base.view(1, 1, Tq, K) + sink_add).expand(B, H, Tq, K)
        with autocast_disabled(q.device):
            out = F.scaled_dot_product_attention(qf, k_aug, v_aug, attn_mask=mask,
                                                 scale=1.0 / math.sqrt(D))
        return out.to(q.dtype)

    def forward_with_cache(self, x: torch.Tensor, cache: AttentionCache,
                           past_len: int) -> torch.Tensor:
        """KV キャッシュ付き forward (prefill / 1 トークン decode 共通)。"""
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_q_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        cos, sin = self.rotary.cos_sin(T, x.device, offset=past_len, dtype=torch.float32)
        q = self.rotary.apply(q.float(), cos, sin).to(v.dtype)
        k = self.rotary.apply(k.float(), cos, sin).to(v.dtype)
        if cache.k is None:
            cache.k = k
            cache.v = v
        else:
            cache.k = torch.cat([cache.k, k], dim=2)
            cache.v = torch.cat([cache.v, v], dim=2)
        out = self._attend_sdpa_sink_cached(q, cache.k, cache.v, past_len)
        out = out.transpose(1, 2).contiguous().view(B, T, self.n_q_heads * self.head_dim)
        return self.o_proj(out)

    def extra_repr(self) -> str:
        return (f"n_q={self.n_q_heads}, n_kv={self.n_kv_heads}, head_dim={self.head_dim}, "
                f"sink={self.n_sink}/head, qk_norm={self.q_norm is not None}, impl={self.impl}")


# ---------------------------------------------------------------------------
# Mamba-2 (SSD) — 純粋 PyTorch fallback
# ---------------------------------------------------------------------------
class RMSNormGated(nn.Module):
    """Mamba-2 の gated RMSNorm: norm(y) * silu(z)。FP32 統計・FP32 重み。"""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        in_dtype = y.dtype
        yf = y.float()
        yf = yf * torch.rsqrt(yf.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight
        yf = yf * F.silu(z.float())
        return yf.to(in_dtype)


def ssd_sequential_reference(x: torch.Tensor, dt: torch.Tensor, Bm: torch.Tensor, Cm: torch.Tensor,
                             A: torch.Tensor, D: torch.Tensor, ngroups: int = 1) -> torch.Tensor:
    """検証用の素朴な逐次再帰 (O(T)):
       h_t = exp(dt_t * A_h) * h_{t-1} + dt_t * x_t B_t^T
       y_t = C_t h_t + D_h x_t
    x: [B,T,H,P], dt: [B,T,H], Bm/Cm: [B,T,G,N], A: [H] (negative), D: [H]
    """
    B, T, H, P = x.shape
    N = Bm.shape[-1]
    Bm = Bm.reshape(B, T, ngroups, N)
    Cm = Cm.reshape(B, T, ngroups, N)
    rep = H // ngroups
    Bx = Bm.repeat_interleave(rep, dim=2)  # [B,T,H,N]
    Cx = Cm.repeat_interleave(rep, dim=2)
    h = x.new_zeros(B, H, P, Bm.shape[-1])
    ys = []
    for t in range(T):
        a = torch.exp(dt[:, t, :] * A.view(1, H)).view(B, H, 1, 1)
        xt = x[:, t]                    # [B,H,P]
        Bt = Bx[:, t]                   # [B,H,N]
        h = a * h + (dt[:, t, :].view(B, H, 1, 1) * xt.unsqueeze(-1) * Bt.unsqueeze(2))
        yt = torch.einsum("bhpn,bhn->bhp", h, Cx[:, t]) + D.view(1, H, 1) * xt
        ys.append(yt)
    return torch.stack(ys, dim=1)


def ssd_chunked(x: torch.Tensor, dt: torch.Tensor, Bm: torch.Tensor, Cm: torch.Tensor,
                A: torch.Tensor, D: torch.Tensor, chunk_size: int = 64, ngroups: int = 1) -> torch.Tensor:
    """純粋 PyTorch の Mamba-2 SSD (chunked scan)。上の逐次再帰と数値的に等価。

    x: [B,T,H,P]  dt: [B,T,H] (FP32, >0)  Bm/Cm: [B,T,G,N]  A: [H] (<0)  D: [H]
    """
    B, T, H, P = x.shape
    N = Bm.shape[-1]
    G = ngroups
    rep = H // G
    orig_dtype = x.dtype
    xx_all = x.float()
    dt_all = dt.float()
    Bm_f = Bm.reshape(B, T, G, N).float()
    Cm_f = Cm.reshape(B, T, G, N).float()

    pad = (-T) % chunk_size
    if pad:
        xx_all = F.pad(xx_all, (0, 0, 0, 0, 0, pad))
        dt_all = F.pad(dt_all, (0, 0, 0, pad))
        Bm_f = F.pad(Bm_f, (0, 0, 0, 0, 0, pad))
        Cm_f = F.pad(Cm_f, (0, 0, 0, 0, 0, pad))
    L = T + pad
    Q = chunk_size
    nc = L // Q

    xx = xx_all.permute(0, 2, 1, 3).contiguous().view(B, H, nc, Q, P)        # [B,H,C,Q,P]
    dd = dt_all.permute(0, 2, 1).contiguous().view(B, H, nc, Q)              # [B,H,C,Q]
    BB = Bm_f.reshape(B, nc, Q, G, N).permute(0, 3, 1, 2, 4).repeat_interleave(rep, dim=1)  # [B,H,C,Q,N]
    CC = Cm_f.reshape(B, nc, Q, G, N).permute(0, 3, 1, 2, 4).repeat_interleave(rep, dim=1)

    dA = dd * A.view(1, H, 1, 1)                 # [B,H,C,Q]  (<= 0)
    dA_cs = dA.cumsum(dim=-1)                    # [B,H,C,Q]

    # --- intra-chunk ---
    tril = torch.tril(torch.ones(Q, Q, dtype=torch.bool, device=x.device))
    diff = dA_cs.unsqueeze(-1) - dA_cs.unsqueeze(-2)      # [B,H,C,Q,Q]  diff[i,j]
    decay = torch.exp(diff.clamp(max=0.0)) * tril
    CB = torch.einsum("b h c i n, b h c j n -> b h c i j", CC, BB)  # C_i · B_j
    w = CB * decay * dd.unsqueeze(-2)                     # × Δ_j
    y_diag = torch.einsum("b h c i j, b h c j p -> b h c i p", w, xx)

    # --- chunk state ---
    decay_end = torch.exp(dA_cs[..., -1:] - dA_cs)        # [B,H,C,Q]
    x_scaled = xx * (dd * decay_end).unsqueeze(-1)        # [B,H,C,Q,P]
    S = torch.einsum("b h c j p, b h c j n -> b h c p n", x_scaled, BB)  # [B,H,C,P,N]

    # --- states entering each chunk (chunk 間の prefix scan) ---
    chunk_log = dA_cs[..., -1]                            # [B,H,C]
    cum = torch.cumsum(chunk_log, dim=-1)
    # h_prev[c] = chunk c-1 終了時点の状態なので、累積は c-1 まで (cum_prev[c] = cum[c-1])
    cum_prev = torch.cat([torch.zeros_like(cum[..., :1]), cum[..., :-1]], dim=-1)
    cdiff = cum_prev.unsqueeze(-1) - cum.unsqueeze(-2)    # [B,H,C,C] (c, c') = Σ_{k=c'+1..c-1} chunk_log[k]
    cmask = torch.tril(torch.ones(nc, nc, dtype=torch.bool, device=x.device), diagonal=-1)
    cmat = torch.exp(cdiff.clamp(max=0.0)) * cmask
    S_prev = torch.einsum("b h c d, b h d p n -> b h c p n", cmat, S)     # [B,H,C,P,N]

    # --- off-chunk output ---
    y_off = torch.einsum("b h c i n, b h c p n -> b h c i p", CC, S_prev) * torch.exp(dA_cs).unsqueeze(-1)
    y = y_diag + y_off + xx * D.view(1, H, 1, 1, 1)

    y = y.permute(0, 2, 3, 1, 4).contiguous().view(B, L, H, P)[:, :T]
    return y.to(orig_dtype)


class KouunMamba2(nn.Module):
    """Mamba-2 (SSD) ミキサー。`mamba_ssm` 公式実装を優先し、未導入時は純粋 PyTorch fallback。

    設計書仕様: d_state=128, headdim=64, d_conv=4, expand=2 (d_inner=1024, nheads=16), ngroups=1
    fallback のパラメータ構成は設計カウントと一致:
      in_proj [d_model, 2*d_inner + 2*ngroups*d_state + nheads]
      conv1d (depthwise, kernel=d_conv, bias) on xBC = d_inner + 2*ngroups*d_state
      dt_bias/A_log/D (各 nheads, FP32) + gated RMSNorm (d_inner, FP32) + out_proj [d_inner, d_model]
    """

    supports_cache = True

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
        self.chunk_size = cfg.ssm_chunk_size
        self.d_in_proj = 2 * self.d_inner + 2 * self.ngroups * self.d_state + self.nheads
        self.conv_dim = self.d_inner + 2 * self.ngroups * self.d_state

        self.impl = "torch"
        if cfg.ssm_impl in ("auto", "mamba_ssm"):
            if MAMBA_SSM_AVAILABLE:
                try:
                    self.official = _OfficialMamba2(
                        d_model=cfg.d_model,
                        d_state=cfg.d_state,
                        d_conv=cfg.d_conv,
                        expand=cfg.expand,
                        headdim=cfg.ssm_headdim,
                        ngroups=cfg.ngroups,
                        chunk_size=cfg.ssm_chunk_size,
                        bias=False,
                        conv_bias=True,
                    )
                    self.impl = "mamba_ssm"
                    return
                except Exception as e:  # noqa: BLE001
                    warnings.warn(f"mamba_ssm Mamba2 の初期化に失敗したため PyTorch fallback を使用: {e}")
            elif cfg.ssm_impl == "mamba_ssm":
                warnings.warn("mamba_ssm が利用できないため PyTorch fallback を使用します")

        # ---- pure PyTorch fallback parameters ----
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
        self._init_ssm_parameters()

    @torch.no_grad()
    def _init_ssm_parameters(self) -> None:
        # dt_bias: inverse softplus of uniform(dt_min, dt_max)
        dt_min, dt_max = 1e-3, 1e-1
        dt = torch.exp(torch.empty(self.nheads, dtype=torch.float32).uniform_(math.log(dt_min), math.log(dt_max)))
        self.dt_bias.copy_(dt + torch.log(-torch.expm1(-dt)))
        # A_log: Mamba-2 のスカラー A (head ごと)。log(1..d_state) の平均で初期化
        a_init = torch.log(torch.arange(1, self.d_state + 1, dtype=torch.float32)).mean()
        self.A_log.fill_(float(a_init))
        self.D.fill_(1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.impl == "mamba_ssm":
            return self.official(x)

        B, T, _ = x.shape
        proj = self.in_proj(x)  # [B,T,d_in_proj]
        z, xBC, dt = torch.split(proj, [self.d_inner, self.conv_dim, self.nheads], dim=-1)

        # depthwise conv on xBC (followed by SiLU), slice back to T
        xBC = self.conv1d(xBC.transpose(1, 2))[:, :, :T].transpose(1, 2)
        xBC = F.silu(xBC)
        xs, Bm, Cm = torch.split(xBC, [self.d_inner, self.ngroups * self.d_state, self.ngroups * self.d_state], dim=-1)

        dtf = F.softplus(dt.float() + self.dt_bias)                # [B,T,H] FP32
        A = -torch.exp(self.A_log.float())                         # [H] negative
        xh = xs.view(B, T, self.nheads, self.headdim).float()      # [B,T,H,P]
        y = ssd_chunked(xh, dtf, Bm, Cm, A, self.D.float(),
                        chunk_size=self.chunk_size, ngroups=self.ngroups)  # [B,T,H,P] fp32
        y = y.to(x.dtype).reshape(B, T, self.d_inner)
        y = self.norm(y, z)
        return self.out_proj(y)

    # ------------------------------------------------------- cached decode
    def _forward_prefill_cached(self, x: torch.Tensor, cache: Mamba2Cache) -> torch.Tensor:
        """T>=1 の prefill (既存キャッシュがあればその続きから)。中心状態 (conv / SSM) を更新する。"""
        B, T, _ = x.shape
        proj = self.in_proj(x)  # [B,T,d_in_proj]
        z, xBC_raw, dt = torch.split(proj, [self.d_inner, self.conv_dim, self.nheads], dim=-1)
        raw_t = xBC_raw.transpose(1, 2)  # [B, C, T]
        m = self.d_conv - 1
        if m > 0:
            if cache.conv_state is None:
                conv_state = raw_t.new_zeros(B, self.conv_dim, m)
            else:
                conv_state = cache.conv_state.to(dtype=raw_t.dtype)
            conv_in = torch.cat([conv_state, raw_t], dim=-1)      # [B,C,m+T]
            xBC_conv = F.conv1d(conv_in, self.conv1d.weight, self.conv1d.bias,
                                groups=self.conv_dim).transpose(1, 2)  # [B,T,C] (長さ T)
            cache.conv_state = conv_in[:, :, -m:].contiguous()
        else:
            xBC_conv = F.conv1d(raw_t, self.conv1d.weight, self.conv1d.bias,
                                groups=self.conv_dim).transpose(1, 2)
        xBC_act = F.silu(xBC_conv)
        xs, Bm, Cm = torch.split(
            xBC_act, [self.d_inner, self.ngroups * self.d_state, self.ngroups * self.d_state], dim=-1
        )
        dtf = F.softplus(dt.float() + self.dt_bias)                # [B,T,H] FP32
        A = -torch.exp(self.A_log.float())                         # [H] negative
        xh = xs.view(B, T, self.nheads, self.headdim).float()      # [B,T,H,P]
        y = ssd_chunked(xh, dtf, Bm, Cm, A, self.D.float(),
                        chunk_size=self.chunk_size, ngroups=self.ngroups)  # [B,T,H,P] fp32 (局所)

        H = self.nheads
        G = self.ngroups
        rep = H // G
        Ns = self.d_state
        Bx = Bm.reshape(B, T, G, Ns).float().repeat_interleave(rep, dim=2)  # [B,T,H,N]
        Cx = Cm.reshape(B, T, G, Ns).float().repeat_interleave(rep, dim=2)
        dA = dtf * A.view(1, 1, H)
        cum = torch.cumsum(dA, dim=1)                              # [B,T,H]
        h_prev = cache.ssm_state
        if h_prev is not None:
            # 既存状態 h_prev からの寄与: y_t += C_t · (exp(cum_t) h_prev)
            decay = torch.exp(cum.clamp(max=0.0))
            y = y + torch.einsum("bthn,bhpn->bthp", Cx, h_prev) * decay.unsqueeze(-1)
        # ---- 新しい SSM 状態: h_T-1 = exp(cum_last) h_prev + Σ_t exp(cum_last - cum_t) dt_t x_t⊗B_t ----
        decay_last = torch.exp(cum[:, -1:, :].clamp(max=0.0))         # [B,1,H]
        decay_to_end = torch.exp((cum[:, -1:, :] - cum).clamp(max=0.0))
        w = decay_to_end * dtf                                         # [B,T,H]
        h_local = torch.einsum("bth,bthp,bthn->bhpn", w, xh, Bx)      # [B,H,P,N]
        if h_prev is not None:
            h = h_local + decay_last.transpose(1, 2).view(B, H, 1, 1) * h_prev
        else:
            h = h_local
        cache.ssm_state = h.contiguous()

        y = y.to(x.dtype).reshape(B, T, self.d_inner)
        y = self.norm(y, z)
        return self.out_proj(y)

    def _forward_step_cached(self, x: torch.Tensor, cache: Mamba2Cache) -> torch.Tensor:
        """1 トークン分の再帰更新 (O(1))。x: [B,1,D]。"""
        B, T, _ = x.shape
        proj = self.in_proj(x)
        z, xBC_raw, dt = torch.split(proj, [self.d_inner, self.conv_dim, self.nheads], dim=-1)
        raw_t = xBC_raw.transpose(1, 2)  # [B,C,1]
        if cache.conv_state is None and self.d_conv > 1:
            cache.conv_state = torch.zeros(B, self.conv_dim, self.d_conv - 1,
                                           device=x.device, dtype=raw_t.dtype)
        if cache.ssm_state is None:
            cache.ssm_state = torch.zeros(B, self.nheads, self.headdim, self.d_state,
                                          device=x.device, dtype=torch.float32)
        if self.d_conv > 1:
            cat = torch.cat([cache.conv_state, raw_t], dim=-1)  # [B,C,d_conv]
            conv_out = F.conv1d(cat, self.conv1d.weight, self.conv1d.bias, groups=self.conv_dim)
            cache.conv_state = cat[:, :, 1:].contiguous()
        else:
            conv_out = F.conv1d(raw_t, self.conv1d.weight, self.conv1d.bias, groups=self.conv_dim)
        xBC_act = F.silu(conv_out).transpose(1, 2)  # [B,1,C]
        xs, Bm, Cm = torch.split(
            xBC_act, [self.d_inner, self.ngroups * self.d_state, self.ngroups * self.d_state], dim=-1
        )
        dtf = F.softplus(dt.float() + self.dt_bias)                # [B,1,H]
        A = -torch.exp(self.A_log.float())                         # [H]
        H = self.nheads
        P = self.headdim
        G = self.ngroups
        Ns = self.d_state
        rep = H // G
        xh = xs.view(B, 1, H, P).float()                           # [B,1,H,P]
        Bx = Bm.float().view(B, 1, G, Ns).repeat_interleave(rep, dim=2)  # [B,1,H,N]
        Cx = Cm.float().view(B, 1, G, Ns).repeat_interleave(rep, dim=2)
        dt1 = dtf[:, 0]                                            # [B,H]
        a = torch.exp(dt1 * A.view(1, H)).view(B, H, 1, 1)
        xt = xh[:, 0]                                              # [B,H,P]
        h = a * cache.ssm_state + (dt1.view(B, H, 1, 1) * xt.unsqueeze(-1) * Bx[:, 0].unsqueeze(2))
        cache.ssm_state = h.contiguous()
        y = torch.einsum("bhpn,bhn->bhp", h, Cx[:, 0]) + self.D.float().view(1, H, 1) * xt
        y = y.to(x.dtype).reshape(B, 1, self.d_inner)
        y = self.norm(y, z)
        return self.out_proj(y)

    def forward_with_cache(self, x: torch.Tensor, cache: Mamba2Cache) -> torch.Tensor:
        if self.impl != "torch":
            raise NotImplementedError(
                "cached decode は pure-PyTorch SSM (ssm_impl='torch') のみ対応しています "
                f"(現在の impl={self.impl})"
            )
        if x.shape[1] == 1 and cache.ssm_state is not None:
            return self._forward_step_cached(x, cache)
        return self._forward_prefill_cached(x, cache)

    def extra_repr(self) -> str:
        return (f"d_model={self.d_model}, d_inner={self.d_inner}, nheads={self.nheads}, "
                f"headdim={self.headdim}, d_state={self.d_state}, d_conv={self.d_conv}, "
                f"ngroups={self.ngroups}, impl={self.impl}")
