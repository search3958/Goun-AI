"""基本コンポーネント。

RMSNorm (FP32) / RotaryEmbedding (RoPE) / SwiGLU /
KouunAttention (GQA + QK-Norm + attention sink 1token + FA3 or SDPA fallback) /
KouunMamba2 (Mamba-2 SSD: mamba_ssm official 優先、未導入時は純粋 PyTorch chunked SSD fallback)
"""
from __future__ import annotations

import contextlib
import inspect
import math
import warnings
from typing import TYPE_CHECKING, Optional, Tuple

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

# SDPA の enable_gqa 対応 (PyTorch >= 2.5)。対応していれば K/V を head 数ぶん repeat しない。
try:
    _SDPA_SUPPORTS_GQA = "enable_gqa" in inspect.signature(F.scaled_dot_product_attention).parameters
except (TypeError, ValueError):  # pragma: no cover
    _SDPA_SUPPORTS_GQA = False

# v6.1: 融合 RMSNorm (F.rms_norm) の可用性と、層をまたいで共有する表キャッシュ
_HAS_F_RMSNORM = hasattr(F, "rms_norm")
_ROPE_TABLE_CACHE: dict = {}
_SINK_BASE_MASK_CACHE: dict = {}
# doc_ids は 1 回の forward で全 Attention 層 (+ MTP) に同じテンソルが渡されるので、
# オブジェクト同一性 (is) で判定して Boundary Mask の再構築をスキップする (同期ゼロ)。
_SINK_DOC_MASK_CACHE: dict = {"ids": None, "dtype": None, "mask": None}
# v9: 小さなスカラー定数 (0 / -inf / 1 など) を (dtype, device) ごとに 1 回だけ作って共有する。
#     毎 forward の torch.tensor(..., device=cuda) は小さな H2D 転送になるため、起動時に 1 回で済ませる。
_SCALAR_CACHE: dict = {}


def _is_compiling() -> bool:
    """torch.compile (Dynamo) のトレース中かどうか。"""
    try:
        return bool(torch.compiler.is_compiling())
    except Exception:  # noqa: BLE001
        return False


def cached_scalar(value: float, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """0 次元スカラー定数をキャッシュして返す (v9: 小 H2D 撤去)。compile 中はキャッシュを触らず新規作成。"""
    if _is_compiling():
        return torch.tensor(float(value), dtype=dtype, device=device)
    key = (float(value), str(device), str(dtype))
    t = _SCALAR_CACHE.get(key)
    if t is None:
        with _normal_tensor_ctx():
            t = torch.tensor(float(value), dtype=dtype, device=device)
        if len(_SCALAR_CACHE) > 64:
            _SCALAR_CACHE.clear()
        _SCALAR_CACHE[key] = t
    return t


def _normal_tensor_ctx():
    """推論 (inference_mode) 中に作ったキャッシュ表を学習の autograd でも使える普通のテンソルにする。"""
    try:
        return torch.inference_mode(False)
    except Exception:  # noqa: BLE001
        return contextlib.nullcontext()

try:
    import safetensors  # noqa: F401
    SAFETENSORS_AVAILABLE = True
except Exception:  # noqa: BLE001
    SAFETENSORS_AVAILABLE = False


# ---------------------------------------------------------------------------
# RMSNorm (Pre-Norm, FP32 統計 & FP32 重み)
# ---------------------------------------------------------------------------
def _sdpa_call(q, k, v, mask, scale, gqa: bool):
    if gqa and _SDPA_SUPPORTS_GQA:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale, enable_gqa=True)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale)


class RMSNorm(nn.Module):
    """RMSNorm: 統計と重みを FP32 で計算し、出力を入力 dtype に戻す。

    v6.1: ``F.rms_norm`` (PyTorch >= 2.4 の融合カーネル) が使えるなら自動で使う
    (pow/mean/rsqrt/mul の中間テンソルを削減)。使えない環境では従来の手書き式へ fallback。
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    @staticmethod
    def uses_fused_norm() -> bool:
        return bool(_HAS_F_RMSNORM)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight
        if _HAS_F_RMSNORM:
            if x.dtype == torch.float32 and w.dtype == torch.float32:
                return F.rms_norm(x, (self.dim,), w, self.eps)
            xf = x if x.dtype == torch.float32 else x.float()
            y = F.rms_norm(xf, (self.dim,), w, self.eps)
            return y if y.dtype == x.dtype else y.to(x.dtype)
        xf = x if x.dtype == torch.float32 else x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        # 小さい weight [D] 側を先に掛けて、大きい中間テンソルを 1 枚減らす
        y = xf * (rms * w)  # FP32
        return y if y.dtype == x.dtype else y.to(x.dtype)

    def extra_repr(self) -> str:
        return f"dim={self.dim}, eps={self.eps}, weight_dtype=float32"


# ---------------------------------------------------------------------------
# RoPE
# ---------------------------------------------------------------------------
def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class RotaryEmbedding(nn.Module):
    """RoPE (half-split 回転)。cos/sin は FP32 で計算し、(device, dtype) ごとに表をキャッシュする。

    v6.1: 表のキャッシュをモジュール全体で共有する (同じ head_dim/theta の層は同一テンソルを
    使うので、4 層分の重複構築をゼロにし、毎 forward の再計算も起きない)。
    """

    def __init__(self, head_dim: int, theta: float = 10000.0):
        super().__init__()
        self.head_dim = head_dim
        self.theta = theta
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _build_table(self, length: int, device: torch.device, dtype: torch.dtype):
        t = torch.arange(length, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device))          # [L, head_dim/2]
        cos = torch.cat([freqs.cos(), freqs.cos()], dim=-1)        # [L, head_dim]
        sin = torch.cat([freqs.sin(), freqs.sin()], dim=-1)
        if dtype != torch.float32:
            cos = cos.to(dtype)
            sin = sin.to(dtype)
        return cos, sin

    def cos_sin(self, seq_len: int, device: torch.device, offset: int = 0, dtype: torch.dtype = torch.float32
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        need = int(offset) + int(seq_len)
        key = (int(self.head_dim), float(self.theta), str(device), str(dtype))
        entry = _ROPE_TABLE_CACHE.get(key)
        if entry is None or entry[2] < need:
            length = 256
            while length < need:
                length *= 2
            with _normal_tensor_ctx():
                cos, sin = self._build_table(length, device, dtype)
            entry = (cos, sin, length)
            if len(_ROPE_TABLE_CACHE) > 32:
                _ROPE_TABLE_CACHE.clear()
            _ROPE_TABLE_CACHE[key] = entry
        cos, sin = entry[0], entry[1]
        return cos[offset:offset + seq_len], sin[offset:offset + seq_len]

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
        # v9: optional sliding window (0 = full causal)
        self.window = int(getattr(cfg, "attn_window", 0) or 0)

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
    def _sink_base_mask(self, T: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """[1, 1, T, T+1]: キー 0..T-1 は causal (window>0 なら直近 window のみ)、最後の列 T は sink 用に常に 0。

        v6.1: キャッシュをモジュール全体で共有し、同じ T の層をまたいでマスク生成を 1 回にする。
        v9: sliding window (`attn_window`) と compile 対応。compile トレース中はグローバル
        キャッシュを書き換えずにその場で構築する (graph break 防止)。
        """
        window = int(self.window)
        key = (int(T), str(device), str(dtype), window)
        if not _is_compiling():
            cached = _SINK_BASE_MASK_CACHE.get(key)
            if cached is not None:
                return cached
        with _normal_tensor_ctx():
            neg_inf = cached_scalar(float("-inf"), device, torch.float32)
            zero = cached_scalar(0.0, device, torch.float32)
            rows = torch.arange(T, device=device).unsqueeze(1)
            cols = torch.arange(T, device=device).unsqueeze(0)
            causal_ok = cols <= rows  # [T, T]
            if window > 0:
                causal_ok = causal_ok & ((rows - cols) < window)
            bias_tt = torch.where(causal_ok, zero, neg_inf).to(torch.float32)      # [T, T]
            sink_zero = torch.zeros(T, 1, dtype=torch.float32, device=device)
            bias = torch.cat([bias_tt, sink_zero], dim=1)                           # [T, T+1]
            mask = bias.view(1, 1, T, T + 1)
            if dtype != torch.float32:
                mask = mask.to(dtype)
        if not _is_compiling():
            if len(_SINK_BASE_MASK_CACHE) > 16:
                _SINK_BASE_MASK_CACHE.clear()
            _SINK_BASE_MASK_CACHE[key] = mask
        return mask

    def _gqa_kv(self, k: torch.Tensor, v: torch.Tensor):
        """enable_gqa が使えるなら K/V を repeat しない (flag, k, v)。"""
        if self.n_rep > 1 and _SDPA_SUPPORTS_GQA:
            return True, k, v
        if self.n_rep > 1:
            return False, k.repeat_interleave(self.n_rep, dim=1), v.repeat_interleave(self.n_rep, dim=1)
        return False, k, v

    # ------------------------------------------------------------ attention
    def _sink_doc_mask(self, doc_ids: torch.Tensor, device: torch.device,
                       dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """v5 ⑥ Boundary Mask: [B,1,T,T+1]。同一文書 (doc_id が同じ) かつ causal の位置だけ許可し、
        最後の列 T は sink 用に常に許可する (ブロック対角 + causal + sink 維持)。

        doc_ids: [T] または [B,T] の int テンソル。
        v6.1: 同じ doc_ids テンソル (オブジェクト同一性) が層をまたいで渡されたら前回のマスクを
        再利用する (train の 1 forward で Attention 3 層 + MTP が同じ doc_ids を受け取る)。
        """
        window = int(self.window)
        compiling = _is_compiling()
        if not compiling:
            cached_ids = _SINK_DOC_MASK_CACHE.get("ids")
            if (cached_ids is doc_ids and _SINK_DOC_MASK_CACHE.get("dtype") == dtype
                    and _SINK_DOC_MASK_CACHE.get("window") == window
                    and _SINK_DOC_MASK_CACHE.get("mask") is not None):
                return _SINK_DOC_MASK_CACHE["mask"]
        orig_ids = doc_ids
        if doc_ids.dim() == 1:
            doc_ids = doc_ids.unsqueeze(0)
        with _normal_tensor_ctx():
            B, T = int(doc_ids.shape[0]), int(doc_ids.shape[1])
            same_doc = doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)          # [B,T,T] (i, j) = doc_i == doc_j
            rows = torch.arange(T, device=device).view(1, T, 1)
            cols = torch.arange(T, device=device).view(1, 1, T)
            allowed = same_doc & (cols <= rows)
            if window > 0:
                allowed = allowed & ((rows - cols) < window)
            neg_inf = cached_scalar(float("-inf"), device, torch.float32)
            zero = cached_scalar(0.0, device, torch.float32)
            # in-place 代入を避け、全要素を torch.where で構築する (compile / CUDAGraph 安全)
            bias_tt = torch.where(allowed, zero, neg_inf)                    # [B,T,T]
            sink_zero = torch.zeros(B, T, 1, dtype=torch.float32, device=device)
            bias = torch.cat([bias_tt, sink_zero], dim=2)                    # [B,T,T+1]
            mask = bias.view(B, 1, T, T + 1)
            if dtype != torch.float32:
                mask = mask.to(dtype)
        if not compiling:
            _SINK_DOC_MASK_CACHE["ids"] = orig_ids
            _SINK_DOC_MASK_CACHE["dtype"] = dtype
            _SINK_DOC_MASK_CACHE["window"] = window
            _SINK_DOC_MASK_CACHE["mask"] = mask
        return mask

    def _attend_sdpa_sink(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                          doc_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        """PyTorch SDPA fallback。sink を zero-value key として分母に厳密に含める。

        - FP32 入力 (CPU/MPS 既定) は従来どおり FP32 で厳密計算する
        - autocast で FP16/BF16 になった入力は、その dtype のまま SDPA に渡す
          (GPU で flash / mem-efficient カーネルに乗せるため)
        - enable_gqa 対応なら GQA の K/V を repeat_interleave しない
        - v5: doc_ids が渡されたときはブロック対角 (同一文書内のみ参照) の causal マスクを使う
        """
        B, H, T, D = q.shape
        a_dtype = q.dtype
        # transpose 由来の非連続 stride のまま渡すと SDPA が内部コピー/遅いカーネルに落ちる
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        gqa, kf, vf = self._gqa_kv(k, v)
        s = self.n_sink
        zeros_k = q.new_zeros(B, kf.shape[1], s, D)
        zeros_v = q.new_zeros(B, kf.shape[1], s, D)
        k_aug = torch.cat([kf, zeros_k], dim=2)   # [B,Hkv,T+s,D]
        v_aug = torch.cat([vf, zeros_v], dim=2)
        # causal + sink 列バイアス (mask は [1,H,T,T+1] をブロードキャスト)
        if doc_ids is not None:
            base = self._sink_doc_mask(doc_ids.to(q.device), q.device, a_dtype)  # [B,1,T,T+1]
        else:
            base = self._sink_base_mask(T, q.device, a_dtype)  # [1,1,T,T+1]
        if s == 1:
            # sink 列: 先頭 T 列は 0、末尾列だけ head ごとの sink_logits (in-place 代入なし)
            sink_vals = self.sink_logits.to(a_dtype).view(1, H, 1, 1)
            mask = base + F.pad(sink_vals, (T, 0))
        else:  # 将来 sink を複数にした場合（先頭 n_sink 列を使う）
            base = base[..., :T]
            extra = self.sink_logits.to(a_dtype).view(1, H, 1, 1).expand(1, H, T, s)
            mask = torch.cat([base.expand(1, H, T, T), extra], dim=-1)
        scale = 1.0 / math.sqrt(D)
        if a_dtype != torch.float32:
            # autocast 下では既に FP16/BF16。GPU カーネルにそのまま乗せる
            out = _sdpa_call(q, k_aug, v_aug, mask, scale, gqa)
            return out
        with autocast_disabled(q.device):
            out = _sdpa_call(q, k_aug, v_aug, mask, scale, gqa)
        return out

    def _attend_flash_attn(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """FlashAttention v3 (sinks= 対応)。q:[B,Hq,T,D], k/v:[B,Hkv,T,D]。"""
        qf = q.transpose(1, 2)
        kf = k.transpose(1, 2)
        vf = v.transpose(1, 2)
        out = _flash_attn_v3_func(
            qf, kf, vf, causal=True, sinks=self.sink_logits.float().contiguous(),
        )
        return out.transpose(1, 2)

    def forward(self, x: torch.Tensor, doc_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        """x: [B,T,D]。doc_ids [B,T] (任意): 文書境界 ID。渡すと別文書のトークンを参照しない。"""
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_q_heads, self.head_dim).transpose(1, 2)   # [B,Hq,T,D]
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)  # [B,Hkv,T,D]
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        # RoPE は cos/sin キャッシュを引くだけ。CPU/MPS の FP32 では従来と同一の FP32 計算、
        # autocast の FP16/BF16 ではその dtype のまま回転して FP32 への往復コピーを省く。
        cos, sin = self.rotary.cos_sin(T, x.device, dtype=v.dtype)
        q = self.rotary.apply(q, cos, sin)
        k = self.rotary.apply(k, cos, sin)

        if self.impl == "flash_attn" and doc_ids is None:
            try:
                out = self._attend_flash_attn(q, k, v)
            except Exception as e:  # noqa: BLE001
                warnings.warn(f"flash_attn forward に失敗したため SDPA fallback を使用: {e}")
                out = self._attend_sdpa_sink(q, k, v, doc_ids=doc_ids)
        else:
            # flash_attn は文書境界ブロックマスク非対応のため、doc_ids ありは SDPA 経路を使う
            out = self._attend_sdpa_sink(q, k, v, doc_ids=doc_ids)

        out = out.transpose(1, 2).reshape(B, T, self.n_q_heads * self.head_dim)
        return self.o_proj(out)

    # ------------------------------------------------------- cached decode
    def _attend_sdpa_sink_cached(self, q: torch.Tensor, k_all: torch.Tensor, v_all: torch.Tensor,
                                 past_len: int) -> torch.Tensor:
        """キャッシュ済み K/V 全体に対する SDPA。q:[B,Hq,Tq,D], k_all/v_all:[B,Hkv,L,D]。

        L = past_len + Tq。causal (past オフセット付き) + attention sink 列を厳密に適用する。
        autocast の FP16/BF16 はそのまま SDPA に渡し、GQA は enable_gqa で repeat しない。
        """
        B, H, Tq, D = q.shape
        L = k_all.shape[2]
        s = self.n_sink
        a_dtype = q.dtype
        q = q.contiguous()
        k_all = k_all.contiguous()
        v_all = v_all.contiguous()
        gqa, kf, vf = self._gqa_kv(k_all, v_all)
        zeros_k = q.new_zeros(B, kf.shape[1], s, D)
        zeros_v = q.new_zeros(B, kf.shape[1], s, D)
        k_aug = torch.cat([kf, zeros_k], dim=2)   # [B,Hkv,L+s,D]
        v_aug = torch.cat([vf, zeros_v], dim=2)
        K = L + s
        if past_len == 0:
            # prefill: forward() と同じ causal マスク (キャッシュ) の実キー部分を使う
            base = self._sink_base_mask(Tq, q.device, a_dtype)[..., :L]
        else:
            cols = torch.arange(L, device=q.device).unsqueeze(0)                        # [1, L]
            rows = torch.arange(past_len, past_len + Tq, device=q.device).unsqueeze(1)  # [Tq, 1]
            ok = cols <= rows
            if self.window > 0:
                ok = ok & ((rows - cols) < self.window)
            base = torch.where(ok, torch.zeros((), dtype=a_dtype, device=q.device),
                               torch.full((), float("-inf"), dtype=a_dtype, device=q.device))
            base = base.view(1, 1, Tq, L)
        if s == 1:
            sink_col = torch.zeros(1, H, 1, 1, device=q.device, dtype=a_dtype)
            sink_col[..., 0] = self.sink_logits.to(a_dtype).view(1, H, 1)
            mask = torch.cat([base.expand(1, H, Tq, L), sink_col.expand(1, H, Tq, 1)], dim=-1)
        else:
            extra = torch.zeros(1, H, Tq, s, device=q.device, dtype=a_dtype) + self.sink_logits.to(a_dtype).view(1, H, 1, 1)
            mask = torch.cat([base.expand(1, H, Tq, L), extra], dim=-1)
        scale = 1.0 / math.sqrt(D)
        if a_dtype != torch.float32:
            out = _sdpa_call(q, k_aug, v_aug, mask, scale, gqa)
            return out
        with autocast_disabled(q.device):
            out = _sdpa_call(q, k_aug, v_aug, mask, scale, gqa)
        return out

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
        cos, sin = self.rotary.cos_sin(T, x.device, offset=past_len, dtype=v.dtype)
        q = self.rotary.apply(q, cos, sin)
        k = self.rotary.apply(k, cos, sin)
        if cache.k is None:
            cache.k = k
            cache.v = v
        else:
            cache.k = torch.cat([cache.k, k], dim=2)
            cache.v = torch.cat([cache.v, v], dim=2)
        out = self._attend_sdpa_sink_cached(q, cache.k, cache.v, past_len)
        out = out.transpose(1, 2).reshape(B, T, self.n_q_heads * self.head_dim)
        return self.o_proj(out)

    def cache_only_update(self, x: torch.Tensor, cache: AttentionCache, past_len: int) -> None:
        """v7 Early Exit / MoD 用: KV キャッシュの更新だけを行う超軽量パス。

        k/v 射影 + RoPE + キャッシュ追記だけを実行し、Q 射影・アテンション・出力射影は行わない。
        後続ステップのアテンションがこのトークンを見落とさないよう、状態キャッシュの整合を保つ。
        """
        B, T, _ = x.shape
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if self.q_norm is not None:
            k = self.k_norm(k)
        cos, sin = self.rotary.cos_sin(T, x.device, offset=past_len, dtype=v.dtype)
        k = self.rotary.apply(k, cos, sin)
        if cache.k is None:
            cache.k = k
            cache.v = v
        else:
            cache.k = torch.cat([cache.k, k], dim=2)
            cache.v = torch.cat([cache.v, v], dim=2)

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
        yf = y if y.dtype == torch.float32 else y.float()
        zf = z if z.dtype == torch.float32 else z.float()
        if _HAS_F_RMSNORM:
            yf = F.rms_norm(yf, (self.dim,), self.weight, self.eps)
        else:
            yf = yf * (torch.rsqrt(yf.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight)
        yf = yf * F.silu(zf)
        return yf if yf.dtype == in_dtype else yf.to(in_dtype)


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


_SSD_MASK_CACHE = {}


def _ssd_masks(Q: int, nc: int, device: torch.device):
    """intra-chunk の下三角マスクと chunk 間の下三角マスク (デバイスごとに再利用)。"""
    key = (Q, nc, str(device))
    cached = _SSD_MASK_CACHE.get(key)
    if cached is not None:
        return cached
    with _normal_tensor_ctx():
        tril = torch.tril(torch.ones(Q, Q, dtype=torch.bool, device=device))
        cmask = torch.tril(torch.ones(nc, nc, dtype=torch.bool, device=device), diagonal=-1)
    if len(_SSD_MASK_CACHE) > 16:
        _SSD_MASK_CACHE.clear()
    _SSD_MASK_CACHE[key] = (tril, cmask)
    return tril, cmask


def ssd_chunked(x: torch.Tensor, dt: torch.Tensor, Bm: torch.Tensor, Cm: torch.Tensor,
                A: torch.Tensor, D: torch.Tensor, chunk_size: int = 64, ngroups: int = 1,
                return_state: bool = False, doc_ids: Optional[torch.Tensor] = None):
    """純粋 PyTorch の Mamba-2 SSD (chunked scan)。上の逐次再帰と数値的に等価。

    x: [B,T,H,P]  dt: [B,T,H] (FP32, >0)  Bm/Cm: [B,T,G,N]  A: [H] (<0)  D: [H]

    v3 最適化:
      - ngroups の B/C を head 数へ repeat_interleave せず、グループ次元のまま matmul して
        rep 次元を broadcast する (G=1 なら B/C の重複コピーと G 倍の無駄な CB 計算を削減)
      - einsum を batched matmul に置換、マスク・下三角行列をキャッシュ
      - return_state=True で最終 SSM 状態 [B,H,P,N] も返す (cached prefill の再計算を廃止)
    v5 ⑥ Boundary Mask: ``doc_ids`` [B,T] を渡すと、文書 (doc_id) が切り替わった位置で SSM 状態を
      リセットする。前文書の状態を次文書へ漏らさず、chunk をまたぐ境界も同じ再帰で処理する。
      （doc_ids=None のときは従来と完全に同じ計算経路）
    """
    B, T, H, P = x.shape
    N = Bm.shape[-1]
    G = ngroups
    rep = H // G
    orig_dtype = x.dtype
    xx_all = x if x.dtype == torch.float32 else x.float()
    dt_all = dt if dt.dtype == torch.float32 else dt.float()
    Bm_f = Bm.reshape(B, T, G, N)
    Cm_f = Cm.reshape(B, T, G, N)
    if Bm_f.dtype != torch.float32:
        Bm_f = Bm_f.float()
        Cm_f = Cm_f.float()

    doc_all = None
    if doc_ids is not None:
        doc_all = doc_ids.to(device=x.device)
        if doc_all.dim() == 1:
            doc_all = doc_all.unsqueeze(0).expand(B, -1)
        doc_all = doc_all.to(torch.int64)

    pad = (-T) % chunk_size
    if pad:
        xx_all = F.pad(xx_all, (0, 0, 0, 0, 0, pad))
        dt_all = F.pad(dt_all, (0, 0, 0, pad))
        Bm_f = F.pad(Bm_f, (0, 0, 0, 0, 0, pad))
        Cm_f = F.pad(Cm_f, (0, 0, 0, 0, 0, pad))
        if doc_all is not None:
            doc_all = torch.cat([doc_all, doc_all[:, -1:].expand(B, pad)], dim=1)
    L = T + pad
    Q = chunk_size
    nc = L // Q

    xx = xx_all.permute(0, 2, 1, 3).reshape(B, H, nc, Q, P)        # [B,H,C,Q,P]
    dd = dt_all.permute(0, 2, 1).reshape(B, H, nc, Q)              # [B,H,C,Q]
    Bg = Bm_f.reshape(B, nc, Q, G, N).permute(0, 3, 1, 2, 4).contiguous()   # [B,G,C,Q,N]
    Cg = Cm_f.reshape(B, nc, Q, G, N).permute(0, 3, 1, 2, 4).contiguous()   # [B,G,C,Q,N]
    doc_c = doc_all.reshape(B, nc, Q) if doc_all is not None else None

    dA = dd * A.view(1, H, 1, 1)                 # [B,H,C,Q]  (<= 0)
    dA_cs = dA.cumsum(dim=-1)                    # [B,H,C,Q]
    tril, cmask = _ssd_masks(Q, nc, x.device)

    # --- intra-chunk ---
    # v4: clamp(max=0) は dA_cs が単調非増加 (dA=dd*A<=0) なので下三角では不要。
    # 上三角は masked_fill(-inf) → exp=0 で消す。clamp が保存していた [B,H,C,Q,Q] の
    # 中間テンソル (diff) が backward 用に残らず、mask (bool キャッシュ) だけで済む。
    diff = dA_cs.unsqueeze(-1) - dA_cs.unsqueeze(-2)      # [B,H,C,Q,Q]
    if doc_c is not None:
        # 同一文書のペアだけ許可 (tril と AND)。境界をまたぐ decay は exp(-inf) = 0
        same = doc_c.unsqueeze(-1) == doc_c.unsqueeze(-2)                # [B,C,Q,Q]
        pair_ok = tril.view(1, 1, 1, Q, Q) & same.unsqueeze(1)
        decay = torch.exp(diff.masked_fill(~pair_ok, float("-inf")))
    else:
        decay = torch.exp(diff.masked_fill(~tril, float("-inf")))
    # C_i · B_j はグループ単位で 1 回だけ計算する (G=1 なら従来の head ごと計算より H 倍速い)
    CB = torch.matmul(Cg, Bg.transpose(-1, -2))            # [B,G,C,Q,Q]
    if rep > 1:
        # head への展開は broadcast 乗算 (matmul への broadcast は内部で巨大コピーになるため使わない)
        w = CB.unsqueeze(2) * decay.view(B, G, rep, nc, Q, Q)   # [B,G,rep,C,Q,Q]
        w.mul_(dd.view(B, G, rep, nc, Q).unsqueeze(-2))         # × Δ_j
        Bx = Bg.repeat_interleave(rep, dim=1)                   # [B,H,C,Q,N]
        Cx = Cg.repeat_interleave(rep, dim=1)
    else:
        w = CB * decay
        w.mul_(dd.unsqueeze(-2))
        Bx, Cx = Bg, Cg
    y_diag = torch.matmul(w.reshape(B, H, nc, Q, Q), xx)   # [B,H,C,Q,P]

    # --- chunk state ---
    decay_end = torch.exp(dA_cs[..., -1:] - dA_cs)        # [B,H,C,Q]
    if doc_c is not None:
        # チャンク末尾の文書と同じ文書のトークンだけが持ち越し状態 S に寄与する
        same_end = (doc_c == doc_c[..., -1:]).unsqueeze(1).to(decay_end.dtype)   # [B,1,C,Q]
        decay_end = decay_end * same_end
    x_scaled = xx * (dd * decay_end).unsqueeze(-1)        # [B,H,C,Q,P]
    S = torch.einsum("b h c j p, b h c j n -> b h c p n", x_scaled, Bx)   # [B,H,C,P,N]

    if doc_c is None:
        # --- states entering each chunk (chunk 間の prefix scan) ---
        chunk_log = dA_cs[..., -1]                            # [B,H,C]
        cum = torch.cumsum(chunk_log, dim=-1)
        # h_prev[c] = chunk c-1 終了時点の状態なので、累積は c-1 まで (cum_prev[c] = cum[c-1])
        cum_prev = torch.cat([torch.zeros_like(cum[..., :1]), cum[..., :-1]], dim=-1)
        cdiff = cum_prev.unsqueeze(-1) - cum.unsqueeze(-2)    # [B,H,C,C] (c, c') = Σ_{k=c'+1..c-1} chunk_log[k]
        cmat = torch.exp(cdiff.masked_fill(~cmask, float("-inf")))
        S_flat = S.reshape(B, H, nc, P * N)
        S_prev = torch.matmul(cmat, S_flat).reshape(B, H, nc, P, N)   # [B,H,C,P,N]
        h_last_doc = None
    else:
        # --- 文書境界をまたぐ状態リセット付きの chunk 間キャリー (chunk 数は小さいので逐次で正確) ---
        doc_first = doc_c[..., 0]        # [B,C]
        doc_last = doc_c[..., -1]        # [B,C]
        dec_total = torch.exp(dA_cs[..., -1])                 # [B,H,C]
        h_cur = S.new_zeros(B, H, P, N)
        S_prev_list = []
        for c in range(nc):
            if c == 0:
                hs = torch.zeros_like(h_cur)
            else:
                carry = (doc_last[:, c - 1] == doc_first[:, c]).view(B, 1, 1, 1)
                hs = torch.where(carry, h_cur, torch.zeros_like(h_cur))
            S_prev_list.append(hs)
            has_boundary_inside = (doc_last[:, c] != doc_first[:, c]).view(B, 1, 1, 1)
            h_new = dec_total[:, :, c].view(B, H, 1, 1) * hs + S[:, :, c]
            h_cur = torch.where(has_boundary_inside, S[:, :, c], h_new)
        S_prev = torch.stack(S_prev_list, dim=2)              # [B,H,C,P,N]
        h_last_doc = h_cur

    # --- off-chunk output ---
    y_off = torch.einsum("b h c i n, b h c p n -> b h c i p", Cx, S_prev) * torch.exp(dA_cs).unsqueeze(-1)
    if doc_c is not None:
        # チャンク先頭と同じ文書のトークンだけが前チャンクからの状態を受け取る
        y_off = y_off * (doc_c == doc_c[..., :1]).unsqueeze(1).unsqueeze(-1).to(y_off.dtype)
    y = y_diag + y_off + xx * D.view(1, H, 1, 1, 1)

    y = y.permute(0, 2, 3, 1, 4).reshape(B, L, H, P)[:, :T]
    y = y if y.dtype == orig_dtype else y.to(orig_dtype)
    if return_state:
        if doc_c is not None:
            return y, h_last_doc
        # 最終チャンク終了時点の状態: Σ_d exp(cum[last] - cum[d]) S[d]
        decay_all = torch.exp((cum[..., -1:] - cum).clamp(max=0.0))     # [B,H,C]
        h_last = torch.matmul(decay_all.unsqueeze(-2), S_flat).reshape(B, H, P, N)
        return y, h_last
    return y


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

    def forward(self, x: torch.Tensor, doc_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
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
        Bm_g = Bm.reshape(B, T, self.ngroups, self.d_state)
        Cm_g = Cm.reshape(B, T, self.ngroups, self.d_state)
        y = ssd_chunked(xh, dtf, Bm_g, Cm_g, A, self.D.float(),
                        chunk_size=self.chunk_size, ngroups=self.ngroups,
                        doc_ids=doc_ids)                           # [B,T,H,P] fp32
        y = y.to(x.dtype).reshape(B, T, self.d_inner)
        y = self.norm(y, z)
        return self.out_proj(y)

    # ------------------------------------------------------- cached decode
    def _forward_prefill_cached(self, x: torch.Tensor, cache: Mamba2Cache, state_only: bool = False) -> Optional[torch.Tensor]:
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
        # v3: ssd_chunked が最終状態も返すので、従来の cum/decay/einsum 再計算を廃止
        y, h_new = ssd_chunked(xh, dtf, Bm.reshape(B, T, self.ngroups, self.d_state),
                               Cm.reshape(B, T, self.ngroups, self.d_state), A, self.D.float(),
                               chunk_size=self.chunk_size, ngroups=self.ngroups, return_state=True)

        H = self.nheads
        G = self.ngroups
        rep = H // G
        P = self.headdim
        Ns = self.d_state
        h_prev = cache.ssm_state
        if h_prev is not None:
            # 既存状態 h_prev からの寄与: y_t += (C_t · (exp(cum_t) h_prev))
            cum = torch.cumsum(dtf * A.view(1, 1, H), dim=1)                 # [B,T,H]
            decay = torch.exp(cum.clamp(max=0.0))                             # [B,T,H]
            hpg = h_prev.view(B, G, rep, P, Ns)
            # Cg: [B,G,1,T,N] (バッチ dim B,G,1) × hpg^T: [B,G,rep,N,P] → [B,G,rep,T,P]
            Cg = Cm.reshape(B, T, G, Ns).float().permute(0, 2, 1, 3).unsqueeze(2)
            contrib = torch.matmul(Cg, hpg.transpose(-1, -2))                 # [B,G,rep,T,P]
            contrib = contrib.reshape(B, H, T, P).permute(0, 2, 1, 3)         # [B,T,H,P]
            y = y + contrib * decay.unsqueeze(-1)
            decay_last = torch.exp(cum[:, -1:, :].clamp(max=0.0)).transpose(1, 2).reshape(B, H, 1, 1)
            h_new = h_new + decay_last * h_prev
        cache.ssm_state = h_new.contiguous()
        if state_only:
            return None

        y = y.to(x.dtype).reshape(B, T, self.d_inner)
        y = self.norm(y, z)
        return self.out_proj(y)

    def _forward_step_cached(self, x: torch.Tensor, cache: Mamba2Cache,
                             state_only: bool = False) -> Optional[torch.Tensor]:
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
        # repeat_interleave を使わず G グループのまま (B,rep,P,N) で計算する
        dt1 = dtf[:, 0]                                            # [B,H]
        xt = xh[:, 0]                                              # [B,H,P]
        xt_g = xt.reshape(B, G, rep, P)
        dt_g = dt1.reshape(B, G, rep)
        a = torch.exp(dt1 * A.view(1, H)).view(B, G, rep, 1, 1)
        B_g = Bm.float().reshape(B, G, 1, 1, Ns)                  # [B,G,1,1,Ns] (バッチ dim は rep へ broadcast)
        C_g = Cm.float().reshape(B, G, 1, 1, Ns).transpose(-1, -2)  # [B,G,1,Ns,1]
        # xt ⊗ B: [B,G,rep,P,Ns] (matmul の外積)
        xb = torch.matmul(xt_g.unsqueeze(-1), B_g)                # [B,G,rep,P,Ns]
        h_prev_g = cache.ssm_state.view(B, G, rep, P, Ns)
        h = a * h_prev_g + dt_g.view(B, G, rep, 1, 1) * xb
        cache.ssm_state = h.reshape(B, H, P, Ns).contiguous()
        if state_only:
            return None
        y = torch.matmul(h, C_g).reshape(B, H, P) + self.D.float().view(1, H, 1) * xt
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

    def forward_with_cache_state_only(self, x: torch.Tensor, cache: Mamba2Cache) -> None:
        """v7 Early Exit / MoD 用: conv/SSM 状態の更新だけを行い出力は捨てる軽量パス。"""
        if self.impl != "torch":
            raise NotImplementedError("state-only パスは pure-PyTorch SSM (ssm_impl='torch') のみ")
        if x.shape[1] == 1 and cache.ssm_state is not None:
            self._forward_step_cached(x, cache, state_only=True)
        else:
            self._forward_prefill_cached(x, cache, state_only=True)

    def extra_repr(self) -> str:
        return (f"d_model={self.d_model}, d_inner={self.d_inner}, nheads={self.nheads}, "
                f"headdim={self.headdim}, d_state={self.d_state}, d_conv={self.d_conv}, "
                f"ngroups={self.ngroups}, impl={self.impl}")
