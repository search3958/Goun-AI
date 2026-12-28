"""孤雲LLM (Kouun LLM) の単一 config と全規模プリセット。

既定は ``0.05b``（動作確認用）。
``KouunConfig.from_preset("0.1b")`` などで 0.05b / 0.1b / 0.25b / 0.5b / 1.5b / 3b / 6b / 7b を切替できる。
| v8 では ``0.25b``（総 254M / active 121M / vocab 16,384 tied）を T4×2 の主役に追加。
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from typing import Any, Dict, List, Optional, Tuple

DESIGN_DOC_TITLE = "孤雲LLM 設計書"
DESIGN_DOC_ID = "1cDRAaO8k_6h46GI_MV5gMDP4wMWOhje2IqXHhIUh0As"


@dataclass
class KouunConfig:
    """孤雲LLM の単一 config。規模別の層数・幅・head 数・expert 数をここで切り替える。"""

    # ---- identity ----
    name: str = "0.05b"
    model_type: str = "kouun"
    architectures: Tuple[str, ...] = ("KouunForCausalLM",)

    # ---- tokenizer / vocabulary (全規模共通) ----
    vocab_size: int = 65536
    tie_word_embeddings: bool = True
    bos_token_id: int = 0
    eos_token_id: int = 1
    pad_token_id: int = 2

    # ---- trunk ----
    n_layers: int = 4
    d_model: int = 512
    # 4 層周期: [SSM ×3 → Attention ×1]
    layer_pattern: Tuple[str, ...] = ("ssm", "ssm", "ssm", "attn")
    eps: float = 1e-6

    # ---- Attention (GQA + RoPE + QK-Norm + attention sink 1 token) ----
    n_q_heads: int = 8
    n_kv_heads: int = 2
    head_dim: int = 64
    rope_theta: float = 10000.0
    qk_norm: bool = True
    attention_sink_tokens: int = 1
    attn_impl: str = "auto"            # "auto" | "flash_attn" | "sdpa"

    # ---- SSM (Mamba-2 / SSD) ----
    d_state: int = 128
    ssm_headdim: int = 64
    d_conv: int = 4
    expand: int = 2                    # d_inner = expand * d_model
    ngroups: int = 1
    ssm_chunk_size: int = 64
    ssm_impl: str = "auto"             # "auto" | "mamba_ssm" | "torch"
    ssm_mode: str = "mamba2"           # "mamba2" (既定) | "mamba3" (台形則 SISO) | "kda" (Delta 則再帰アテンション)

    # ---- v9: 高速アーキテクチャ (turbo) — すべて既定 off で既存互換 ----
    ffn_arch: str = "moe"             # "moe" (DeepSeekMoE 既定) | "dense" (Dense SwiGLU FFN; 0.1b_turbo 用)
    dense_ff: int = 0                  # ffn_arch="dense" の FFN 次元 (0 → expert_ff * (1 + top_k))
    attn_window: int = 0               # >0 で Attention を直近 W トークンの sliding window に制限 (0=full causal)

    # ---- MoE (DeepSeekMoE 型・全層配置) ----
    n_routed_experts: int = 12
    n_shared_experts: int = 1
    top_k: int = 2
    expert_ff: int = 128
    n_expert_groups: int = 4
    top_k_groups: int = 2
    routed_scaling_factor: float = 1.0
    norm_topk_prob: bool = True
    capacity_factor: float = 1.25      # 学習時の容量係数（推論時はトークンドロップなし）
    moe_mode: str = "sparse"            # "sparse" (可変長 dispatch) | "capacity" (固定 shape padded dispatch; TPU / compile 向け) | "lora" (LoRA-MoE: 共通ベース FFN + 低ランクアダプタ)
    moe_router: str = "softmax"         # "softmax" (現行 sigmoid + group-limited top-k) | "relu" (ReMoE: ReLU ゲートで 0〜複数個を動的選択)
    n_lora_experts: int = 64            # moe_mode="lora" のときの低ランクアダプタ数
    lora_rank: int = 8                  # moe_mode="lora" のアダプタ rank
    router_bias_update_rate: float = 1e-3   # aux-loss-free bias 更新率 γ
    router_z_loss_coef: float = 0.0    # 0.5B で確定するまで 0

    # ---- v6: 5 種 MoE 拡張 (すべて既定 off / 既存互換) ----
    # ① Shared-Trunk + Micro-LoRA Experts: 共通 SwiGLU 幹 + 超軽量 LoRA アダプタ多数
    moe_micro_lora: bool = False
    moe_micro_lora_experts: int = 64
    moe_micro_lora_rank: int = 4
    # ② Split-Dim / Multi-Head MoE: 隠れ次元を分割して各サブベクトルを独立 routing
    moe_split_heads: int = 0            # 0/1 = off, 2 以上で分割数
    # ③ Token-Difficulty Dynamic Top-K: 簡単=0 expert / 通常=top-1 / 難=top-2
    moe_dynamic_topk: bool = False
    moe_dynamic_topk_easy_thr: float = 0.85   # 正規化 top-1 重み >= これで 0 expert
    moe_dynamic_topk_hard_thr: float = 0.62   # これ以下で top-2 (難トークン)
    # ④ Cross-Layer Shared Expert Bank: 隣接層で同一 Expert プールを共有 (0/1=off)
    moe_shared_bank_size: int = 0
    # ⑤ Momentum Router: 直前トークンの routing 確率を混合 (0=off)
    moe_router_momentum: float = 0.0

    # ---- LM head (full | adaptive=2 段 clustered softmax) ----
    head_mode: str = "full"             # "full" (tied linear) | "adaptive" (core + tail clusters の 2 段)
    adaptive_core_size: int = 2048      # 頻出コア語彙のサイズ (ID 0..core_size-1)
    adaptive_cluster_size: int = 256    # 低頻度語彙の 1 クラスタあたりサイズ

    # ---- v2/v3 研究プロトタイプスイッチ (すべて既定 off / 既存互換) ----
    residual_mode: str = "std"          # "std" (既定) | "mhc2" (2-stream mHC 残差, Sinkhorn 二重確率)
    use_engram: bool = False            # Engram-Lite: N-gram ハッシュ表知識メモリ
    engram_buckets: int = 8192          # 1 n-gram あたりのハッシュバケット数
    engram_dim: int = 128               # Engram 埋め込み次元
    engram_n_grams: Tuple[int, ...] = (2, 3, 4)
    engram_vocab_version: str = "v1"    # tokenizer 語彙版との紐づけ（語彙変更時は上げる）
    use_titans_lite: bool = False       # Titans-Lite: 独立した長期記憶ステート (surprise/忘却/読出ゲート)
    titans_dim: int = 64                # Titans-Lite メモリ行列の次元
    compute_controller: bool = False    # Adaptive Compute Controller: トークン難易度で MoE 予算 (Top-1/Top-2/Top-k+1) を調整
    controller_easy_thr: float = 0.35   # sigmoid 難易度 < これで Easy (Top-1)
    controller_hard_thr: float = 0.65   # sigmoid 難易度 > これで Hard (Top-k+1)

    # ---- MTP (DeepSeek-V3 方式・逐次 1 段 / v7: mtp_steps で 2〜4 段に拡張) ----
    mtp_stages: int = 1
    # v7: MTP の予測段数 (1=従来の 1 段と同じ重み構造・既存チェックポイント互換, 2〜4 で多段自己投機)
    mtp_steps: int = 1
    mtp_loss_weight_initial: float = 0.3
    mtp_loss_weight_final: float = 0.1
    mtp_ff: Optional[int] = None       # None → expert_ff * (1 + top_k)

    # ---- context / precision ----
    max_seq_len: int = 4096
    max_position_embeddings_target: int = 131072
    compute_dtype: str = "bfloat16"    # BF16（router と norm は FP32）
    router_dtype: str = "float32"
    norm_dtype: str = "float32"
    initializer_range: float = 0.02

    # ------------------------------------------------------------------ derived
    def __post_init__(self) -> None:
        # JSON から読んだ list を tuple へ戻す
        if not isinstance(self.layer_pattern, tuple):
            self.layer_pattern = tuple(self.layer_pattern)
        if not isinstance(self.architectures, tuple):
            self.architectures = tuple(self.architectures)
        if self.mtp_ff is None:
            self.mtp_ff = int(self.expert_ff * (1 + self.top_k))
        self.validate()

    def validate(self) -> None:
        errs = []
        if self.d_model != self.n_q_heads * self.head_dim:
            errs.append(f"d_model({self.d_model}) != n_q_heads({self.n_q_heads}) * head_dim({self.head_dim})")
        if self.n_q_heads % self.n_kv_heads != 0:
            errs.append("n_q_heads must be divisible by n_kv_heads")
        if self.n_layers % len(self.layer_pattern) != 0:
            errs.append(f"n_layers({self.n_layers}) must be a multiple of layer_pattern length({len(self.layer_pattern)})")
        if any(t not in ("ssm", "attn") for t in self.layer_pattern):
            errs.append(f"unknown layer type in layer_pattern: {self.layer_pattern}")
        if self.d_inner % self.ssm_headdim != 0:
            errs.append(f"d_inner({self.d_inner}) must be divisible by ssm_headdim({self.ssm_headdim})")
        if self.ssm_nheads % self.ngroups != 0:
            errs.append("ssm_nheads must be divisible by ngroups")
        if self.moe_mode != "lora":
            if self.n_routed_experts % self.n_expert_groups != 0:
                errs.append("n_routed_experts must be divisible by n_expert_groups")
            group_size = self.n_routed_experts // max(1, self.n_expert_groups)
            if self.top_k_groups * group_size < self.top_k:
                errs.append("top_k_groups * (n_routed_experts / n_expert_groups) must be >= top_k")
            if self.top_k < 1 or self.top_k > self.n_routed_experts:
                errs.append("top_k out of range")
        if self.mtp_stages not in (0, 1):
            errs.append("mtp_stages must be 0 or 1 (逐次 MTP の有効/無効; 段数は mtp_steps で指定)")
        if int(self.mtp_steps) not in (1, 2, 3, 4):
            errs.append("mtp_steps must be 1..4 (v7 多段 MTP)")
        if self.moe_mode not in ("sparse", "capacity", "lora"):
            errs.append(f"moe_mode must be 'sparse', 'capacity' or 'lora' (got {self.moe_mode!r})")
        if self.ssm_mode not in ("mamba2", "mamba3", "kda"):
            errs.append(f"ssm_mode must be 'mamba2', 'mamba3' or 'kda' (got {self.ssm_mode!r})")
        # ---- v9 高速アーキテクチャ ----
        if self.ffn_arch not in ("moe", "dense"):
            errs.append(f"ffn_arch must be 'moe' or 'dense' (got {self.ffn_arch!r})")
        if int(self.dense_ff) < 0:
            errs.append("dense_ff must be >= 0 (0 = expert_ff * (1 + top_k))")
        if int(self.attn_window) < 0:
            errs.append("attn_window must be >= 0 (0 = full causal attention)")
        if self.residual_mode not in ("std", "mhc2"):
            errs.append(f"residual_mode must be 'std' or 'mhc2' (got {self.residual_mode!r})")
        if not isinstance(self.engram_n_grams, tuple):
            self.engram_n_grams = tuple(self.engram_n_grams)
        if self.compute_controller and not (self.moe_mode in ("sparse", "capacity") and self.moe_router == "softmax"):
            errs.append("compute_controller requires moe_mode in ('sparse', 'capacity') and moe_router='softmax'")
        if self.controller_easy_thr >= self.controller_hard_thr:
            errs.append("controller_easy_thr must be < controller_hard_thr")
        if self.moe_router not in ("softmax", "relu"):
            errs.append(f"moe_router must be 'softmax' or 'relu' (got {self.moe_router!r})")
        if self.moe_router == "relu" and self.moe_mode != "sparse":
            errs.append("moe_router='relu' (ReMoE) is supported only with moe_mode='sparse'")
        # ---- v6 MoE 拡張の検証 ----
        if self.moe_micro_lora:
            if self.moe_mode == "lora":
                errs.append("moe_micro_lora cannot be combined with moe_mode='lora'")
            if self.moe_micro_lora_experts < 1 or self.moe_micro_lora_rank < 1:
                errs.append("moe_micro_lora_experts and moe_micro_lora_rank must be >= 1")
            if self.moe_micro_lora_experts % max(1, self.n_expert_groups) != 0:
                errs.append("moe_micro_lora_experts must be divisible by n_expert_groups")
            if self.top_k > self.moe_micro_lora_experts:
                errs.append("top_k must be <= moe_micro_lora_experts")
        if self.moe_split_heads not in (0, 1) and self.moe_split_heads < 2:
            errs.append("moe_split_heads must be 0 or >= 2 (1 is treated as off)")
        if self.moe_split_heads >= 2:
            if self.d_model % self.moe_split_heads != 0:
                errs.append("d_model must be divisible by moe_split_heads")
            if self.d_model // self.moe_split_heads < 1:
                errs.append("d_model // moe_split_heads must be >= 1")
            if self.moe_mode == "lora" or self.moe_micro_lora:
                errs.append("moe_split_heads cannot be combined with lora / moe_micro_lora")
            if getattr(self, "compute_controller", False) or self.moe_router == "relu":
                errs.append("moe_split_heads cannot be combined with compute_controller / moe_router='relu'")
            if self.moe_shared_bank_size and self.moe_shared_bank_size > 1:
                errs.append("moe_split_heads cannot be combined with moe_shared_bank_size > 1")
        if self.moe_dynamic_topk:
            if self.moe_mode != "sparse" or self.moe_router != "softmax":
                errs.append("moe_dynamic_topk requires moe_mode='sparse' and moe_router='softmax'")
            if getattr(self, "compute_controller", False):
                errs.append("moe_dynamic_topk cannot be combined with compute_controller")
            if not (0.0 < self.moe_dynamic_topk_hard_thr < self.moe_dynamic_topk_easy_thr <= 1.0):
                errs.append("require 0 < moe_dynamic_topk_hard_thr < moe_dynamic_topk_easy_thr <= 1.0")
            if self.top_k < 2:
                errs.append("moe_dynamic_topk requires top_k >= 2")
        if self.moe_shared_bank_size and self.moe_shared_bank_size != 0:
            if self.moe_shared_bank_size < 2:
                errs.append("moe_shared_bank_size must be 0 (off) or >= 2")
            elif self.n_layers % self.moe_shared_bank_size != 0:
                errs.append("n_layers must be divisible by moe_shared_bank_size")
            elif self.moe_mode == "lora":
                errs.append("moe_shared_bank_size is supported for DeepSeekMoE / micro-lora / split-dim only")
        if not (0.0 <= float(self.moe_router_momentum) < 1.0):
            errs.append("moe_router_momentum must be in [0, 1)")
        if self.moe_router_momentum > 0.0 and self.moe_router == "relu":
            errs.append("moe_router_momentum cannot be combined with moe_router='relu'")
        if self.moe_mode == "lora":
            if self.moe_router != "softmax":
                errs.append("moe_mode='lora' supports moe_router='softmax' only")
            if self.n_lora_experts < 1 or self.lora_rank < 1:
                errs.append("n_lora_experts and lora_rank must be >= 1")
            if self.n_lora_experts % self.n_expert_groups != 0:
                errs.append("n_lora_experts must be divisible by n_expert_groups")
            lora_group = self.n_lora_experts // max(1, self.n_expert_groups)
            if self.top_k_groups * lora_group < self.top_k:
                errs.append("top_k_groups * (n_lora_experts / n_expert_groups) must be >= top_k")
            if self.top_k < 1 or self.top_k > self.n_lora_experts:
                errs.append("top_k out of range for n_lora_experts")
        if self.head_mode not in ("full", "adaptive"):
            errs.append(f"head_mode must be 'full' or 'adaptive' (got {self.head_mode!r})")
        if self.head_mode == "adaptive":
            if not (1 <= self.adaptive_core_size < self.vocab_size):
                errs.append("adaptive head requires 1 <= adaptive_core_size < vocab_size")
            if self.adaptive_cluster_size < 1:
                errs.append("adaptive_cluster_size must be >= 1")
        if self.tie_word_embeddings is not True:
            errs.append("weight tying is fixed True for all scales")
        if self.layer_pattern.count("attn") < 1:
            errs.append("layer_pattern must contain at least one 'attn' layer")
        if errs:
            raise ValueError("KouunConfig invalid: " + "; ".join(errs))

    @property
    def d_inner(self) -> int:
        return self.expand * self.d_model

    @property
    def dense_ff_dim(self) -> int:
        """ffn_arch='dense' の SwiGLU FFN 次元 (dense_ff=0 なら MoE active と同容量の expert_ff*(1+top_k))。"""
        d = int(self.dense_ff or 0)
        return d if d > 0 else int(self.expert_ff * (1 + self.top_k))

    def moe_path_for_controller(self) -> bool:
        return self.moe_mode in ("sparse", "capacity") and self.moe_router == "softmax"

    @property
    def ssm_nheads(self) -> int:
        return self.d_inner // self.ssm_headdim

    @property
    def layer_types(self) -> List[str]:
        return [self.layer_pattern[i % len(self.layer_pattern)] for i in range(self.n_layers)]

    @property
    def n_attn_layers(self) -> int:
        return sum(1 for t in self.layer_types if t == "attn")

    @property
    def n_ssm_layers(self) -> int:
        return sum(1 for t in self.layer_types if t == "ssm")

    # -------------------------------------------------------------- (de)serialize
    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["layer_pattern"] = list(self.layer_pattern)
        d["architectures"] = list(self.architectures)
        d["d_inner"] = self.d_inner
        d["ssm_nheads"] = self.ssm_nheads
        d["layer_types"] = self.layer_types
        d["dense_ff_dim"] = self.dense_ff_dim
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "KouunConfig":
        names = {f.name for f in fields(cls)}
        clean = {k: v for k, v in d.items() if k in names}
        return cls(**clean)

    def to_json(self, path: str, indent: int = 2) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=indent)
            f.write("\n")

    @classmethod
    def from_json(cls, path: str) -> "KouunConfig":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    @classmethod
    def from_preset(cls, name: str = "0.05b") -> "KouunConfig":
        return build_preset(name)

    def with_overrides(self, **kw: Any) -> "KouunConfig":
        d = asdict(self)
        d.update(kw)
        if "layer_pattern" in kw and not isinstance(d["layer_pattern"], tuple):
            d["layer_pattern"] = tuple(d["layer_pattern"])
        if "architectures" in kw and not isinstance(d["architectures"], tuple):
            d["architectures"] = tuple(d["architectures"])
        if "mtp_ff" not in kw:
            d.pop("mtp_ff", None)  # 再計算させる
        return KouunConfig(**d)

    def __repr__(self) -> str:
        return (
            f"KouunConfig(name={self.name!r}, layers={self.n_layers} "
            f"(ssm={self.n_ssm_layers}, attn={self.n_attn_layers}), d_model={self.d_model}, "
            f"q/kv={self.n_q_heads}/{self.n_kv_heads}x{self.head_dim}, "
            f"moe={self.n_routed_experts}+{self.n_shared_experts} top{self.top_k} ff={self.expert_ff} "
            f"groups={self.n_expert_groups}/top{self.top_k_groups}, "
            f"mtp={self.mtp_stages}x{int(self.mtp_steps)} (w {self.mtp_loss_weight_initial}->{self.mtp_loss_weight_final}), "
            f"vocab={self.vocab_size})"
        )


# ---------------------------------------------------------------------------
# 全規模プリセット（設計書「4. 規模別パラメータ表」より）
#   全規模共通: vocab 65,536 / tying / SSM:Attn = 3:1 / shared expert 1 / groups 4, top_k_groups 2
# ---------------------------------------------------------------------------
_PRESET_COMMON: Dict[str, Any] = dict(
    vocab_size=65536,
    tie_word_embeddings=True,
    layer_pattern=("ssm", "ssm", "ssm", "attn"),
    head_dim=64,
    rope_theta=10000.0,
    qk_norm=True,
    attention_sink_tokens=1,
    d_state=128,
    ssm_headdim=64,
    d_conv=4,
    expand=2,
    ngroups=1,
    n_shared_experts=1,
    n_expert_groups=4,
    top_k_groups=2,
    mtp_stages=1,
    mtp_loss_weight_initial=0.3,
    mtp_loss_weight_final=0.1,
    max_position_embeddings_target=131072,
)

DEFAULT_PRESET = "0.05b"

PRESETS: Dict[str, Dict[str, Any]] = {
    # 0.05B (既定・動作確認用): 4 層 [SSM×3→Attn×1] × 1 周期 / 512 / 8-2 / 12 experts top2 / ff128
    #   head_dim=64・d_model=512・12 routed experts を維持して Net2Net 拡大に最適化
    "0.05b": dict(
        n_layers=4, d_model=512, n_q_heads=8, n_kv_heads=2, head_dim=64,
        n_routed_experts=12, top_k=2, expert_ff=128, n_expert_groups=4, top_k_groups=2,
        max_seq_len=4096,
    ),
    # 0.1B: 0.5B の exact 1/2 スケール（Net2Net 0.1B→0.5B 用）
    "0.1b": dict(
        n_layers=12, d_model=512, n_q_heads=8, n_kv_heads=2, head_dim=64,
        n_routed_experts=12, top_k=2, expert_ff=192, n_expert_groups=4, top_k_groups=2,
        max_seq_len=4096,
    ),
    # v9 高速 0.1B (turbo): 全 12 層 GQA Attention + Dense SwiGLU FFN (ff=576)。
    #   T4×2 プロファイルで SSM 9 層 (fwd 145ms / 帰属 395.7ms) vs Attention 3 層 (11.9ms) と
    #   4 倍差が確定したため、v9 turbo は SSD を 0 層にして Attention 12 層 + Dense SwiGLU で学習する
    #   (dense_ff=576 は MoE active 3 expert 分 = 3*512*192 と同容量)。既存 0.1b は完全互換のまま維持。
    "0.1b_turbo": dict(
        n_layers=12, d_model=512, n_q_heads=8, n_kv_heads=2, head_dim=64,
        layer_pattern=("attn",),
        ffn_arch="dense", dense_ff=576,
        n_routed_experts=12, top_k=2, expert_ff=192, n_expert_groups=4, top_k_groups=2,
        max_seq_len=4096,
    ),
    # v10: v9 0.1b_turbo と同じ高速アーキテクチャのまま、10 分予算の SFT 重点スケジュールと
    #   v10 高密度 SFT (位取り算数 / 基礎事実 / HTML 衛生) を使うプリセット。
    "0.1b_v10": dict(
        n_layers=12, d_model=512, n_q_heads=8, n_kv_heads=2, head_dim=64,
        layer_pattern=("attn",),
        ffn_arch="dense", dense_ff=576,
        n_routed_experts=12, top_k=2, expert_ff=192, n_expert_groups=4, top_k_groups=2,
        max_seq_len=4096,
    ),
    # v8 主役 0.25B: 20 層 [SSM 15 → Attn 5] / 768 / 12-3 / 12 experts top2 / ff288 / vocab 16,384
    #   総 ~254M / active ~121M（T4 15.36 GiB × 2 枚で余裕をもって収まり 10〜20 分ランの主役）
    "0.25b": dict(
        n_layers=20, d_model=768, n_q_heads=12, n_kv_heads=3, head_dim=64,
        n_routed_experts=12, top_k=2, expert_ff=288, n_expert_groups=4, top_k_groups=2,
        max_seq_len=4096, vocab_size=16384,
    ),
    # 0.5B（v8 調整）: 20 層 / 1024 / 16-4 / 12 experts top2 / ff448 / vocab 16,384（tied）
    #   総 ~496M / active ~221M。24 層 ff384 から VRAM を抑えつつ 0.5B 級の容量を維持
    "0.5b": dict(
        n_layers=20, d_model=1024, n_q_heads=16, n_kv_heads=4, head_dim=64,
        n_routed_experts=12, top_k=2, expert_ff=448, n_expert_groups=4, top_k_groups=2,
        max_seq_len=8192, vocab_size=16384,
    ),
    # 1.5B: 28 層 / 1536 / 24-6 / 24 experts top4 / ff384
    "1.5b": dict(
        n_layers=28, d_model=1536, n_q_heads=24, n_kv_heads=6, head_dim=64,
        n_routed_experts=24, top_k=4, expert_ff=384, n_expert_groups=4, top_k_groups=2,
        max_seq_len=32768,
    ),
    # 3B: 32 層 / 2048 / 32-8 / 24 experts top4 / ff512
    "3b": dict(
        n_layers=32, d_model=2048, n_q_heads=32, n_kv_heads=8, head_dim=64,
        n_routed_experts=24, top_k=4, expert_ff=512, n_expert_groups=4, top_k_groups=2,
        max_seq_len=32768,
    ),
    # 6B: 36 層 / 2560 / 40-10 / 48 experts top6 / ff384
    "6b": dict(
        n_layers=36, d_model=2560, n_q_heads=40, n_kv_heads=10, head_dim=64,
        n_routed_experts=48, top_k=6, expert_ff=384, n_expert_groups=4, top_k_groups=2,
        max_seq_len=131072,
    ),
    # 7B: 40 層 / 2560 / 40-10 / 64 experts top6 / ff320
    "7b": dict(
        n_layers=40, d_model=2560, n_q_heads=40, n_kv_heads=10, head_dim=64,
        n_routed_experts=64, top_k=6, expert_ff=320, n_expert_groups=4, top_k_groups=2,
        max_seq_len=131072,
    ),
}


def build_preset(name: str = "0.05b") -> KouunConfig:
    key = name.lower()
    if key not in PRESETS:
        raise KeyError(f"unknown preset {name!r}; available: {list(PRESETS)}")
    d = dict(_PRESET_COMMON)
    d.update(PRESETS[key])
    d["name"] = key
    return KouunConfig(**d)
