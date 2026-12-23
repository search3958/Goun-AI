"""孤雲LLM (Kouun LLM) の単一 config と全規模プリセット。

既定は ``0.05b``（動作確認用）。
``KouunConfig.from_preset("0.1b")`` などで 0.05b / 0.1b / 0.5b / 1.5b / 3b / 6b / 7b を切替できる。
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
    moe_mode: str = "sparse"            # "sparse" (可変長 dispatch) | "capacity" (固定 shape padded dispatch; TPU / compile 向け)
    router_bias_update_rate: float = 1e-3   # aux-loss-free bias 更新率 γ
    router_z_loss_coef: float = 0.0    # 0.5B で確定するまで 0

    # ---- MTP (DeepSeek-V3 方式・逐次 1 段) ----
    mtp_stages: int = 1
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
        if self.n_routed_experts % self.n_expert_groups != 0:
            errs.append("n_routed_experts must be divisible by n_expert_groups")
        group_size = self.n_routed_experts // max(1, self.n_expert_groups)
        if self.top_k_groups * group_size < self.top_k:
            errs.append("top_k_groups * (n_routed_experts / n_expert_groups) must be >= top_k")
        if self.top_k < 1 or self.top_k > self.n_routed_experts:
            errs.append("top_k out of range")
        if self.mtp_stages not in (0, 1):
            errs.append("mtp_stages must be 0 or 1 (逐次 1 段)")
        if self.moe_mode not in ("sparse", "capacity"):
            errs.append(f"moe_mode must be 'sparse' or 'capacity' (got {self.moe_mode!r})")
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
            f"mtp={self.mtp_stages} (w {self.mtp_loss_weight_initial}->{self.mtp_loss_weight_final}), "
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
    # 0.5B（設計書）: 24 層 / 1024 / 16-4 / 12 experts top2 / ff384
    "0.5b": dict(
        n_layers=24, d_model=1024, n_q_heads=16, n_kv_heads=4, head_dim=64,
        n_routed_experts=12, top_k=2, expert_ff=384, n_expert_groups=4, top_k_groups=2,
        max_seq_len=8192,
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
