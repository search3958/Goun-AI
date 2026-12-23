"""孤雲LLM (Kouun LLM) — ハイブリッド Mamba-2 + Attention + DeepSeekMoE + MTP の言語モデル。

使い方:
    from kouun import KouunConfig, KouunLLM
    cfg = KouunConfig.from_preset("0.05b")
    model = KouunLLM(cfg)
"""
from .config import DEFAULT_PRESET, PRESETS, KouunConfig, build_preset
from .model import (
    KouunBlock,
    KouunCache,
    KouunForCausalLM,
    KouunLLM,
    MTPHead,
    count_kouun_parameters,
    print_parameter_summary,
    summarize_parameters,
    supports_cached_decode,
)

__all__ = [
    "DEFAULT_PRESET",
    "PRESETS",
    "KouunConfig",
    "build_preset",
    "KouunLLM",
    "KouunForCausalLM",
    "KouunBlock",
    "KouunCache",
    "MTPHead",
    "count_kouun_parameters",
    "summarize_parameters",
    "print_parameter_summary",
    "supports_cached_decode",
]

__version__ = "0.1.0"
