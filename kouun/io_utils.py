"""デバイス / 精度選択・バンドル保存・再読込ユーティリティ。

- `detect_device()`      : cuda / mps / cpu を自動選択 (Mac は MPS、Kaggle は CUDA)
- `resolve_compute_dtype`: T4 (cc<8.0) は FP16 + GradScaler、BF16 対応 GPU は BF16、MPS / CPU は FP32
- `save_bundle()`        : config.json + metadata.json + 重み (safetensors 優先 / bin fallback)
                           + tokenizer.json + training_log_template.json を 1 フォルダに保存
- `load_bundle()`        : 保存したバンドルを再読込
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import warnings
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from .components import (
    FLASH_ATTN_V2_AVAILABLE,
    FLASH_ATTN_V3_AVAILABLE,
    MAMBA_SSM_AVAILABLE,
    SAFETENSORS_AVAILABLE,
)
from .config import DESIGN_DOC_ID, DESIGN_DOC_TITLE, KouunConfig
from .model import KouunLLM, summarize_parameters

MODEL_DISPLAY_NAME = "Kouun LLM Base Model (Pre-Training)"


# ---------------------------------------------------------------------------
# デバイス / 精度
# ---------------------------------------------------------------------------
def detect_device(prefer: str = "auto") -> torch.device:
    """実行デバイスを決める。

    prefer: "auto" | "cuda" | "cuda:N" | "mps" | "cpu"
    auto: CUDA (Kaggle GPU) → MPS (Apple Silicon Mac) → CPU の順に自動選択。
    """
    pref = (prefer or "auto").lower()
    if pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda:0")
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if pref.startswith("cuda"):
        if not torch.cuda.is_available():
            warnings.warn("CUDA が利用できないため auto 選択にフォールバックします")
            return detect_device("auto")
        return torch.device(pref)
    if pref == "mps":
        mps = getattr(torch.backends, "mps", None)
        if mps is None or not mps.is_available():
            warnings.warn("MPS が利用できないため auto 選択にフォールバックします")
            return detect_device("auto")
        return torch.device("mps")
    return torch.device("cpu")


def resolve_compute_dtype(device: torch.device, prefer_bf16: bool = True) -> torch.dtype:
    """autocast で使う計算 dtype を決める (重みと router/norm は FP32 のまま)。

    - CUDA cc>=8.0 (A100/L4 等) : BF16 autocast
    - CUDA cc<8.0  (T4/P100 等) : FP16 autocast + GradScaler
    - MPS (Mac) / CPU           : FP32 (autocast なし)
    """
    if device.type == "cuda":
        major = torch.cuda.get_device_capability(device)[0]
        if prefer_bf16 and major >= 8:
            return torch.bfloat16
        return torch.float16
    if device.type == "xla":
        # TPU (torch_xla): bf16 autocast (router / norm / SSM 統計は FP32 固定のまま)
        return torch.bfloat16 if prefer_bf16 else torch.float32
    # MPS / CPU は FP32 で安全に回す
    return torch.float32


def autocast_ctx(device: torch.device, dtype: torch.dtype):
    """autocast context (FP32 のときは nullcontext)。"""
    if dtype not in (torch.bfloat16, torch.float16) or device.type == "cpu":
        return contextlib.nullcontext()
    if device.type == "xla":
        try:
            return torch.autocast(device_type="xla", dtype=dtype)
        except Exception:  # noqa: BLE001
            try:
                import torch_xla.amp as xla_amp  # type: ignore
                return xla_amp.autocast(device, dtype=dtype)
            except Exception:  # noqa: BLE001
                return contextlib.nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype)


def scaler_enabled(device: torch.device, compute_dtype: torch.dtype) -> bool:
    return device.type == "cuda" and compute_dtype == torch.float16


def enable_cuda_fast_paths(device: Optional[torch.device] = None,
                           force: bool = False) -> Dict[str, Any]:
    """v6.1: CUDA 環境で安全な高速化フラグを一括有効化する。

    - ``torch.backends.cuda.matmul.allow_tf32 = True`` (TF32 行列積; T4/A100 で FP32 行列積が速い)
    - ``torch.backends.cudnn.allow_tf32 = True`` / ``torch.backends.cudnn.benchmark = True``
      (depthwise conv の入力形は固定なのでベンチマーク選択が効く)
    - ``torch.set_float32_matmul_precision('high')``
    CUDA が使えない (CPU/MPS) 環境では何もしない。戻り値は適用後の状態。
    """
    state: Dict[str, Any] = {
        "enabled": False, "allow_tf32": None, "cudnn_allow_tf32": None,
        "cudnn_benchmark": None, "fp32_matmul_precision": None,
    }
    use_cuda = bool(force) or (device is not None and getattr(device, "type", None) == "cuda") \
        or torch.cuda.is_available()
    if not use_cuda:
        return state
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        state["allow_tf32"] = bool(torch.backends.cuda.matmul.allow_tf32)
    except Exception:  # noqa: BLE001
        pass
    try:
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
            state["cudnn_allow_tf32"] = bool(getattr(torch.backends.cudnn, "allow_tf32", False))
            state["cudnn_benchmark"] = bool(getattr(torch.backends.cudnn, "benchmark", False))
    except Exception:  # noqa: BLE001
        pass
    try:
        torch.set_float32_matmul_precision("high")
        state["fp32_matmul_precision"] = torch.get_float32_matmul_precision()
    except Exception:  # noqa: BLE001
        pass
    state["enabled"] = bool(state["allow_tf32"] or state["cudnn_benchmark"] or state["fp32_matmul_precision"])
    return state


# ---------------------------------------------------------------------------
# FP32 固定パラメータ (router / norm / sink / SSM 統計)
# ---------------------------------------------------------------------------
def is_fp32_kept_param(name: str) -> bool:
    """BF16 にキャストしても FP32 のまま保持するパラメータか (router / norm / sink / SSM 統計)。"""
    if name.endswith(".D") or name == "D":
        return True
    if any(k in name for k in ("router", "sink_logits", "dt_bias", "A_log")):
        return True
    parts = name.split(".")
    if any("norm" in p for p in parts) or name.endswith("norm.weight"):
        return True
    return False


def to_precision(model: nn.Module, dtype: torch.dtype) -> Dict[str, int]:
    """モデル重みを dtype へキャストする。router / norm / sink / SSM 統計は FP32 のまま保持。"""
    n_fp32 = 0
    n_cast = 0
    for name, p in model.named_parameters():
        if is_fp32_kept_param(name):
            if p.dtype != torch.float32:
                p.data = p.data.float()
            n_fp32 += 1
        else:
            if p.dtype != dtype:
                p.data = p.data.to(dtype)
            n_cast += 1
    for name, b in model.named_buffers():
        if "e_score_correction_bias" in name and b.dtype != torch.float32:
            b.data = b.data.float()
    return {"kept_fp32": n_fp32, "cast": n_cast, "dtype": str(dtype)}


# ---------------------------------------------------------------------------
# 保存 / 読み込み
# ---------------------------------------------------------------------------
def sha256_of_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dtype_from_str(s: str) -> torch.dtype:
    table = {"bfloat16": torch.bfloat16, "bf16": torch.bfloat16,
             "float16": torch.float16, "fp16": torch.float16,
             "float32": torch.float32, "fp32": torch.float32}
    if s not in table:
        raise ValueError(f"unknown dtype {s!r}; use one of {sorted(table)}")
    return table[s]


def default_training_log_template(cfg: KouunConfig) -> dict:
    return {
        "description": (
            "孤雲LLM 学習ログのテンプレート。train.py の TrainingLogger が "
            "同じスキーマで training_log.json に 1 step 1 行ずつ追記する。"
        ),
        "schema": {
            "step": "int: optimizer step",
            "tokens_seen": "int: cumulative tokens processed (all ranks)",
            "lr": "float: learning rate",
            "loss": "float: total loss = lm_loss + mtp_weight * mtp_loss",
            "lm_loss": "float: main next-token cross entropy",
            "mtp_loss": "float: MTP stage-1 (t+2 token) cross entropy",
            "mtp_weight": "float: MTP loss weight (initial 0.3 -> final 0.1)",
            "router_bias_min": "float: min aux-loss-free router bias",
            "router_bias_max": "float: max aux-loss-free router bias",
            "router_load_max_ratio": "float: max(expert_load)/mean(expert_load)",
            "grad_norm": "float: gradient norm before clipping",
            "elapsed_sec": "float: wall time",
            "timestamp": "str: ISO8601 UTC",
        },
        "defaults": {
            "config_name": cfg.name,
            "vocab_size": cfg.vocab_size,
            "mtp_loss_weight_initial": cfg.mtp_loss_weight_initial,
            "mtp_loss_weight_final": cfg.mtp_loss_weight_final,
            "capacity_factor": cfg.capacity_factor,
            "router_bias_update_rate": cfg.router_bias_update_rate,
            "max_seq_len": cfg.max_seq_len,
        },
        "rows": [],
    }


def _model_impl_info(model: KouunLLM, cfg: KouunConfig) -> Dict[str, Any]:
    attn_impl = "n/a"
    for layer in model.layers:
        if layer.layer_type == "attn":
            attn_impl = layer.mixer.impl
            break
    ssm_impl = next((l.mixer.impl for l in model.layers if l.layer_type == "ssm"), "n/a")
    return {
        "attention": attn_impl,
        "ssm": ssm_impl,
        "moe": (f"DeepSeekMoE (moe_mode={getattr(cfg, 'moe_mode', 'sparse')}, group-limited routing, "
                "aux-loss-free bias, capacity_factor=1.25 train / no drop eval)"),
        "mtp": "DeepSeek-V3 sequential 1-stage (shared embedding & tied LM head, dense SwiGLU FFN block)",
        "available_kernels": {
            "mamba_ssm": MAMBA_SSM_AVAILABLE,
            "flash_attn_v2": FLASH_ATTN_V2_AVAILABLE,
            "flash_attn_v3_sinks": FLASH_ATTN_V3_AVAILABLE,
            "safetensors": SAFETENSORS_AVAILABLE,
        },
    }


def save_bundle(model: KouunLLM, cfg: KouunConfig, out_dir: str,
                save_dtype: str = "float32",
                tokenizer_path: Optional[str] = None,
                extra_metadata: Optional[dict] = None,
                training_log: Optional[str] = None) -> dict:
    """モデルを 1 バンドル (フォルダ) として保存する。

    config.json / metadata.json / 重み (model.safetensors または pytorch_model.bin) /
    training_log_template.json / tokenizer.json (渡されていればコピー)
    """
    os.makedirs(out_dir, exist_ok=True)
    sdtype = dtype_from_str(save_dtype)

    # 1) config.json
    config_path = os.path.join(out_dir, "config.json")
    cfg_dict = cfg.to_dict()
    cfg_dict["architectures"] = ["KouunForCausalLM"]
    cfg_dict["model_type"] = "kouun"
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(cfg_dict, f, ensure_ascii=False, indent=2)
        f.write("\n")

    # 2) weights (tied lm_head.weight は重複を除いて保存。router/norm/sink/SSM 統計は FP32 のまま)
    state = model.state_dict()
    sd = {}
    fp32_tensors, cast_tensors = [], []
    for k, v in state.items():
        if k == "lm_head.weight":      # tied to embed_tokens.weight
            continue
        t = v.detach().cpu().contiguous()
        if t.is_floating_point():
            if k.endswith("e_score_correction_bias") or is_fp32_kept_param(k):
                t = t.float()
                fp32_tensors.append(k)
            else:
                t = t.to(sdtype)
                cast_tensors.append(k)
        sd[k] = t

    weight_info = {}
    if SAFETENSORS_AVAILABLE:
        from safetensors.torch import save_file
        weight_file = "model.safetensors"
        weight_path = os.path.join(out_dir, weight_file)
        save_file(sd, weight_path, metadata={
            "format": "pt",
            "architecture": "KouunForCausalLM",
            "tied": "lm_head.weight -> embed_tokens.weight",
            "saved_dtype": save_dtype,
        })
        weight_format = "safetensors"
    else:
        weight_file = "pytorch_model.bin"
        weight_path = os.path.join(out_dir, weight_file)
        torch.save(sd, weight_path)
        weight_format = "pytorch_state_dict"
    weight_info[weight_file] = {
        "format": weight_format,
        "bytes": os.path.getsize(weight_path),
        "sha256": sha256_of_file(weight_path),
        "num_tensors": len(sd),
        "saved_dtype": save_dtype,
    }

    # 3) tokenizer.json (任意)
    tokenizer_info: Dict[str, Any] = {"status": "not_included", "vocab_size": cfg.vocab_size}
    if tokenizer_path and os.path.exists(tokenizer_path):
        dst_tok = os.path.join(out_dir, "tokenizer.json")
        if os.path.abspath(tokenizer_path) != os.path.abspath(dst_tok):
            shutil.copyfile(tokenizer_path, dst_tok)
        try:
            from tokenizers import Tokenizer
            tok_vocab = len(Tokenizer.from_file(dst_tok).get_vocab())
        except Exception:  # noqa: BLE001
            tok_vocab = None
        tokenizer_info = {
            "status": "trained_and_included",
            "type": "Byte-level BPE (tokenizers)",
            "vocab_size": tok_vocab,
            "max_vocab_size": cfg.vocab_size,
            "special_tokens": ["<|bos|>", "<|eos|>", "<|pad|>", "<|unk|>"],
            "special_token_ids": {"bos": cfg.bos_token_id, "eos": cfg.eos_token_id,
                                  "pad": cfg.pad_token_id, "unk": 3},
            "path": "tokenizer.json",
        }

    # 4) metadata.json
    summary = summarize_parameters(model, cfg)
    meta = {
        "model_name": MODEL_DISPLAY_NAME,
        "config_name": cfg.name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "created_by": "Goun-AI",
        "stage": "base_model_initialized_pre_training",
        "training_executed": False,
        "design_doc": {"title": DESIGN_DOC_TITLE, "doc_id": DESIGN_DOC_ID},
        "architecture": {
            "model_type": "kouun",
            "architectures": ["KouunForCausalLM"],
            "layer_pattern": list(cfg.layer_pattern),
            "layer_types": cfg.layer_types,
            "n_layers": cfg.n_layers,
            "d_model": cfg.d_model,
            "vocab_size": cfg.vocab_size,
            "tie_word_embeddings": cfg.tie_word_embeddings,
            "max_seq_len": cfg.max_seq_len,
            "max_position_embeddings_target": cfg.max_position_embeddings_target,
            "mtp_stages": cfg.mtp_stages,
            "mtp_loss_weight_initial": cfg.mtp_loss_weight_initial,
            "mtp_loss_weight_final": cfg.mtp_loss_weight_final,
            "moe_mode": getattr(cfg, "moe_mode", "sparse"),
            "moe_router": getattr(cfg, "moe_router", "softmax"),
            "head_mode": getattr(cfg, "head_mode", "full"),
            "ssm_mode": getattr(cfg, "ssm_mode", "mamba2"),
            "residual_mode": getattr(cfg, "residual_mode", "std"),
            "use_engram": bool(getattr(cfg, "use_engram", False)),
            "use_titans_lite": bool(getattr(cfg, "use_titans_lite", False)),
            "compute_controller": bool(getattr(cfg, "compute_controller", False)),
        },
        "vocabulary": {
            "vocab_size": cfg.vocab_size,
            "engram_vocab_version": getattr(cfg, "engram_vocab_version", "v1"),
            "note": "config.vocab_size == embedding/LM head 行数。tokenizer の最大 ID はこれ未満に収まる",
        },
        "engram": (model.engram.metadata() if getattr(model, "engram", None) is not None else None),
        "parameters": {
            "total_parameters": summary["total_parameters"],
            "routing_bias_buffers": summary["routing_bias_buffers"],
            "total_including_buffers": summary["total_including_buffers"],
            "active_parameters": summary["active_parameters"],
            "embedding": summary["embedding"],
            "trunk": summary["trunk"],
            "mtp": summary["mtp"],
            "design_total": summary["design_total"],
            "design_active": summary["design_active"],
            "breakdown": summary["breakdown"],
        },
        "implementations": _model_impl_info(model, cfg),
        "precision": {
            "compute_dtype": cfg.compute_dtype,
            "router_dtype": cfg.router_dtype,
            "norm_dtype": cfg.norm_dtype,
            "saved_weight_dtype": save_dtype,
            "fp32_kept_tensor_count": len(fp32_tensors),
            "cast_tensor_count": len(cast_tensors),
        },
        "weight_tying": {
            "tie_word_embeddings": cfg.tie_word_embeddings,
            "tied": ["lm_head.weight -> embed_tokens.weight", "mtp LM head -> lm_head.weight"],
            "note": "lm_head.weight は state_dict から除いて保存 (embed_tokens.weight と同一)",
        },
        "weight_files": weight_info,
        "training_log": "training_log_template.json",
        "tokenizer": tokenizer_info,
    }
    if extra_metadata:
        meta.update(extra_metadata)
    metadata_path = os.path.join(out_dir, "metadata.json")
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
        f.write("\n")

    # 5) training_log_template.json
    log_template_path = os.path.join(out_dir, "training_log_template.json")
    with open(log_template_path, "w", encoding="utf-8") as f:
        json.dump(default_training_log_template(cfg), f, ensure_ascii=False, indent=2)
        f.write("\n")

    return {
        "bundle_dir": out_dir,
        "files": {
            "config": config_path,
            "metadata": metadata_path,
            "weights": weight_path,
            "training_log_template": log_template_path,
        },
        "weight_file": weight_file,
        "weight_bytes": os.path.getsize(weight_path),
        "save_dtype": save_dtype,
        "tokenizer_path": os.path.join(out_dir, "tokenizer.json") if tokenizer_info["status"] == "trained_and_included" else None,
    }


def load_bundle(out_dir: str, device: "str | torch.device" = "cpu", float32: Optional[bool] = None):
    """save_bundle で保存したバンドルを読み込み、モデルと config を返す。

    語彙不一致（config.vocab_size / tokenizer.json / 重みの行数）は明確なエラーで止める。
    戻り値: (model, cfg, info)
    """
    from .vocab import check_state_dict_vocab, check_tokenizer_vocab

    with open(os.path.join(out_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = KouunConfig.from_dict(json.load(f))
    tok_path = os.path.join(out_dir, "tokenizer.json")
    if os.path.exists(tok_path):
        check_tokenizer_vocab(tok_path, cfg.vocab_size, where=f"{out_dir}/tokenizer.json")
    st_path = os.path.join(out_dir, "model.safetensors")
    bin_path = os.path.join(out_dir, "pytorch_model.bin")
    if os.path.exists(st_path):
        from safetensors.torch import load_file
        sd = load_file(st_path, device="cpu")
        fmt = "safetensors"
    elif os.path.exists(bin_path):
        sd = torch.load(bin_path, map_location="cpu", weights_only=True)
        fmt = "pytorch_state_dict"
    else:
        raise FileNotFoundError(f"no weight file in {out_dir}")
    check_state_dict_vocab(sd, cfg.vocab_size, where=out_dir)
    model = KouunLLM(cfg)
    try:
        missing, unexpected = model.load_state_dict(sd, strict=False)
    except RuntimeError as e:
        raise RuntimeError(
            f"重みの形が config と一致しません ({out_dir}): {e}\n"
            "  語彙サイズ (vocab_size) やアーキテクチャ設定が学習時と一致しているか確認してください。"
        ) from e
    if set(missing) - {"lm_head.weight"}:
        raise RuntimeError("missing keys: " + str(sorted(set(missing) - {"lm_head.weight"})))
    if unexpected:
        raise RuntimeError(f"unexpected keys: {list(unexpected)}")
    tied = model.tie_weights()
    if float32 is None:
        float32 = torch.device(device).type != "cuda"
    if float32:
        for p in model.parameters():
            p.data = p.data.float()
        for b in model.buffers():
            if b.is_floating_point():
                b.data = b.data.float()
    model.to(device)
    model.eval()
    return model, cfg, {"format": fmt, "missing": list(missing), "unexpected": list(unexpected), "tied": tied}


def prepare_for_inference(model: KouunLLM, device: torch.device, dtype: Optional[torch.dtype] = None) -> KouunLLM:
    """推論用に dtype を整えて device へ移す。

    dtype=None (auto): Mac/CPU → float32、CUDA は BF16 対応なら bfloat16、未対応なら float32。
    chat.py は Mac MPS / CUDA で float16 を指定でき、問題があれば float32 にフォールバックする。
    float16 / bfloat16 のとき router / norm / sink / SSM 統計は FP32 のまま保持する。
    """
    if dtype is None:
        if device.type in ("cpu", "mps"):
            dtype = torch.float32
        else:
            # CUDA: BF16 ネイティブなら bfloat16 可、そうでなければ FP32 (T4 は BF16 非対応)
            major = torch.cuda.get_device_capability(device)[0]
            dtype = torch.bfloat16 if major >= 8 else torch.float32
    if dtype == torch.float32:
        for p in model.parameters():
            p.data = p.data.float()
        for b in model.buffers():
            if b.is_floating_point():
                b.data = b.data.float()
    else:
        # router / norm / sink / SSM 統計は FP32 のままにし、その他だけ dtype へ
        to_precision(model, dtype)
    model.to(device)
    model.eval()
    return model
