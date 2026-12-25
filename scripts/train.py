#!/usr/bin/env python3
"""孤雲LLM 学習スクリプト（単一デバイス / マルチ GPU DDP 両対応）。

■ Mac (MPS / CPU) や GPU 1 枚で:
    python scripts/train.py --data data/ --out outputs/kouun-0.05b --steps 600

■ Kaggle の GPU T4×2 で 2 枚とも使う (DDP):
    torchrun --standalone --nproc_per_node=2 scripts/train.py \
        --data /kaggle/input/xuexi-data-1 --out outputs/kouun-0.05b --steps 600

■ 動作:
  - データ: ローカル (.txt/.jsonl/.csv/.parquet/ディレクトリ再帰) と Hugging Face datasets に両対応
  - 精度 : T4 (cc<8.0) は FP16 autocast + GradScaler、BF16 対応 GPU は BF16、MPS / CPU は FP32
           router / RMSNorm / attention sink / SSM 統計 / router bias は常に FP32
  - DDP  : torchrun の環境変数 (RANK / LOCAL_RANK / WORLD_SIZE) を検知して自動で初期化。
           router の aux-loss-free bias は全 rank の負荷統計を all_reduce で合算してから更新するので
           全 rank で同じ bias を保つ。
  - 保存 : <out>/ に config.json, metadata.json, model.safetensors (または pytorch_model.bin),
           tokenizer.json, training_log.json, training_log_template.json を保存（rank 0 のみ）
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import sys
import time
import warnings
from datetime import datetime, timezone
from typing import Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from kouun.config import PRESETS, KouunConfig  # noqa: E402
from kouun.data import (  # noqa: E402
    CorpusSampler,
    DifficultyBlockSampler,
    PrefetchSampler,
    add_data_args,
    build_mixed_token_stream,
    doc_ids_from_tokens,
    parse_mix_spec,
    token_shards_from_paths,
    token_stream_from_args,
)
from kouun.io_utils import (  # noqa: E402
    autocast_ctx,
    detect_device,
    enable_cuda_fast_paths,
    is_fp32_kept_param,
    resolve_compute_dtype,
    save_bundle,
    scaler_enabled,
)
from kouun.losses import (  # noqa: E402
    build_sft_token_weights,
    linear_ce_mean,
    linear_ce_terms,
    linear_ce_tensor,
    repeated_target_mask,
    z_loss_term,
)
from kouun.model import KouunLLM, print_parameter_summary, summarize_parameters  # noqa: E402
from kouun.optim import LowMemoryAdamW, MuonAdamW, is_muon_parameter  # noqa: E402


# ---------------------------------------------------------------------------
# Loss: main next-token CE + MTP (t+2) CE × weight schedule (+ optional z-loss)
# ---------------------------------------------------------------------------
def _mtp_stage_list(mtp_logits):
    """v7 多段 MTP 対応: 単一テンソル / list のどちらでも stage の list に正規化する。"""
    if mtp_logits is None:
        return []
    if isinstance(mtp_logits, (list, tuple)):
        return list(mtp_logits)
    return [mtp_logits]


def apply_v9_arch_overrides(cfg: KouunConfig, fast_arch: str = "off", ffn_arch: Optional[str] = None,
                            dense_ff: Optional[int] = None,
                            attn_window: Optional[int] = None) -> KouunConfig:
    """v9: 高速アーキテクチャ上書き (--fast-arch / --ffn-arch / --dense-ff / --attn-window)。

    - fast_arch="turbo": 全層 GQA Attention (layer_pattern=("attn",)) + Dense SwiGLU FFN。
      層数・幅は現 config のまま。(dense_ff 未指定なら expert_ff*(1+top_k) = MoE active 3 expert と同容量)
    - ffn_arch / dense_ff / attn_window は個別上書き。
    """
    if fast_arch == "turbo":
        cfg = cfg.with_overrides(layer_pattern=("attn",), ffn_arch="dense",
                                 dense_ff=(int(cfg.expert_ff * (1 + cfg.top_k)) if dense_ff is None else int(dense_ff)))
    if ffn_arch is not None:
        cfg = cfg.with_overrides(ffn_arch=ffn_arch)
    if dense_ff is not None:
        cfg = cfg.with_overrides(dense_ff=int(dense_ff))
    if attn_window is not None:
        cfg = cfg.with_overrides(attn_window=int(attn_window))
    return cfg


def dynamic_micro_batch_at(progress: float, micro_batch: int, first: int = 16,
                           second: int = 0, switch_frac: float = 0.55) -> int:
    """v7 動的バッチスケジュール: progress < switch_frac は小バッチ (更新回数稼ぎ)、
    以降は大バッチ (安定収束)。

    second <= 0 なら --micro-batch を使う。first が second より大きい / 1 未満なら丸める。
    OOM 降格で --micro-batch が小さくなっても、first <= second の範囲で安全に動く。
    """
    mb2 = int(micro_batch) if int(second or 0) <= 0 else int(second)
    mb2 = max(1, mb2)
    mb1 = max(1, min(int(first), mb2))
    return mb1 if float(progress) < float(switch_frac) else mb2


def router_bias_update_rate_at(progress: float, base_rate: float,
                               start_mult: float = 2.5, end_mult: float = 0.35) -> float:
    """v7 MoE 負荷分散: aux-free router bias の更新率を序盤強め→終盤減衰 (線形)。"""
    t = min(max(float(progress), 0.0), 1.0)
    mult = float(start_mult) + (float(end_mult) - float(start_mult)) * t
    return float(base_rate) * max(0.0, mult)


# ---------------------------------------------------------------------------
# v8: 2 段仕上げ SFT 用の高密度コア抽出
# ---------------------------------------------------------------------------
DENSE_SFT_CATEGORIES = {"knowledge_qa", "math_step", "abstention", "explain_vs_code", "logic_puzzle"}
DENSE_SFT_ABSTENTION_CAP_DEFAULT = 0.04

_ABSTENTION_ANSWER_MARKERS = ("分かりません", "確認できません", "答えられません",
                              "i don't know", "can't verify", "can't predict", "can't answer")


def is_abstention_answer(text: str) -> bool:
    """回答部分が「分かりません / 確認できません / 答えられません」系の拒否・保留かを判定する。"""
    if not isinstance(text, str):
        return False
    body = text
    for marker in ("## 回答\n", "## Response\n"):
        if marker in body:
            body = body.split(marker)[-1]
    ans = body.strip().lower()
    if not ans:
        return False
    if not any(m in ans for m in _ABSTENTION_ANSWER_MARKERS):
        return False
    # 短い回答 (〜60 文字) で始まるものを abstention とみなす (「私はあなたの個人情報は持っていません。…」のような
    # 自然な自己紹介文は誤判定しない)。
    return len(ans) <= 60 and ans.startswith(("分かりません", "その情報", "その質問", "確認できません",
                                              "答えられません", "i don't know", "i can't", "that question"))


def _record_is_abstention(obj: dict) -> bool:
    cat = str(obj.get("category", "") or "")
    sub = str(obj.get("subcategory", "") or "")
    if cat == "abstention" or sub.startswith("abstention"):
        return True
    return is_abstention_answer(str(obj.get("text", "") or ""))


def cap_abstention_ratio(records, max_ratio: float = DENSE_SFT_ABSTENTION_CAP_DEFAULT,
                         seed: int = 0):
    """v8.1: 高密度コア中の abstention 比率を上限キャップする決定的サンプリング。

    ``records`` は {"text": str, "abstention": bool} の list (dict なら category から自動判定)。
    abstention 以外は全件残し、abstention は ``n_abs / total <= max_ratio`` になるよう
    決定的に等間隔抽出する。戻り値は (kept_records, stats)。
    """
    recs = []
    for r in records or []:
        if isinstance(r, dict):
            text = str(r.get("text", "") or "")
            if not text.strip():
                continue
            is_abs = bool(r.get("abstention", _record_is_abstention(r)))
            recs.append({"text": text, "abstention": is_abs})
        elif isinstance(r, str) and r.strip():
            recs.append({"text": r, "abstention": is_abstention_answer(r)})
    n_total = len(recs)
    n_abs = sum(1 for r in recs if r["abstention"])
    n_non = n_total - n_abs
    stats = {"input_docs": n_total, "input_abstention": n_abs, "cap": float(max_ratio),
             "kept_abstention": n_abs, "dropped_abstention": 0, "output_docs": n_total,
             "output_abstention_ratio": (n_abs / n_total) if n_total else 0.0}
    if n_abs == 0 or not (0.0 < float(max_ratio) < 1.0):
        return recs, stats
    if (n_abs / float(n_total)) <= float(max_ratio):
        return recs, stats
    # n_abs_kept / (n_non + n_abs_kept) <= r  <=>  n_abs_kept <= r/(1-r) * n_non
    allowed = int(math.floor(float(max_ratio) / (1.0 - float(max_ratio)) * n_non))
    allowed = max(0, min(n_abs, allowed))
    abs_positions = [i for i, r in enumerate(recs) if r["abstention"]]
    keep_idx = set()
    if allowed > 0:
        # 決定的に等間隔で残す (seed は並び順の開始オフセットに使う)
        step = len(abs_positions) / float(allowed)
        offset = (int(seed) % max(1, len(abs_positions))) / float(max(1, len(abs_positions)))
        for k in range(allowed):
            idx = int((k + offset) * step) % len(abs_positions)
            while abs_positions[idx] in keep_idx:
                idx = (idx + 1) % len(abs_positions)
            keep_idx.add(abs_positions[idx])
    kept = [r for i, r in enumerate(recs) if (not r["abstention"]) or (i in keep_idx)]
    stats.update({"kept_abstention": allowed, "dropped_abstention": n_abs - allowed,
                  "output_docs": len(kept),
                  "output_abstention_ratio": (allowed / float(len(kept))) if kept else 0.0})
    return kept, stats


def collect_dense_sft_records(files, text_field: Optional[str] = None, include_all: bool = False):
    """SFT ファイル群から高密度コア (priority=True またはコアカテゴリ) を dict で抽出する。"""
    records = []
    for f in files or []:
        ext = os.path.splitext(str(f))[1].lower()
        if ext in (".jsonl", ".ndjson", ".json"):
            try:
                with open(f, "r", encoding="utf-8") as fh:
                    raw_lines = fh.readlines()
            except OSError:
                continue
            for line in raw_lines:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:  # noqa: BLE001
                    continue
                if not isinstance(obj, dict):
                    continue
                text = obj.get("text")
                if not isinstance(text, str) or not text.strip():
                    continue
                if include_all or obj.get("priority") is True or str(obj.get("category", "")) in DENSE_SFT_CATEGORIES:
                    records.append({"text": text, "category": str(obj.get("category", "")),
                                    "subcategory": str(obj.get("subcategory", "")),
                                    "abstention": _record_is_abstention(obj)})
        else:
            try:
                from kouun.data import iter_documents
                for text in iter_documents([f], text_field=text_field, verbose=False):
                    if isinstance(text, str) and text.strip():
                        records.append({"text": text, "category": "",
                                        "abstention": is_abstention_answer(text)})
            except Exception:  # noqa: BLE001
                continue
    return records


def filter_dense_sft_texts(files, text_field: Optional[str] = None, include_all: bool = False,
                           abstention_cap: Optional[float] = None, seed: int = 0):
    """SFT ファイル群から高密度コア (priority=True またはコアカテゴリ) のテキストだけを抽出する。

    include_all=True なら全テキストを採用 (専用 --sft-dense-data 用)。
    v8.1: ``abstention_cap`` (例 0.04) を渡すと abstention の比率を上限キャップする。
    """
    records = collect_dense_sft_records(files, text_field=text_field, include_all=include_all)
    if abstention_cap is not None and 0.0 <= float(abstention_cap) < 1.0:
        records, _stats = cap_abstention_ratio(records, max_ratio=float(abstention_cap), seed=seed)
    return [r["text"] for r in records]


def mtp_loss_weight(step: int, total_steps: int, initial: float = 0.3, final: float = 0.1,
                    progress: Optional[float] = None) -> float:
    """MTP 損失重み: 学習初期 initial (0.3) → 後期 final (0.1) へ線形スケジュール。

    v6: ``progress`` (0→1) を渡すと壁時計進捗も考慮した進捗で減衰する
    (10 分プリセットの ``--mtp-weight-end 0.05`` と併用)。
    """
    if progress is None:
        if total_steps <= 1:
            return float(final)
        t = min(max(step / (total_steps - 1), 0.0), 1.0)
    else:
        t = min(max(float(progress), 0.0), 1.0)
    return float(initial + (final - initial) * t)


def causal_lm_loss(logits: torch.Tensor, labels: torch.Tensor, ignore_index: int = -100,
                   loss_weights: Optional[torch.Tensor] = None,
                   repeat_mask: Optional[torch.Tensor] = None,
                   unlikelihood_weight: float = 0.0):
    lf = logits if logits.dtype == torch.float32 else logits.float()
    return F.cross_entropy(lf.reshape(-1, logits.size(-1)), labels.reshape(-1),
                           ignore_index=ignore_index)


def _causal_terms(logits: torch.Tensor, labels: torch.Tensor, ignore_index: int = -100,
                  loss_weights: Optional[torch.Tensor] = None,
                  repeat_mask: Optional[torch.Tensor] = None,
                  unlikelihood_weight: float = 0.0,
                  selective_loss_alpha: float = 0.0,
                  token_ce_out: Optional[list] = None):
    """v5: 重み付き CE + Unlikelihood 項を返す (logits 経路用、ホスト同期なし)。

    v6: ``selective_loss_alpha`` > 0 で簡単トークン (正解確率が高い) の重みを
    ``1 - alpha * exp(-ce)`` に下げる Selective Loss。``token_ce_out`` に per-token CE を追記可能。

    戻り値: (ce_loss, ul_loss) のデバイステンソル。
    """
    lf = logits if logits.dtype == torch.float32 else logits.float()
    V = lf.size(-1)
    lf2 = lf.reshape(-1, V)
    y = labels.reshape(-1)
    valid = y != ignore_index
    sel_alpha = float(selective_loss_alpha or 0.0)
    sel_on = sel_alpha > 0.0
    weighted = (loss_weights is not None) or sel_on
    ul_on = repeat_mask is not None and float(unlikelihood_weight) >= 0.0
    want_tok = token_ce_out is not None
    if not weighted and not ul_on and not want_tok:
        return F.cross_entropy(lf2, y, ignore_index=ignore_index), lf2.new_zeros(())
    safe_y = torch.where(valid, y, torch.zeros_like(y))
    logZ = torch.logsumexp(lf2, dim=-1)
    tgt_logit = lf2.gather(-1, safe_y.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    raw = logZ - tgt_logit
    ce_tok = torch.where(valid, raw, torch.zeros_like(logZ))
    if want_tok:
        token_ce_out.append(ce_tok.detach())
    if weighted:
        w = torch.ones_like(ce_tok)
        if loss_weights is not None:
            w = loss_weights.reshape(-1).to(dtype=lf2.dtype, device=lf2.device)
            w = torch.where(valid, w, torch.zeros_like(w))
        if sel_on:
            sel_w = 1.0 - sel_alpha * torch.exp(-raw.detach().clamp(max=30.0))
            sel_w = torch.where(valid, sel_w, torch.zeros_like(sel_w))
            w = w * sel_w
        ce = (raw * w).sum() / w.sum().clamp(min=1e-8)
    else:
        ce = ce_tok.sum() / valid.sum().to(torch.float32).clamp(min=1.0)
    if ul_on:
        um = (repeat_mask.reshape(-1).to(device=lf2.device) & valid).to(lf2.dtype)
        p = torch.clamp(torch.exp(tgt_logit - logZ), max=1.0 - 1e-6)
        ul_tok = -torch.log1p(-p)
        ul = (ul_tok * um).sum() / um.sum().clamp(min=1.0)
    else:
        ul = lf2.new_zeros(())
    return ce, ul


def compute_kouun_loss_tensors(logits: torch.Tensor, mtp_logits: Optional[torch.Tensor],
                               labels: torch.Tensor, mtp_weight: float,
                               ignore_index: int = -100, z_loss: float = 0.0,
                               loss_weights: Optional[torch.Tensor] = None,
                               repeat_mask: Optional[torch.Tensor] = None,
                               unlikelihood_weight: float = 0.0,
                               selective_loss_alpha: float = 0.0,
                               token_ce_out: Optional[list] = None):
    """v3: メトリクスをデバイス上のテンソルのまま返す (ホスト同期なし)。

    v5: ``loss_weights`` [B,T] (トークン別重み: 目標 ids[:,1:] に合わせて [:,1:] を使う)、
        ``repeat_mask`` [B,T] + ``unlikelihood_weight`` で Unlikelihood 項を加算。
    v6: ``selective_loss_alpha`` で簡単トークンの重みを下げる。``token_ce_out`` は
        lm 部分の per-token CE を [B*(T-1)] で 1 要素追記する。
    """
    lm_slice = logits[:, :-1]
    lm_labels = labels[:, 1:]
    lm_w = loss_weights[:, 1:] if loss_weights is not None else None
    lm_rm = repeat_mask[:, 1:] if repeat_mask is not None else None
    lm_loss, ul_lm = _causal_terms(lm_slice, lm_labels, ignore_index=ignore_index,
                                   loss_weights=lm_w, repeat_mask=lm_rm,
                                   unlikelihood_weight=unlikelihood_weight,
                                   selective_loss_alpha=selective_loss_alpha,
                                   token_ce_out=token_ce_out)
    z_lm = z_loss_term(lm_slice, lm_labels, ignore_index=ignore_index) if z_loss else logits.new_zeros(())
    mtp_list = _mtp_stage_list(mtp_logits)
    mtp_parts = []
    z_mtp_parts = []
    for d, ml in enumerate(mtp_list):
        shift = d + 2               # 段 0: t+2, 段 1: t+3, ...
        if labels.size(1) <= shift:
            continue
        mtp_slice = ml[:, :-shift]
        mtp_labels = labels[:, shift:]
        mtp_w = loss_weights[:, shift:] if loss_weights is not None else None
        l_d, _ul_mtp = _causal_terms(mtp_slice, mtp_labels, ignore_index=ignore_index,
                                     loss_weights=mtp_w)
        mtp_parts.append(l_d)
        if z_loss:
            z_mtp_parts.append(z_loss_term(mtp_slice, mtp_labels, ignore_index=ignore_index))
    if mtp_parts:
        mtp_loss = torch.stack(mtp_parts).mean()
        z_mtp = torch.stack(z_mtp_parts).mean() if (z_loss and z_mtp_parts) else logits.new_zeros(())
    else:
        mtp_loss = logits.new_zeros(())
        z_mtp = logits.new_zeros(())
    z_term = z_loss * (z_lm + (mtp_weight * z_mtp if mtp_parts else 0.0)) if z_loss else logits.new_zeros(())
    ul_term = float(unlikelihood_weight) * ul_lm if repeat_mask is not None else logits.new_zeros(())
    loss = lm_loss + mtp_weight * mtp_loss + z_term + ul_term
    metrics = {
        "loss": loss.detach(),
        "lm_loss": lm_loss.detach(),
        "mtp_loss": mtp_loss.detach(),
        "mtp_weight": float(mtp_weight),
        "z_loss": z_term.detach(),
        "unlikelihood_loss": ul_lm.detach(),
    }
    return loss, metrics


def compute_kouun_loss(logits: torch.Tensor, mtp_logits: Optional[torch.Tensor], labels: torch.Tensor,
                       mtp_weight: float, ignore_index: int = -100, z_loss: float = 0.0):
    """main: 位置 t が token t+1 を予測 / MTP 1 段: 位置 t が token t+2 を予測。

    z_loss > 0 のとき、z-loss = z_loss * mean(logsumexp(logits)^2) を lm / mtp に同様に加算する
    （logits の暴走と loss スパイクを抑制）。
    戻り値の metrics は Python の float (互換 API)。学習ループは tensors 版を使う。
    """
    loss, met = compute_kouun_loss_tensors(logits, mtp_logits, labels, mtp_weight,
                                           ignore_index=ignore_index, z_loss=z_loss)
    metrics = {k: (float(v) if torch.is_tensor(v) else v) for k, v in met.items()}
    return loss, metrics


def compute_kouun_loss_hidden_tensors(h: torch.Tensor, mtp_h: Optional[torch.Tensor], lm_head,
                                      labels: torch.Tensor, mtp_weight: float,
                                      ignore_index: int = -100, chunk_size: Optional[int] = None,
                                      z_loss: float = 0.0,
                                      loss_weights: Optional[torch.Tensor] = None,
                                      repeat_mask: Optional[torch.Tensor] = None,
                                      unlikelihood_weight: float = 0.0,
                                      selective_loss_alpha: float = 0.0,
                                      token_ce_out: Optional[list] = None,
                                      ce_fp16: bool = False,
                                      mtp_skip: bool = False):
    """v3: 隠れ状態から直接 chunked linear CE。メトリクスはデバイステンソル (同期なし)。

    v5: ``loss_weights`` / ``repeat_mask`` / ``unlikelihood_weight`` を
        ``linear_ce_terms`` に渡して重み付き CE + Unlikelihood を計算する。
    v6: ``selective_loss_alpha`` / ``token_ce_out`` をそのまま渡す。
    v9: ``ce_fp16`` で FP16/BF16 logits のまま CE (FP32 cast 廃止)。``mtp_skip`` で
        MTP CE を省略する (MTP パラメータはゼロ寄与の項でグラフに繋ぎ、DDP の未使用を防ぐ)。
    """
    lm_loss, z_lm, _n_valid, ul_lm = linear_ce_terms(
        h[:, :-1], lm_head, labels[:, 1:], ignore_index=ignore_index,
        chunk_size=chunk_size, z_loss=z_loss,
        loss_weights=(loss_weights[:, 1:] if loss_weights is not None else None),
        repeat_mask=(repeat_mask[:, 1:] if repeat_mask is not None else None),
        unlikelihood_weight=unlikelihood_weight,
        selective_loss_alpha=selective_loss_alpha,
        token_ce_out=token_ce_out,
        ce_fp16=ce_fp16,
    )
    mtp_h_list = _mtp_stage_list(mtp_h)
    mtp_h_parts = []
    z_h_parts = []
    mtp_dummy = lm_loss.new_zeros(())
    for d, mh in enumerate(mtp_h_list):
        shift = d + 2
        if labels.size(1) <= shift:
            continue
        if mtp_skip:
            # v9: 終盤 / 半周期化で MTP CE (lm_head 投影 + logsumexp) を省略。
            # MTP のパラメータはゼロ倍の項でグラフに繋ぎ、DDP find_unused=False を保つ。
            mtp_dummy = mtp_dummy + mh.float().sum() * 0.0
            continue
        l_d, z_d, _, _ul = linear_ce_terms(
            mh[:, :-shift], lm_head, labels[:, shift:], ignore_index=ignore_index,
            chunk_size=chunk_size, z_loss=z_loss,
            loss_weights=(loss_weights[:, shift:] if loss_weights is not None else None),
            repeat_mask=None, unlikelihood_weight=0.0,
            ce_fp16=ce_fp16,
        )
        mtp_h_parts.append(l_d)
        z_h_parts.append(z_d)
    if mtp_h_parts:
        mtp_loss = torch.stack(mtp_h_parts).mean()
        z_mtp = torch.stack(z_h_parts).mean() if z_loss else lm_loss.new_zeros(())
    else:
        mtp_loss = lm_loss.new_zeros(())
        z_mtp = lm_loss.new_zeros(())
    loss = lm_loss + mtp_weight * mtp_loss
    z_term = z_loss * (z_lm + mtp_weight * z_mtp) if z_loss else lm_loss.new_zeros(())
    ul_term = float(unlikelihood_weight) * ul_lm if repeat_mask is not None else lm_loss.new_zeros(())
    loss = loss + ul_term + mtp_dummy
    metrics = {
        "loss": loss.detach(),
        "lm_loss": lm_loss.detach(),
        "mtp_loss": mtp_loss.detach(),
        "mtp_weight": float(mtp_weight),
        "z_loss": z_term.detach(),
        "unlikelihood_loss": ul_lm.detach(),
    }
    return loss, metrics


def compute_kouun_loss_hidden(h: torch.Tensor, mtp_h: Optional[torch.Tensor], lm_head,
                              labels: torch.Tensor, mtp_weight: float,
                              ignore_index: int = -100, chunk_size: Optional[int] = None,
                              z_loss: float = 0.0):
    """隠れ状態から直接 chunked linear CE（巨大 logits を作らない）。

    ``compute_kouun_loss`` と loss・勾配が一致する（full と chunked は数値誤差以内）。
    戻り値の metrics は Python の float (互換 API)。
    """
    loss, met = compute_kouun_loss_hidden_tensors(h, mtp_h, lm_head, labels, mtp_weight,
                                                  ignore_index=ignore_index, chunk_size=chunk_size,
                                                  z_loss=z_loss)
    metrics = {k: (float(v) if torch.is_tensor(v) else v) for k, v in met.items()}
    return loss, metrics


# ---------------------------------------------------------------------------
# Optimizer / LR schedule / data sampler / logger
# ---------------------------------------------------------------------------
def _pick_foreach(params) -> bool:
    """foreach AdamW が使えるか (XLA/TPU では使わない)。"""
    if not params:
        return False
    return not any(getattr(p, "device", None) is not None and p.device.type == "xla" for p in params)


def _clip_grad_norm(model_params, max_norm: float, device: torch.device) -> torch.Tensor:
    """clip_grad_norm_ (可能なら foreach=True で 1 本のカーネル群にまとめる)。"""
    if device.type in ("cuda", "cpu"):
        try:
            return torch.nn.utils.clip_grad_norm_(model_params, max_norm, foreach=True)
        except TypeError:
            pass
    return torch.nn.utils.clip_grad_norm_(model_params, max_norm)

def finalize_skipped_step(scaler, optimizer) -> None:
    """非有限 loss/grad で step をスキップするときの後始末。

    GradScaler 有効時は呼び出し前に scaler.unscale_(optimizer) が済んでいる。
    ここで scaler.update() を呼ばずに continue すると GradScaler の内部状態が
    UNSCALED のまま残り、次 step の unscale_() が
    ``unscale_() has already been called on this optimizer since the last update()``
    で落ちる (v4 実走 step 2621 で顕在化)。update() でスケールを戻し状態をリセットする。
    """
    optimizer.zero_grad(set_to_none=True)
    if scaler.is_enabled():
        scaler.update()


def build_optimizer(model: torch.nn.Module, lr: float = 5e-4, weight_decay: float = 0.1,
                    use_fused: Optional[bool] = None, beta1: float = 0.9, beta2: float = 0.95,
                    optimizer: str = "adamw", muon_lr: Optional[float] = None,
                    muon_momentum: float = 0.95, muon_nesterov: bool = True,
                    muon_ns_steps: int = 5, optimizer_bits: int = 32):
    """ハイブリッド・オプティマイザ。

    - weight decay は 2D 以上の隠れ層重みのみ（norm / bias / 1D / embedding / router / SSM 統計は 0.0）
    - optimizer="adamw": 通常の AdamW（betas=(beta1, beta2), CUDA なら fused=True）
    - optimizer="muon" : 2D 隠れ層重みに Muon（Newton-Schulz 直交化）、その他は AdamW
    - v8 ``optimizer_bits`` 16 / 8: AdamW の optimizer states を bfloat16 / ブロック int8 で保持する
      ``LowMemoryAdamW`` を使う（0.25B/0.5B の VRAM 削減）。Muon は対象外（32 のまま）。
    """
    decay, no_decay, muon_decay, muon_no_decay = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        lname = name.lower()
        is_no_decay = (
            p.ndim < 2
            or lname.endswith(".bias")
            or "embed_tokens" in lname          # embedding は減衰させない
            or is_fp32_kept_param(name)          # router / norm / sink / SSM 統計は減衰させない
            or lname.endswith(".d")
        )
        if optimizer == "muon" and is_muon_parameter(name, p):
            (muon_no_decay if is_no_decay else muon_decay).append(p)
        else:
            (no_decay if is_no_decay else decay).append(p)
    groups = []
    if decay:
        groups.append({"params": decay, "weight_decay": weight_decay, "use_muon": False, "lr_scale": 1.0})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0, "use_muon": False, "lr_scale": 1.0})
    if muon_decay:
        groups.append({"params": muon_decay, "weight_decay": weight_decay, "use_muon": True, "lr_scale": 1.0})
    if muon_no_decay:
        groups.append({"params": muon_no_decay, "weight_decay": 0.0, "use_muon": True, "lr_scale": 1.0})

    if optimizer == "muon":
        # CPU 比較実測 (tiny 50 step): AdamW lr=3e-3 より Muon lr=1e-2 が大きく勝つ。
        # 未指定時は AdamW lr の 8 倍 (最低 1e-2) を Muon グループに使う。
        m_lr = float(max(lr * 8.0, 1e-2) if muon_lr is None else muon_lr)
        lr_scale = (m_lr / lr) if lr > 0 else 1.0
        for g in groups:
            g["lr"] = m_lr if g["use_muon"] else lr
            g["lr_scale"] = lr_scale if g["use_muon"] else 1.0
        if use_fused is None:
            params = decay + no_decay
            use_fused = bool(params) and all(p.is_cuda for p in params)
        opt = MuonAdamW(groups, lr=lr, betas=(beta1, beta2), eps=1e-8, weight_decay=weight_decay,
                        muon_momentum=muon_momentum, muon_nesterov=muon_nesterov,
                        ns_steps=muon_ns_steps, use_fused=use_fused)
        setattr(opt, "_kouun_fused", bool(getattr(opt, "_kouun_fused", False)))
        return opt

    # ---- v8: 省メモリ AdamW (optimizer states を 16bit / 8bit で保持) ----
    if optimizer == "adamw" and int(optimizer_bits) in (8, 16):
        mem_groups = [{"params": g["params"], "weight_decay": g["weight_decay"], "lr_scale": 1.0}
                      for g in groups]
        mem_opt = LowMemoryAdamW(mem_groups, lr=lr, betas=(beta1, beta2), eps=1e-8,
                                 weight_decay=weight_decay, bits=int(optimizer_bits))
        setattr(mem_opt, "_kouun_fused", False)
        setattr(mem_opt, "_kouun_mem_bits", int(optimizer_bits))
        return mem_opt
    # ---- AdamW ----
    adam_groups = [{"params": g["params"], "weight_decay": g["weight_decay"], "lr_scale": 1.0}
                   for g in groups]
    if use_fused is None:
        params = decay + no_decay
        use_fused = bool(params) and all(p.is_cuda for p in params)
    fused_used = False
    if use_fused:
        try:
            opt = torch.optim.AdamW(adam_groups, lr=lr, betas=(beta1, beta2), eps=1e-8, fused=True)
            fused_used = True
        except (TypeError, RuntimeError) as e:  # noqa: PERF203
            warnings.warn(f"fused AdamW を利用できないため通常 AdamW にフォールバックします: {e}")
            opt = torch.optim.AdamW(adam_groups, lr=lr, betas=(beta1, beta2), eps=1e-8, foreach=_pick_foreach(decay + no_decay))
    else:
        # v3: foreach=True でパラメータごとの step_t.item() 同期 (1 step に数百回) を無くす
        opt = torch.optim.AdamW(adam_groups, lr=lr, betas=(beta1, beta2), eps=1e-8,
                                foreach=_pick_foreach(decay + no_decay))
    setattr(opt, "_kouun_fused", fused_used)
    return opt


def lr_at(step: int, total_steps: int, base_lr: float, warmup_steps: int,
          min_lr_ratio: float = 0.1, schedule: str = "cosine", decay_frac: float = 0.2,
          min_lr: Optional[float] = None, elapsed_frac: Optional[float] = None,
          warmup_frac: float = 0.0) -> float:
    """学習率スケジュール。

    - cosine: warmup → cosine decay（従来どおり）
    - wsd   : warmup → stable（一定 lr）→ ラスト decay_frac（既定 20%）だけ cos で min_lr へ
              ``elapsed_frac``（経過時間 / time_limit）が step 進捗より進んでいればそちらを
              使うので、step 上限に届かず途中打ち切りになっても必ず谷底まで降りる。
    - v6 ``warmup_frac`` > 0: 総 progress（step 進捗と elapsed_frac の大きい方）の
      最初 warmup_frac (例 0.03 = 3%) で warmup し、残りを schedule に使う (10 分プリセット用)。
    """
    floor = base_lr * min_lr_ratio if min_lr is None else float(min_lr)
    time_driven = (total_steps is None) or (int(total_steps) <= 0)   # v6.1: --steps 0 (時間主導)
    if warmup_frac and float(warmup_frac) > 0.0:
        p = 0.0 if time_driven else step / max(1, total_steps - 1)
        if elapsed_frac is not None:
            p = max(p, min(max(float(elapsed_frac), 0.0), 1.0))
        elif time_driven:
            p = 1.0
        p = min(max(p, 0.0), 1.0)
        wf = min(max(float(warmup_frac), 1e-6), 0.95)
        if p < wf:
            return base_lr * (p / wf)
        progress = min(max((p - wf) / max(1e-9, 1.0 - wf), 0.0), 1.0)
        if schedule == "wsd":
            start = 1.0 - max(0.0, min(1.0, float(decay_frac)))
            if progress <= start:
                return base_lr
            t = (progress - start) / max(1e-9, 1.0 - start)
            t = min(max(t, 0.0), 1.0)
            return floor + (base_lr - floor) * 0.5 * (1.0 + math.cos(math.pi * t))
        return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress)))
    if step < warmup_steps:
        return base_lr * (step + 1) / max(1, warmup_steps)
    if time_driven:
        progress = (min(max(float(elapsed_frac), 0.0), 1.0) if elapsed_frac is not None else 1.0)
    else:
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(max(progress, 0.0), 1.0)
    if schedule == "wsd":
        if elapsed_frac is not None:
            progress = max(progress, min(max(elapsed_frac, 0.0), 1.0))
        start = 1.0 - max(0.0, min(1.0, float(decay_frac)))
        if progress <= start:
            return base_lr
        t = (progress - start) / max(1e-9, 1.0 - start)
        t = min(max(t, 0.0), 1.0)
        return floor + (base_lr - floor) * 0.5 * (1.0 + math.cos(math.pi * t))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress)))


def lr_at_tokens(tokens_seen: float, total_tokens: float, tokens_per_step: int,
                 base_lr: float, warmup_steps: int, min_lr_ratio: float = 0.1,
                 schedule: str = "cosine", decay_frac: float = 0.2,
                 min_lr: Optional[float] = None, elapsed_frac: Optional[float] = None,
                 warmup_frac: float = 0.0) -> float:
    """v5 ⑨ Token-Based LR Schedule: 累計トークン数から学習率を引く。

    「累計トークン / 1 step あたりトークン数」を有効 step とみなして lr_at に委譲する。
    tokens_per_step = steps × tokens_per_step のとき step 基準と完全に同じ値になる。
    Reset 後も tokens_seen を復元すれば LR が初期値 (5e-4/8e-4) に戻り直さない。
    """
    if float(total_tokens) <= 0.0:
        # v6.1: 予定トークン数なし (--steps 0 + --time-limit): 経過時間割合だけを進捗にする
        return lr_at(0, 0, base_lr, warmup_steps, min_lr_ratio=min_lr_ratio,
                     schedule=schedule, decay_frac=decay_frac, min_lr=min_lr,
                     elapsed_frac=elapsed_frac, warmup_frac=warmup_frac)
    tps = max(1, int(tokens_per_step))
    eff_step = float(tokens_seen) / float(tps)
    eff_total = max(1.0, float(total_tokens) / float(tps))
    return lr_at(eff_step, eff_total, base_lr, warmup_steps, min_lr_ratio=min_lr_ratio,
                 schedule=schedule, decay_frac=decay_frac, min_lr=min_lr, elapsed_frac=elapsed_frac,
                 warmup_frac=warmup_frac)


class TrainingLogger:
    """training_log.json に 1 step 1 行ずつ追記する。

    v3: row にはデバイス上のテンソル値をそのまま入れておき、flush() / materialize() の
        ときだけ .item() で Python 値にする (毎 step のホスト同期を避ける)。
    """

    def __init__(self, path: str, defaults: Optional[dict] = None):
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.defaults = defaults or {}
        self.data = dict(self.defaults)
        self.data.setdefault("rows", [])
        self._flushed = 0

    def log(self, row: dict) -> None:
        row = dict(row)
        row.setdefault("timestamp", datetime.now(timezone.utc).isoformat())
        self.data["rows"].append(row)

    def materialize(self) -> None:
        for row in self.data["rows"][self._flushed:]:
            for k, v in list(row.items()):
                if torch.is_tensor(v):
                    row[k] = float(v.item()) if v.numel() == 1 else [float(x) for x in v.reshape(-1).tolist()]
        self._flushed = len(self.data["rows"])

    def flush(self) -> None:
        self.materialize()
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False, indent=2)
            f.write("\n")


# ---------------------------------------------------------------------------
# 評価 (固定 eval バッチでの lm / mtp loss と top-1 accuracy)
# ---------------------------------------------------------------------------
def evaluate_loss(model: KouunLLM, eval_ids: torch.Tensor, eval_labels: torch.Tensor,
                  device: torch.device, compute_dtype: torch.dtype, mtp_weight: float,
                  z_loss: float = 0.0, chunk_size: Optional[int] = None,
                  boundary_mask: bool = False) -> dict:
    was_training = model.training
    model.eval()
    adaptive = getattr(getattr(model, "cfg", None), "head_mode", "full") == "adaptive"
    doc_ids = None
    if boundary_mask:
        bos_id = int(getattr(getattr(model, "cfg", None), "bos_token_id", 0))
        doc_ids = doc_ids_from_tokens(eval_ids, bos_id=bos_id)
    if adaptive:
        with torch.inference_mode(), autocast_ctx(device, compute_dtype):
            h, mtp_h = model(eval_ids, output_hidden_states=True, doc_ids=doc_ids)
            mtp_list = _mtp_stage_list(mtp_h)
            loss, _ = compute_kouun_loss_hidden(h, mtp_h, model.lm_head, eval_labels, mtp_weight,
                                               z_loss=z_loss, chunk_size=chunk_size or 512)
            lm_loss, _ = linear_ce_mean(h[:, :-1], model.lm_head, eval_labels[:, 1:],
                                         chunk_size=chunk_size or 512)
            stage_losses = []
            for d, mh in enumerate(mtp_list):
                shift = d + 2
                if eval_labels.size(1) <= shift:
                    continue
                ml_d, _ = linear_ce_mean(mh[:, :-shift], model.lm_head, eval_labels[:, shift:],
                                         chunk_size=chunk_size or 512)
                stage_losses.append(ml_d)
            mtp_loss = torch.stack(stage_losses).mean() if stage_losses else lm_loss.new_zeros(())
            met = {"loss": float(loss.detach().cpu()), "lm_loss": float(lm_loss.detach().cpu()),
                   "mtp_loss": float(mtp_loss.detach().cpu()), "mtp_weight": float(mtp_weight),
                   "z_loss": 0.0}
            logits = model._project(h)
            lm_pred = logits[:, :-1].argmax(-1)
            met["lm_top1_acc"] = float((lm_pred == eval_labels[:, 1:]).float().mean().cpu())
            accs = []
            for d, mh in enumerate(mtp_list):
                shift = d + 2
                if eval_labels.size(1) <= shift:
                    continue
                mlogits = model._project(mh)
                mtp_pred = mlogits[:, :-shift].argmax(-1)
                accs.append((mtp_pred == eval_labels[:, shift:]).float().mean())
            met["mtp_top1_acc"] = float(torch.stack(accs).mean().cpu()) if accs else 0.0
        if was_training:
            model.train()
        return met
    with torch.inference_mode(), autocast_ctx(device, compute_dtype):
        logits, mtp_logits = model(eval_ids, doc_ids=doc_ids)
    _, met = compute_kouun_loss(logits, mtp_logits, eval_labels, mtp_weight, z_loss=z_loss)
    with torch.inference_mode():
        lm_pred = logits[:, :-1].argmax(-1)
        met["lm_top1_acc"] = float((lm_pred == eval_labels[:, 1:]).float().mean().cpu())
        accs = []
        for d, ml in enumerate(_mtp_stage_list(mtp_logits)):
            shift = d + 2
            if eval_labels.size(1) <= shift:
                continue
            mtp_pred = ml[:, :-shift].argmax(-1)
            accs.append((mtp_pred == eval_labels[:, shift:]).float().mean())
        met["mtp_top1_acc"] = float(torch.stack(accs).mean().cpu()) if accs else 0.0
    if was_training:
        model.train()
    return met


# ---------------------------------------------------------------------------
# 保存ヘルパー
# ---------------------------------------------------------------------------
def _save_trained_bundle(base_model: KouunLLM, cfg: KouunConfig, out_dir: str, save_dtype: str,
                         tokenizer_path: Optional[str], training_summary: Optional[dict],
                         stage: str = "base_model_trained",
                         training_log_path: Optional[str] = None) -> dict:
    info = save_bundle(
        base_model, cfg, out_dir, save_dtype=save_dtype, tokenizer_path=tokenizer_path,
        extra_metadata={
            "model_name": f"Kouun LLM {cfg.name.upper()} (Trained)",
            "stage": stage,
            "training_executed": training_summary is not None,
            "training": training_summary,
            "training_log": "training_log.json",
        },
    )
    meta_path = os.path.join(out_dir, "metadata.json")
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    meta["training_log"] = "training_log.json"
    files = {
        "config.json": os.path.getsize(os.path.join(out_dir, "config.json")),
        "metadata.json": os.path.getsize(meta_path),
    }
    tok_dst = os.path.join(out_dir, "tokenizer.json")
    if os.path.exists(tok_dst):
        files["tokenizer.json"] = os.path.getsize(tok_dst)
    if training_log_path and os.path.exists(training_log_path):
        files["training_log.json"] = os.path.getsize(training_log_path)
    files[info["weight_file"]] = os.path.getsize(info["files"]["weights"])
    meta["files"] = files
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return info


def _load_weights_into(model: KouunLLM, bundle_dir: str) -> None:
    st_path = os.path.join(bundle_dir, "model.safetensors")
    bin_path = os.path.join(bundle_dir, "pytorch_model.bin")
    if os.path.exists(st_path):
        from safetensors.torch import load_file
        sd = load_file(st_path, device="cpu")
    elif os.path.exists(bin_path):
        sd = torch.load(bin_path, map_location="cpu", weights_only=True)
    else:
        raise FileNotFoundError(f"再開元の重みが見つかりません: {bundle_dir}")
    missing, unexpected = model.load_state_dict(sd, strict=False)
    model.tie_weights()
    extra = sorted(set(missing) - {"lm_head.weight"})
    if extra:
        raise RuntimeError(f"resume: missing keys: {extra}")
    if unexpected:
        raise RuntimeError(f"resume: unexpected keys: {list(unexpected)}")


# ---------------------------------------------------------------------------
# 引数
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="孤雲LLM 学習 (Mac MPS/CPU / CUDA 1GPU / CUDA マルチGPU DDP)")
    add_data_args(p)
    p.add_argument("--preset", default="0.1b", choices=list(PRESETS),
                   help="モデル規模プリセット (v5 既定 0.1b; 0.05b も完全維持)")
    p.add_argument("--tiny-model", action="store_true",
                   help="動作確認用の極小モデル (d_model=64, n_q=1, expert_ff=16)。demo / テスト用")
    p.add_argument("--vocab-size", default="65536",
                   help="埋め込み語彙サイズ。数値 / auto (トークナイザ実測に合わせる) / 既定 65536")
    p.add_argument("--tokenizer", default=None, help="tokenizer.json のパス (既定: <out>/tokenizer.json)")
    p.add_argument("--out", default=None, help="保存先フォルダ (既定: outputs/kouun-<preset>)")
    p.add_argument("--steps", type=int, default=600,
                   help="学習 step 数 (既定 600)。0 以下で「予定ステップなし」の時間主導 (--time-limit 必須): "
                        "LR/WSD/SFT/EMA/MTP/curriculum の進捗を経過時間割合 elapsed/time_limit だけで取る (v6.1)")
    p.add_argument("--seq-len", type=int, default=256, help="系列長 (既定 256)")
    p.add_argument("--micro-batch", type=int, default=8, help="1 回の forward のバッチ (既定 8)")
    p.add_argument("--grad-accum", type=int, default=1, help="勾配蓄積数 (既定 1)")
    p.add_argument("--lr", type=float, default=8e-4, help="max_lr (v5 既定 8e-4, ADAMW)")
    p.add_argument("--warmup-steps", type=int, default=20)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--time-limit", type=float, default=0.0, help="学習ループの壁時計上限 秒 (0=無制限)")
    p.add_argument("--save-every", type=int, default=200, help="N step ごとにチェックポイント保存 (0=最終のみ)")
    p.add_argument("--eval-batch", type=int, default=4)
    p.add_argument("--eval-every", type=int, default=0, help="N step ごとに eval (0=最初と最後のみ)")
    p.add_argument("--final-save-dtype", default="float32", choices=["float32", "bfloat16", "float16"])
    p.add_argument("--seed", type=int, default=20261223)
    p.add_argument("--device", default="auto", help="auto | cpu | mps | cuda | cuda:N (既定 auto)")
    p.add_argument("--backend", default="auto", choices=["auto", "cuda", "mps", "cpu", "tpu"],
                   help="実行バックエンド。auto は CUDA→MPS→CPU を自動選択 (既定 auto)。"
                        "tpu は torch_xla (xm.xla_device) を使う")
    p.add_argument("--moe-mode", default=None, choices=["sparse", "capacity", "lora"],
                   help="MoE dispatch 方式。sparse=可変長 (通常の既定), capacity=固定 shape padded "
                        "(TPU / torch.compile 向け; --backend tpu で未指定なら capacity), "
                        "lora=LoRA-MoE (共通ベース FFN + 低ランクアダプタ n_lora_experts 個)")
    p.add_argument("--moe-router", default=None, choices=["softmax", "relu"],
                   help="ルーター方式。softmax=現行 (既定), relu=ReMoE (ReLU ゲートで 0〜複数個を動的選択)")
    p.add_argument("--n-lora-experts", type=int, default=None, help="LoRA-MoE の低ランクアダプタ数 (既定 64)")
    p.add_argument("--lora-rank", type=int, default=None, help="LoRA-MoE の rank (既定 8)")
    p.add_argument("--head-mode", default=None, choices=["full", "adaptive"],
                   help="LM head 方式。full=通常の tied linear (既定), adaptive=2 段 clustered softmax")
    p.add_argument("--adaptive-core-size", type=int, default=None, help="adaptive head のコア語彙数 (既定 2048)")
    p.add_argument("--adaptive-cluster-size", type=int, default=None, help="adaptive head の 1 クラスタサイズ (既定 256)")
    p.add_argument("--lr-schedule", default="cosine", choices=["cosine", "wsd"],
                   help="学習率スケジュール。cosine=従来, wsd=warmup-stable-decay (ラスト 20%% decay)")
    p.add_argument("--wsd-decay-frac", type=float, default=0.2, help="wsd の decay 区間の割合 (既定 0.2)")
    p.add_argument("--min-lr", type=float, default=None,
                   help="最小学習率 (未指定は --min-lr-ratio × --lr)")
    p.add_argument("--ema", action="store_true",
                   help="EMA/SWA: 終盤の重み平均を保持し最終チェックポイントに保存")
    p.add_argument("--ema-decay", type=float, default=0.995, help="EMA の減衰率 (既定 0.995)")
    p.add_argument("--ema-start-frac", type=float, default=0.7,
                   help="この進捗割合から EMA 平均をはじめる (既定 0.7 = 後半 30%%)")
    p.add_argument("--final-mix", default=None,
                   help="ラスト --final-mix-frac で比重を上げる対話・知識系データ (カンマ区切り名。例: oasst_ja,wiki_ja)")
    p.add_argument("--final-mix-frac", type=float, default=0.15, help="終盤ブースト区間の割合 (既定 0.15)")
    p.add_argument("--final-mix-ratio", type=float, default=0.5,
                   help="終盤ブースト区間でバッチに占める boost データの割合 (既定 0.5)")
    p.add_argument("--sft-data", default=None,
                   help="v4 SFT 仕上げ用データ (カンマ区切りのファイル/ディレクトリ。例: data/sft/sft.jsonl)")
    p.add_argument("--sft-dir", default=None,
                   help="v4 SFT 仕上げ用データのディレクトリ (中を再帰的に読む。例: data/sft)")
    p.add_argument("--sft-frac", type=float, default=0.15,
                   help="学習のラスト何割を SFT フェーズにするか (既定 0.15)")
    p.add_argument("--sft-ratio", type=float, default=0.7,
                   help="SFT フェーズでバッチに占める SFT データの割合 (既定 0.7)")
    p.add_argument("--sft-final-frac", type=float, default=0.0,
                   help="v8: 2 段仕上げ SFT の最終フェーズ割合 (学習全体のラスト何割かを高密度コアで締める。0=off)")
    p.add_argument("--sft-dense-ratio", type=float, default=0.8,
                   help="v8: 最終 SFT フェーズでバッチに占める高密度コア (priority) データの割合 (既定 0.8)")
    p.add_argument("--sft-dense-data", default=None,
                   help="v8: 高密度コア SFT の専用データ (省略時は --sft-data の JSONL から priority/コアカテゴリを自動抽出)")
    p.add_argument("--sft-dense-abstention-cap", type=float, default=DENSE_SFT_ABSTENTION_CAP_DEFAULT,
                   help="v8.1: 最終 SFT 高密度コアで abstention が占める比率の上限 (既定 0.04 = 4%%。0 でキャップ無効)")
    p.add_argument("--ce-mode", default="auto", choices=["auto", "chunked", "full"],
                   help="cross entropy の計算方式。auto=CUDA なら chunked / CPU は full, chunked=チャンクごとに "
                        "linear+CE (ピーク VRAM 削減), full=一括 logits")
    p.add_argument("--ce-chunk-size", type=int, default=1024,
                   help="chunked CE の 1 チャンクあたりトークン数 (既定 1024)")
    p.add_argument("--z-loss", type=float, default=1e-4,
                   help="z-loss 係数 z_loss * mean(logsumexp(logits)^2) (既定 1e-4、0 で無効)")
    p.add_argument("--optimizer", default="adamw", choices=["adamw", "muon"],
                   help="最適化器。adamw=通常 AdamW, muon=2D 隠れ層重みに Muon + それ以外 AdamW のハイブリッド")
    p.add_argument("--optimizer-bits", type=int, default=32, choices=[32, 16, 8],
                   help="v8: AdamW の optimizer states ビット数。32=FP32 標準(既定), 16=BF16 保存, 8=ブロック int8 量子化 (省メモリ・0.25B/0.5B 推奨)")
    p.add_argument("--beta1", type=float, default=0.9, help="AdamW beta1 (既定 0.9)")
    p.add_argument("--beta2", type=float, default=0.95, help="AdamW beta2 (既定 0.95)")
    p.add_argument("--muon-lr", type=float, default=None,
                   help="Muon グループの学習率 (未指定は --lr)")
    p.add_argument("--muon-momentum", type=float, default=0.95, help="Muon 運動量 (既定 0.95)")
    p.add_argument("--no-muon-nesterov", action="store_true", help="Muon の Nesterov を無効化")
    p.add_argument("--muon-ns-steps", type=int, default=5, help="Newton-Schulz 反復回数 (既定 5)")
    p.add_argument("--ssm-mode", default=None, choices=["mamba2", "mamba3", "kda"],
                   help="SSM 比較スイッチ。mamba2=既存 (既定), mamba3=台形則 SISO, kda=チャネルゲート Delta 則再帰アテンション")
    p.add_argument("--residual-mode", default=None, choices=["std", "mhc2"],
                   help="残差方式。std=通常 (既定), mhc2=2-stream mHC (Sinkhorn 二重確率 mixing)")
    p.add_argument("--engram", action="store_true", help="Engram-Lite (N-gram ハッシュ表知識メモリ) を有効化")
    p.add_argument("--engram-buckets", type=int, default=None, help="Engram の 1 n-gram あたりバケット数 (既定 8192)")
    p.add_argument("--engram-dim", type=int, default=None, help="Engram 埋め込み次元 (既定 128)")
    p.add_argument("--titans-lite", action="store_true", help="Titans-Lite (独立した長期記憶ステート) を有効化")
    p.add_argument("--titans-dim", type=int, default=None, help="Titans-Lite メモリ次元 (既定 64)")
    p.add_argument("--compute-controller", action="store_true",
                   help="Adaptive Compute Controller: トークン難易度で MoE 予算 (Easy=Top-1/Normal=Top-k/Hard=Top-k+1) を調整")
    p.add_argument("--adaptive-mix", action="store_true",
                   help="Adaptive Dataset Mixer: ソース別 val loss の改善量と学習回数でサンプリング比率を動的調整")
    p.add_argument("--adaptive-mix-every", type=int, default=50, help="Adaptive Mixer の比率更新間隔 step (既定 50)")
    p.add_argument("--adaptive-mix-min-weight", type=float, default=0.02, help="Mixer の最小ソース比率 (既定 0.02)")
    p.add_argument("--adaptive-mix-repeat-penalty", type=float, default=0.15, help="Mixer の重複 (epoch) ペナルティ (既定 0.15)")
    p.add_argument("--compile", default="off",
                   choices=["off", "auto", "on", "default", "reduce-overhead"],
                   help="torch.compile の有効化 (既定 off)。v9: CUDA なら DDP でも有効 (graph break 解消済み)。"
                        "auto/on/default = mode\"default\", reduce-overhead = CUDAGraphs (cudagraph_mark_step_begin 呼出)")
    p.add_argument("--mix", default=None,
                   help="データ比率の上限。例: 'xuexi=0.12' でパスに xuexi を含むデータを全体の 12%% 以下に抑える "
                        "(トークン化後にブロック単位でサブサンプリング)")
    p.add_argument("--gpu-sampler", default="auto", choices=["auto", "on", "off"],
                   help="GPU 常駐トークンサンプラー。auto は VRAM に余裕があるときだけ GPU に常駐 (既定 auto)")
    p.add_argument("--ddp-find-unused", default="auto", choices=["auto", "on", "off"],
                   help="DDP の find_unused_parameters。auto は batched padded MoE (softmax router, controller off) のとき"
                        "未使用パラメータが発生しないので off (False) を選ぶ。旧挙動に戻すなら on")
    p.add_argument("--ddp-static-graph", default="auto", choices=["auto", "on", "off"],
                   help="DDP の static_graph。auto は find_unused_parameters=False かつ gradient checkpoint 無効のとき on")
    p.add_argument("--ddp-bucket-cap-mb", type=float, default=100.0,
                   help="DDP の gradient bucket サイズ (MB, 既定 v9: 100。旧既定 25)")
    p.add_argument("--no-ddp-gradient-as-bucket-view", action="store_true",
                   help="DDP の gradient_as_bucket_view を無効化 (既定 有効 = メモリコピー削減)")
    p.add_argument("--checkpoint", action="store_true", help="層ごとの gradient checkpointing (メモリ節約・遅い)")
    p.add_argument("--grad-checkpoint", action="store_true",
                   help="v8: ブロック単位 gradient checkpointing (use_reentrant=False)。--checkpoint の別名")
    p.add_argument("--no-bf16", action="store_true", help="BF16 対応 GPU でも BF16 を使わない (FP16)")
    p.add_argument("--resume", default=None, help="既存バンドルの重み (と training_state.pt があれば optimizer/EMA/LR 状態) から学習を再開")
    p.add_argument("--save-state", default="on", choices=["auto", "on", "off"],
                   help="v5 ⑨: training_state.pt (optimizer/scaler/EMA/tokens_seen/step) を保存 (既定 on)。"
                        "on でも --state-max-mb を超える大きさなら自動スキップ")
    p.add_argument("--state-max-mb", type=float, default=4096.0,
                   help="training_state.pt を保存する上限推定サイズ (MB, 既定 4096)")
    p.add_argument("--lr-schedule-unit", default="tokens", choices=["tokens", "steps"],
                   help="v5 ⑨: LR スケジュールの単位。tokens=累計トークン基準 (既定・Resume で LR が戻らない), steps=従来")
    p.add_argument("--total-tokens", type=int, default=0,
                   help="tokens 基準スケジュールの合計トークン数 (0=自動: steps × tokens_per_step)")
    p.add_argument("--boundary-mask", default="auto", choices=["auto", "on", "off"],
                   help="v5 ⑥: Sequence Packing の文書境界マスク (Attention ブロック対角 causal + sink、SSM 境界リセット)。既定 auto=on")
    p.add_argument("--sft-prompt-weight", type=float, default=0.2,
                   help="v5 ③: SFT テンプレートのプロンプト (## 回答 より前) トークンの損失重み (既定 0.2; 1.0 で無効)")
    p.add_argument("--sft-response-weight", type=float, default=1.0,
                   help="v5 ③: 回答部分の損失重み (既定 1.0)。事前学習文書は常に 1.0 のまま")
    p.add_argument("--unlikelihood-weight", type=float, default=0.05,
                   help="v5 ⑤: 直近ウィンドウ内の既出トークンを抑制する Unlikelihood 損失の係数 (既定 0.05, 0 で無効)")
    p.add_argument("--unlikelihood-start-frac", type=float, default=0.6,
                   help="Unlikelihood を追加し始める進捗割合 (既定 0.6 = 後半から)")
    p.add_argument("--unlikelihood-window", type=int, default=32,
                   help="Unlikelihood で「既出」とみなす直近トークン窓 (既定 32)")
    p.add_argument("--curriculum", default="auto", choices=["auto", "off"],
                   help="v5 ①: Adaptive Data Curriculum (初期=一般文中心 → 中盤=説明/会話混合 → 後半=SFT 80%% + val loss 適応)。既定 auto")
    p.add_argument("--repetition-aware", default="on", choices=["auto", "on", "off"],
                   help="v5 ⑧: Repetition-Aware Sampling (エポックごとにブロックをシャッフルして均等抽出)。既定 on")
    p.add_argument("--no-cache", action="store_true", help="トークン列キャッシュを使わず毎回トークン化する")
    p.add_argument("--log-every", type=int, default=10, help="ログ表示間隔 step")
    # ---------------- v6 ----------------
    p.add_argument("--warmup-frac", type=float, default=0.0,
                   help="v6: 総 progress の何割を warmup にするか (0=従来の --warmup-steps。10分プリセットでは 0.03)")
    p.add_argument("--ema-every", type=int, default=1,
                   help="v6: EMA を何 step に 1 回更新するか (既定 1。10分プリセットでは 4)")
    p.add_argument("--mtp-weight-end", type=float, default=None,
                   help="v6: MTP 損失重みの終端値 (未指定は config の mtp_loss_weight_final。10分プリセットでは 0.05)")
    p.add_argument("--progressive-seqlen", default="off",
                   help="v6: 学習進行に応じて SEQ_LEN を段階的に伸ばす。例: '64,128,256' (off で無効)")
    p.add_argument("--selective-loss-alpha", type=float, default=0.0,
                   help="v6: Selective Loss 係数 α (0..1)。簡単すぎる低損失トークンの重みを 1 - α*exp(-ce) に下げる")
    p.add_argument("--difficulty-sampling", default="off", choices=["auto", "off"],
                   help="v6: オンライン難度ベース・サンプリング (per-block loss EMA で抽出確率を傾ける)。既定 off／10分プリセットは auto")
    p.add_argument("--difficulty-gamma", type=float, default=0.5,
                   help="v6: 難度サンプリングの傾き γ (exp(γ*z)、既定 0.5)")
    p.add_argument("--difficulty-ema", type=float, default=0.9,
                   help="v6: ブロック loss EMA の減衰率 (既定 0.9)")
    p.add_argument("--data-prefetch", default="auto", choices=["auto", "on", "off"],
                   help="v6: データ読み込みの非同期先読み (pinned memory / non_blocking)。auto は CUDA かつ mixer 無しのとき on")
    p.add_argument("--moe-micro-lora", action="store_true",
                   help="v6 ①: Shared-Trunk + Micro-LoRA Experts MoE を有効化")
    p.add_argument("--moe-micro-lora-experts", type=int, default=None, help="v6 ①: Micro-LoRA Expert 数 (既定 64)")
    p.add_argument("--moe-micro-lora-rank", type=int, default=None, help="v6 ①: Micro-LoRA rank (既定 4)")
    p.add_argument("--moe-split-heads", type=int, default=None,
                   help="v6 ②: Split-Dim / Multi-Head MoE の分割数 H (2 以上で有効)")
    p.add_argument("--moe-dynamic-topk", action="store_true",
                   help="v6 ③: Token-Difficulty Dynamic Top-K (簡単=0 expert / 通常=top-1 / 難=top-2)")
    p.add_argument("--moe-dynamic-topk-easy-thr", type=float, default=None,
                   help="v6 ③: 0 expert とする top-1 重みのしきい値 (既定 0.85)")
    p.add_argument("--moe-dynamic-topk-hard-thr", type=float, default=None,
                   help="v6 ③: top-2 とする top-1 重みのしきい値 (既定 0.62)")
    p.add_argument("--moe-shared-bank-size", type=int, default=None,
                   help="v6 ④: 隣接何層で同一 Expert プールを共有するか (既定 0=off, 例 2)")
    p.add_argument("--moe-router-momentum", type=float, default=None,
                   help="v6 ⑤: 直前トークンの routing 確率を混ぜる Momentum Router の係数 (0=off, 例 0.5)")
    # ---------------- v7 ----------------
    p.add_argument("--eval-file", default=None,
                   help="v7: 固定 eval 窓 (.pt) を読み込んで 100%% 同一バッチで評価 (バージョン間比較用)")
    p.add_argument("--save-eval-windows", default=None,
                   help="v7: 評価用トークン窓を .pt に固定保存し、この実行からその窓で評価")
    p.add_argument("--dynamic-batch", action="store_true",
                   help="v7: 動的バッチスケジュール (前半は小バッチで optimizer step を稼ぎ、後半は大バッチで安定収束)")
    p.add_argument("--dynamic-batch-first", type=int, default=16,
                   help="v7: 前半の micro_batch (既定 16。--micro-batch より大きければ丸める)")
    p.add_argument("--dynamic-batch-second", type=int, default=0,
                   help="v7: 後半の micro_batch (0 なら --micro-batch を使う)")
    p.add_argument("--dynamic-batch-switch-frac", type=float, default=0.25,
                   help="v7/v8: 前半→後半の切替 progress (elapsed/time_limit。v8 既定 0.25、v7 は 0.55)")
    p.add_argument("--router-bias-schedule", default="off", choices=["off", "linear"],
                   help="v7: aux-free router bias 更新率のスケジュール (off=一定, linear=序盤強め→終盤減衰)")
    p.add_argument("--router-bias-start-mult", type=float, default=2.5,
                   help="v7: linear の序盤倍率 (既定 2.5)")
    p.add_argument("--router-bias-end-mult", type=float, default=0.35,
                   help="v7: linear の終盤倍率 (既定 0.35)")
    p.add_argument("--mtp-steps", type=int, default=None,
                   help="v7: 多段 MTP の段数 (1=従来と同一・既存チェックポイント互換, 2〜4 で多段自己投機)")
    # ---------------- v9 (極限高速化パック) ----------------
    p.add_argument("--fast-arch", default="off", choices=["off", "turbo"],
                   help="v9: 高速アーキ構成。turbo = 全層 GQA Attention + Dense SwiGLU FFN (SSD 0 層; 0.1b_turbo プリセットと同義)")
    p.add_argument("--ffn-arch", default=None, choices=["moe", "dense"],
                   help="v9: FFN 方式。moe=DeepSeekMoE (既定), dense=Dense SwiGLU FFN (MoE dispatch なし)")
    p.add_argument("--dense-ff", type=int, default=None,
                   help="v9: ffn_arch=dense の SwiGLU 次元 (未指定は expert_ff*(1+top_k); 0.1b は 576)")
    p.add_argument("--attn-window", type=int, default=None,
                   help="v9: Attention の sliding window (直近 W トークン)。0 で full causal (既定)")
    p.add_argument("--ce-fp16", action="store_true",
                   help="v9: FP16/BF16 logits を FP32 にキャストせず log_softmax + CE (chunk の FP32 logits 実体化を廃止)")
    p.add_argument("--mtp-ce-every", type=int, default=1,
                   help="v9: MTP CE を N step に 1 回だけ計算 (1=毎 step。2 で半周期化)")
    p.add_argument("--mtp-skip-weight", type=float, default=0.0,
                   help="v9: MTP 損失重みがこの値以下の step は MTP CE を省略 (0=無効; 例 0.02 で終盤 skip)")
    p.add_argument("--finite-check-every", type=int, default=1,
                   help="v9: loss/grad 有限性チェック (.item() 同期) を N step に 1 回にする (1=毎 step; "
                        "GradScaler が inf/nan 勾配の step を自動スキップし、scale 減少で検知する)")
    p.add_argument("--difficulty-update-every", type=int, default=1,
                   help="v9: DifficultyBlockSampler の更新 (.cpu().tolist 同期) を N step ごとにまとめて 1 回にする")
    return p

# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main(argv=None):
    args = build_parser().parse_args(argv)
    if int(args.steps) <= 0 and not args.time_limit:
        raise SystemExit("--steps 0 (時間主導) は --time-limit > 0 と併用してください")

    # ---------------- 分散学習の検出 (torchrun) / backend 解決 ----------------
    env_world = int(os.environ.get("WORLD_SIZE", "1"))
    env_rank = int(os.environ.get("RANK", "0"))
    env_local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    backend = (args.backend or "auto").lower()
    is_tpu = backend == "tpu"
    xm = None

    if is_tpu:
        try:
            import torch_xla.core.xla_model as xm  # type: ignore
        except Exception as e:  # noqa: BLE001
            raise SystemExit(
                "--backend tpu には torch_xla が必要です。Kaggle TPU VM 上で torch_xla を導入してください "
                f"(import エラー: {type(e).__name__}: {e})"
            ) from e
        device = xm.xla_device()
        is_dist = False
        rank = 0
        world_size = 1
        if env_world > 1:
            print("[注意] --backend tpu は現在 single-process (1 device) で実行します "
                  "(torchrun/DDP は無効化)", flush=True)
    else:
        pref = args.device if backend == "auto" else backend
        device = detect_device(pref)
        is_dist = env_world > 1
        if is_dist:
            if torch.cuda.is_available():
                device = torch.device(f"cuda:{env_local_rank}")
                torch.cuda.set_device(device)
                pg_backend = "nccl"
            else:
                pg_backend = "gloo"
            dist.init_process_group(backend=pg_backend)
            rank = dist.get_rank()
            world_size = dist.get_world_size()
        else:
            rank = env_rank if (torch.cuda.is_available() and str(pref).startswith("cuda")) else 0
            world_size = 1
    is_main = rank == 0
    moe_mode_resolved = args.moe_mode or ("capacity" if is_tpu else "sparse")
    use_grad_checkpoint = bool(args.checkpoint or args.grad_checkpoint)

    def log(*a):
        if is_main:
            print(*a, flush=True)

    # v6.1: CUDA なら TF32 / cudnn.benchmark / fp32 matmul precision を有効化
    cuda_fast = enable_cuda_fast_paths(device if device.type == "cuda" else None)
    if cuda_fast.get("enabled"):
        log(f"  cuda fastpaths   : tf32={cuda_fast.get('allow_tf32')} cudnn_benchmark={cuda_fast.get('cudnn_benchmark')} "
            f"matmul_precision={cuda_fast.get('fp32_matmul_precision')}")
    time_driven = int(args.steps) <= 0
    steps_cap = int(args.steps) if not time_driven else (1 << 60)

    prefetch = None
    try:
        # ---------------- config ----------------
        cfg = KouunConfig.from_preset(args.preset)
        overrides = {}
        if args.tiny_model:
            # tiny-model は動作確認・テスト用の極小 4 層モデル (プリセット既定が 0.1b になっても維持)
            overrides.update(dict(n_layers=4, d_model=64, n_q_heads=1, n_kv_heads=1, head_dim=64,
                                  expert_ff=16, attn_impl="sdpa", ssm_impl="torch"))
        overrides["moe_mode"] = moe_mode_resolved
        if args.moe_router is not None:
            overrides["moe_router"] = args.moe_router
        if args.n_lora_experts is not None:
            overrides["n_lora_experts"] = args.n_lora_experts
        if args.lora_rank is not None:
            overrides["lora_rank"] = args.lora_rank
        if args.head_mode is not None:
            overrides["head_mode"] = args.head_mode
        if args.adaptive_core_size is not None:
            overrides["adaptive_core_size"] = args.adaptive_core_size
        if args.adaptive_cluster_size is not None:
            overrides["adaptive_cluster_size"] = args.adaptive_cluster_size
        if args.ssm_mode is not None:
            overrides["ssm_mode"] = args.ssm_mode
        if args.residual_mode is not None:
            overrides["residual_mode"] = args.residual_mode
        if args.engram:
            overrides["use_engram"] = True
        if args.engram_buckets is not None:
            overrides["engram_buckets"] = args.engram_buckets
        if args.engram_dim is not None:
            overrides["engram_dim"] = args.engram_dim
        if args.titans_lite:
            overrides["use_titans_lite"] = True
        if args.titans_dim is not None:
            overrides["titans_dim"] = args.titans_dim
        if args.compute_controller:
            overrides["compute_controller"] = True
        # ---- v6 MoE 拡張 flags ----
        if args.moe_micro_lora:
            overrides["moe_micro_lora"] = True
        if args.moe_micro_lora_experts is not None:
            overrides["moe_micro_lora_experts"] = args.moe_micro_lora_experts
        if args.moe_micro_lora_rank is not None:
            overrides["moe_micro_lora_rank"] = args.moe_micro_lora_rank
        if args.moe_split_heads is not None:
            overrides["moe_split_heads"] = args.moe_split_heads
        if args.moe_dynamic_topk:
            overrides["moe_dynamic_topk"] = True
        if args.moe_dynamic_topk_easy_thr is not None:
            overrides["moe_dynamic_topk_easy_thr"] = args.moe_dynamic_topk_easy_thr
        if args.moe_dynamic_topk_hard_thr is not None:
            overrides["moe_dynamic_topk_hard_thr"] = args.moe_dynamic_topk_hard_thr
        if args.moe_shared_bank_size is not None:
            overrides["moe_shared_bank_size"] = args.moe_shared_bank_size
        if args.moe_router_momentum is not None:
            overrides["moe_router_momentum"] = args.moe_router_momentum
        if args.mtp_steps is not None:
            overrides["mtp_steps"] = int(args.mtp_steps)
        # ---- v9: 高速アーキ (turbo) ----
        #   tiny-model 等他の上書きを反映した後の cfg に対して適用する
        cfg = cfg.with_overrides(**overrides)
        cfg = apply_v9_arch_overrides(cfg, fast_arch=args.fast_arch, ffn_arch=args.ffn_arch,
                                      dense_ff=args.dense_ff, attn_window=args.attn_window)
        if is_tpu and moe_mode_resolved != "capacity":
            log("[注意] --backend tpu では --moe-mode capacity を推奨します (sparse は動的 shape)")

        out_dir = args.out or os.path.join("outputs", f"kouun-{cfg.name}")
        tokenizer_path = args.tokenizer or os.path.join(out_dir, "tokenizer.json")
        if not os.path.exists(tokenizer_path):
            raise FileNotFoundError(
                f"トークナイザが見つかりません: {tokenizer_path}\n"
                "先に python scripts/train_tokenizer.py --data <データ> --out <このパス> を実行してください。"
            )
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(tokenizer_path)
        tokenizer_vocab = len(tokenizer.get_vocab())

        # ---- v5 フラグ解決 ----
        boundary_mask_on = args.boundary_mask in ("auto", "on")
        rep_aware = args.repetition_aware in ("auto", "on")
        curriculum_on = args.curriculum == "auto"
        sft_weighting_on = not (float(args.sft_prompt_weight) == 1.0 and float(args.sft_response_weight) == 1.0)
        unlikelihood_on = bool(args.unlikelihood_weight and args.unlikelihood_weight > 0.0)
        # ---- v6 フラグ解決 ----
        difficulty_on = (args.difficulty_sampling != "off") and (cfg.head_mode != "adaptive")
        if args.difficulty_sampling != "off" and cfg.head_mode == "adaptive":
            log("  [difficulty] head_mode=adaptive は per-token CE 非対応のため difficulty sampling を無効化します")
        prog_stages = []
        pspec = str(args.progressive_seqlen or "off").strip().lower()
        if pspec and pspec != "off":
            try:
                prog_stages = [int(x) for x in pspec.replace(" ", "").split(",") if x]
                if any(s <= 0 for s in prog_stages) or len(prog_stages) == 0:
                    raise ValueError("must be positive ints")
                if max(prog_stages) > int(args.seq_len):
                    log(f"  [progressive-seqlen] 指定の最大 {max(prog_stages)} が --seq-len {args.seq_len} を超えるため {args.seq_len} に切り詰めます")
                    prog_stages = [min(s, int(args.seq_len)) for s in prog_stages]
            except Exception as e:  # noqa: BLE001
                log(f"  [progressive-seqlen] 無効な指定 {args.progressive_seqlen!r} ({e}) → off で続行")
                prog_stages = []

        def _enc_patterns(*texts):
            out = []
            for s in texts:
                ids_p = tokenizer.encode(s, add_special_tokens=False).ids
                if ids_p and ids_p not in out:
                    out.append(ids_p)
            return out

        answer_patterns = _enc_patterns("\n## 回答\n", "## 回答\n", "\n## Response\n", "## Response\n")
        instruction_patterns = _enc_patterns("\n## 指示\n", "## 指示\n", "\n## Instruction\n", "## Instruction\n")

        # vocab size の決定
        vs = str(args.vocab_size).strip().lower()
        if vs == "auto" or args.tiny_model:
            vocab_size = tokenizer_vocab
        else:
            vocab_size = int(vs)
        if vocab_size < tokenizer_vocab:
            raise ValueError(f"--vocab-size {vocab_size} がトークナイザ語彙数 {tokenizer_vocab} より小さいです")
        if vocab_size != cfg.vocab_size:
            cfg = cfg.with_overrides(vocab_size=vocab_size)
        # Engram の語彙版メタデータを tokenizer 実測に紐づける
        try:
            cfg = cfg.with_overrides(engram_vocab_version=f"v1-{tokenizer_vocab}")
        except Exception:  # noqa: BLE001
            pass
        if is_main:
            log(f"=== 孤雲LLM 学習 ===")
            log(f"  config        : {cfg!r}")
            log(f"  backend       : {backend}  moe_mode={cfg.moe_mode}")
            log(f"  device        : {device}  (world_size={world_size}, rank={rank}, "
                f"{'DDP' if is_dist else 'single process'})")
            if is_dist and device.type == "cuda":
                log(f"  GPU[{rank}]      : {torch.cuda.get_device_name(device)}")
            log(f"  tokenizer     : {tokenizer_path} (vocab={tokenizer_vocab:,})")
            log(f"  out           : {out_dir}")
            log(f"  v5 flags      : preset={cfg.name} boundary_mask={'on' if boundary_mask_on else 'off'} "
                f"sft_prompt_w={args.sft_prompt_weight} sft_resp_w={args.sft_response_weight} "
                f"unlikelihood_w={args.unlikelihood_weight}(start={args.unlikelihood_start_frac}) "
                f"lr_unit={args.lr_schedule_unit} curriculum={'auto' if curriculum_on else 'off'} "
                f"repetition_aware={'on' if rep_aware else 'off'} save_state={args.save_state}")

        # ---------------- model ----------------
        torch.manual_seed(args.seed)
        model = KouunLLM(cfg)
        if args.resume:
            _load_weights_into(model, args.resume)
            log(f"  resume        : {args.resume} の重みを読み込みました")
        base_model = model
        if is_main:
            summary = summarize_parameters(base_model, cfg)
            log(f"  parameters    : total {summary['total_including_buffers']:,} "
                f"/ active {summary['active_parameters']:,}  (design一致: {summary['matches_design_total']})")

        model.to(device)
        ddp = None
        ddp_find_unused = False
        ddp_static_graph = False
        ddp_grad_bucket = bool(not args.no_ddp_gradient_as_bucket_view)
        if is_dist:
            # v3: batched padded MoE (sparse/capacity/lora + softmax router + controller off) は
            # どの expert もグラフに乗る (ダミーのパッド行で勾配が 0 テンソルとして返る) ので、
            # find_unused_parameters=False で安全に DDP できる。
            will_compile = (args.compile != "off") and device.type == "cuda"
            static_eligible = (
                getattr(cfg, "moe_router", "softmax") == "softmax"
                and cfg.moe_mode in ("sparse", "capacity", "lora")
                and not getattr(cfg, "compute_controller", False)
            )
            if args.ddp_find_unused == "auto":
                ddp_find_unused = not static_eligible
            else:
                ddp_find_unused = (args.ddp_find_unused == "on")
            if args.ddp_static_graph == "auto":
                # v9: torch.compile と DDP static_graph は併用しない (DDPOptimizer が bucket を分割する)
                ddp_static_graph = bool(static_eligible and not ddp_find_unused
                                        and not use_grad_checkpoint and not will_compile)
            else:
                ddp_static_graph = (args.ddp_static_graph == "on")
            ddp_kwargs = dict(
                find_unused_parameters=ddp_find_unused,
                static_graph=ddp_static_graph,
                gradient_as_bucket_view=ddp_grad_bucket,
                bucket_cap_mb=float(args.ddp_bucket_cap_mb),
            )
            if device.type == "cuda":
                ddp = torch.nn.parallel.DistributedDataParallel(
                    model, device_ids=[device.index], output_device=device.index, **ddp_kwargs)
            else:
                ddp = torch.nn.parallel.DistributedDataParallel(model, **ddp_kwargs)
            model = ddp
            log(f"  ddp           : find_unused_parameters={ddp_find_unused} static_graph={ddp_static_graph} "
                f"gradient_as_bucket_view={ddp_grad_bucket} bucket_cap_mb={args.ddp_bucket_cap_mb}")

        compute_dtype = resolve_compute_dtype(device, prefer_bf16=not args.no_bf16)
        use_amp = compute_dtype in (torch.bfloat16, torch.float16)
        log(f"  compute dtype : {compute_dtype} "
            f"(autocast={'on' if use_amp else 'off'}, GradScaler={'on' if scaler_enabled(device, compute_dtype) else 'off'})"
            + ("  ※ MPS/CPU は FP32 で実行" if device.type in ("mps", "cpu") else ""))

        # ---------------- data (DDP: rank 0 がトークン化 → キャッシュ共有) ----------------
        os.makedirs(out_dir, exist_ok=True)
        sig_parts = {
            "data": args.data, "hf_dataset": args.hf_dataset, "hf_config": args.hf_config,
            "hf_split": args.hf_split, "hf_no_streaming": bool(args.hf_no_streaming),
            "text_field": args.text_field, "max_docs": args.max_docs, "min_chars": args.min_chars,
            "bos": cfg.bos_token_id, "eos": cfg.eos_token_id,
            "mix": args.mix,
        }
        try:
            st = os.stat(tokenizer_path)
            sig_parts["tok"] = f"{st.st_size}:{int(st.st_mtime)}"
        except OSError:
            pass
        sig = hashlib.md5(json.dumps(sig_parts, sort_keys=True).encode()).hexdigest()[:12]
        cache_path = os.path.join(out_dir, f".cache_tokens_{sig}.npy")

        mixer = None
        adaptive_or_curriculum = bool(curriculum_on or args.adaptive_mix)
        if adaptive_or_curriculum and args.data and not args.hf_dataset:
            if is_dist and not curriculum_on:
                log("  [adaptive-mix] DDP では --adaptive-mix 単独は無効です"
                    "（--curriculum auto なら全 rank 同期で動きます）")
            else:
                try:
                    from kouun.data import build_token_stream, iter_documents, subsample_tokens_by_blocks
                    from kouun.mixer import AdaptiveMixer
                    source_cache = os.path.join(out_dir, f".cache_sources_{sig}.npz")
                    source_arrays = {}
                    if is_dist and not is_main and os.path.exists(source_cache):
                        z = np.load(source_cache)
                        source_arrays = {k: np.asarray(z[k], dtype=np.int32) for k in z.files}
                    else:
                        for path in [p.strip() for p in str(args.data).split(",") if p.strip()]:
                            files = []
                            if os.path.isdir(path):
                                for fn in sorted(os.listdir(path)):
                                    full = os.path.join(path, fn)
                                    if os.path.isfile(full) and fn.lower().endswith((".txt", ".md", ".jsonl", ".json", ".csv", ".tsv", ".parquet")):
                                        files.append(full)
                            elif os.path.isfile(path):
                                files.append(path)
                            for f in files:
                                key = os.path.basename(f)
                                while key in source_arrays:
                                    key = "x_" + key
                                docs = iter_documents([f], text_field=args.text_field, min_chars=args.min_chars, verbose=False)
                                source_arrays[key] = np.asarray(
                                    build_token_stream(docs, tokenizer, bos_id=cfg.bos_token_id,
                                                       eos_id=cfg.eos_token_id, show_progress=False), dtype=np.int32)
                        if is_dist and is_main:
                            try:
                                np.savez(source_cache, **source_arrays)
                            except Exception:  # noqa: BLE001
                                pass
                    if is_dist:
                        dist.barrier()
                    # --mix 比率キャップを source 名ごとに適用
                    for pat, ratio in parse_mix_spec(args.mix):
                        matched = [k for k in source_arrays if pat in k]
                        if not matched:
                            continue
                        others = sum(int(v.size) for k, v in source_arrays.items() if k not in matched)
                        group_total = sum(int(source_arrays[k].size) for k in matched)
                        cap = 0 if ratio <= 0 else int(others * ratio / max(1e-12, 1.0 - ratio))
                        if group_total > cap > 0:
                            for k in matched:
                                sub_cap = max(1, int(cap * source_arrays[k].size / group_total))
                                source_arrays[k] = subsample_tokens_by_blocks(
                                    source_arrays[k], sub_cap, seed=args.seed, eos_id=cfg.eos_token_id)
                    if len(source_arrays) >= 2:
                        mixer = AdaptiveMixer(
                            source_arrays, args.seq_len, seed=args.seed + rank, device=device,
                            min_weight=args.adaptive_mix_min_weight,
                            repeat_penalty=args.adaptive_mix_repeat_penalty,
                            curriculum=curriculum_on, repetition_aware=rep_aware,
                            difficulty_sampling=difficulty_on,
                            difficulty_gamma=args.difficulty_gamma,
                            difficulty_ema=args.difficulty_ema,
                            difficulty_update_every=max(1, int(args.difficulty_update_every)))
                        flat = np.asarray(np.concatenate([source_arrays[n] for n in mixer.names]), dtype=np.int32)
                        if parse_mix_spec(args.mix):
                            log(f"  [mix] {args.mix} をソース別上限として適用 (adaptive-mixer)")
                        log(f"  adaptive-mix  : {len(mixer.names)} sources "
                            f"(curriculum={'on' if curriculum_on else 'off'}, "
                            f"roles={ {n: mixer.role_of(n) for n in mixer.names} }) → {mixer.describe()}")
                        if is_main and not args.no_cache:
                            np.save(cache_path, flat)
                    else:
                        log(f"  [adaptive-mix] ソースが 1 つ以下 ({len(source_arrays)}) のため無効化")
                except Exception as e:  # noqa: BLE001
                    log(f"  [adaptive-mix] 初期化に失敗したため無効化: {e}")
                    mixer = None
                    flat = None

        if mixer is not None:
            pass
        elif (not args.no_cache) and os.path.exists(cache_path):
            flat = np.load(cache_path)
            log(f"  data tokens   : {flat.size:,} (キャッシュ {cache_path})")
        else:
            if is_main:
                t_d = time.time()
                print("[data] データを読み込んでトークン化します ...", flush=True)
                mix_spec = parse_mix_spec(args.mix)
                used_mix = False
                if mix_spec:
                    paths = [p.strip() for p in str(args.data or "").split(",") if p.strip()]
                    if args.hf_dataset or args.max_docs is not None or len(paths) < 2:
                        print("[data] [注意] --mix はローカルの複数 --data パス（--max-docs なし）のときのみ適用します。"
                              "今回は無視します", flush=True)
                    else:
                        flat, mix_info = build_mixed_token_stream(
                            paths, tokenizer, mix_spec,
                            bos_id=cfg.bos_token_id, eos_id=cfg.eos_token_id,
                            text_field=args.text_field, min_chars=args.min_chars,
                            seed=args.seed, verbose=True,
                        )
                        used_mix = True
                if not used_mix:
                    # v8: stream_shards.py が書き出した .npy トークンシャードなら直接連結
                    npy_flat = token_shards_from_paths([p.strip() for p in str(args.data or "").split(",") if p.strip()])
                    if npy_flat is not None:
                        flat = npy_flat
                    else:
                        flat = token_stream_from_args(args, tokenizer, bos_id=cfg.bos_token_id, eos_id=cfg.eos_token_id)
                flat = np.asarray(flat, dtype=np.int32)
                print(f"[data] tokens={flat.size:,}  経過 {time.time() - t_d:.1f}s", flush=True)
                if not args.no_cache:
                    np.save(cache_path, flat)
            if is_dist:
                dist.barrier()
            if not is_main:
                flat = np.load(cache_path)
            if is_dist:
                dist.barrier()
        if flat.size < args.seq_len + 3:
            raise ValueError(f"トークン数 {flat.size:,} が --seq-len {args.seq_len} に対して少なすぎます")

        # ---------------- optimizer / sampler / eval ----------------
        scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled(device, compute_dtype))
        optimizer = build_optimizer(
            base_model, lr=args.lr, weight_decay=args.weight_decay,
            beta1=args.beta1, beta2=args.beta2, optimizer=args.optimizer,
            muon_lr=args.muon_lr, muon_momentum=args.muon_momentum,
            muon_nesterov=not args.no_muon_nesterov, muon_ns_steps=args.muon_ns_steps,
            optimizer_bits=int(args.optimizer_bits),
        )
        sampler = CorpusSampler(flat, args.seq_len, seed=args.seed + rank, device=device,
                                gpu_sampler=args.gpu_sampler,
                                repetition_aware=rep_aware)        # eval は VRAM を二重に使わないよう常に CPU 側サンプラー (pinned fallback)
        eval_sampler = CorpusSampler(flat, args.seq_len, seed=args.seed + 1000 + rank,
                                     device=device, gpu_sampler="off")
        # ---- v6: オンライン難度サンプリング / 非同期先読み / Progressive SeqLen ----
        diff_sampler = None
        if difficulty_on and mixer is None:
            try:
                diff_sampler = DifficultyBlockSampler(flat, args.seq_len, seed=args.seed + rank,
                                                      device=device, repetition_aware=rep_aware,
                                                      gamma=args.difficulty_gamma,
                                                      ema_decay=args.difficulty_ema,
                                                      update_every=max(1, int(args.difficulty_update_every)))
                log(f"  difficulty    : {diff_sampler.describe()}")
            except Exception as e:  # noqa: BLE001
                log(f"  [difficulty] 初期化に失敗したため無効化: {e}")
                diff_sampler = None
        difficulty_active = ((diff_sampler is not None)
                             or (mixer is not None and getattr(mixer, "difficulty_sampling", False)))
        # ---- v7 動的バッチスケジュール: 前半 (progress<switch_frac) は小バッチ → 後半は大バッチ ----
        dynamic_batch_on = bool(args.dynamic_batch)
        dyn_first = int(args.micro_batch)
        dyn_second = int(args.micro_batch)
        if dynamic_batch_on:
            dyn_second = int(args.micro_batch) if int(args.dynamic_batch_second or 0) <= 0 else int(args.dynamic_batch_second)
            dyn_first = max(1, min(int(args.dynamic_batch_first), dyn_second))
            if dyn_first >= dyn_second:
                dynamic_batch_on = False
            else:
                log(f"  dynamic-batch : on 前半 micro_batch={dyn_first} → 後半 {dyn_second} "
                    f"(switch progress={float(args.dynamic_batch_switch_frac):.2f})")
        prefetch = None
        prefetch_first = None
        prefetch_on = (args.data_prefetch == "on"
                       or (args.data_prefetch == "auto" and device.type == "cuda"))
        if prefetch_on and mixer is None and not prog_stages:
            try:
                prefetch = PrefetchSampler(diff_sampler or sampler, args.micro_batch, device, depth=2)
                log(f"  data-prefetch : on (depth=2 -> {prefetch.sampler.describe()})")
                if dynamic_batch_on and dyn_first != int(args.micro_batch):
                    prefetch_first = PrefetchSampler(diff_sampler or sampler, dyn_first, device, depth=2)
            except Exception as e:  # noqa: BLE001
                log(f"  [data-prefetch] 初期化に失敗したため無効化: {e}")
                prefetch = None
                prefetch_first = None
        prefetchers = [pf for pf in (prefetch, prefetch_first) if pf is not None]
        if prog_stages:
            log(f"  progressive   : seq_len stages = {prog_stages} (base {args.seq_len})")
        avg_seq = (sum(prog_stages) / len(prog_stages)) if prog_stages else float(args.seq_len)
        tokens_per_step = int(round(args.micro_batch * avg_seq * args.grad_accum * world_size))
        total_tokens_plan = (int(args.total_tokens) if int(args.total_tokens) > 0
                             else (int(args.steps) * tokens_per_step if not time_driven else 0))

        def _primary_sample(n, dev):
            """通常経路のサンプリング (mixer / difficulty / prefetch / 基本サンプラーの順に選択)。"""
            if mixer is not None:
                return mixer.sample(n, dev)
            for pf in prefetchers:
                if int(n) == pf.batch_size:
                    return pf.sample(int(n), dev)
            if diff_sampler is not None:
                return diff_sampler.sample(int(n), dev)
            return sampler.sample(int(n), dev)

        opt_kind = ("Muon+AdamW" if args.optimizer == "muon" else "AdamW")
        log(f"  optimizer     : {opt_kind} fused={'on' if getattr(optimizer, '_kouun_fused', False) else 'off'} "
            f"bits={int(args.optimizer_bits)} beta2={args.beta2} lr_schedule={args.lr_schedule}")
        log(f"  grad_checkpoint: {'on' if use_grad_checkpoint else 'off'} (use_reentrant=False)")
        log(f"  sampler       : {sampler.describe()}")

        # ---- 終盤ブースト (--final-mix): 対話・知識系ファイルのサンプラーを別に持つ ----
        boost_sampler = None
        boost_desc = None
        if args.final_mix:
            try:
                data_paths = [p.strip() for p in str(args.data or "").split(",") if p.strip()]
                pats = [s.strip() for s in str(args.final_mix).split(",") if s.strip()]
                boost_files = []
                for path in data_paths:
                    if os.path.isdir(path):
                        for fn in sorted(os.listdir(path)):
                            full = os.path.join(path, fn)
                            if os.path.isfile(full) and any(pat in fn or pat in path for pat in pats):
                                if full not in boost_files:
                                    boost_files.append(full)
                    elif any(pat in os.path.basename(path) or pat in path for pat in pats):
                        boost_files.append(path)
                if boost_files and is_main:
                    from kouun.data import build_token_stream, iter_documents
                    arrs = []
                    for f in boost_files:
                        docs = iter_documents([f], text_field=args.text_field, min_chars=args.min_chars, verbose=False)
                        arrs.append(np.asarray(build_token_stream(docs, tokenizer, bos_id=cfg.bos_token_id,
                                                                   eos_id=cfg.eos_token_id, show_progress=False),
                                              dtype=np.int32))
                    if arrs:
                        boost_flat = np.concatenate(arrs)
                        if boost_flat.size >= args.seq_len + 3:
                            boost_sampler = CorpusSampler(boost_flat, args.seq_len, seed=args.seed + 500 + rank,
                                                          device=device, gpu_sampler="off",
                                                          repetition_aware=rep_aware)
                            boost_desc = {"files": [os.path.basename(f) for f in boost_files],
                                          "tokens": int(boost_flat.size),
                                          "ratio": args.final_mix_ratio, "frac": args.final_mix_frac}
                            log(f"  final-mix     : {[os.path.basename(f) for f in boost_files]} "
                                f"({boost_flat.size:,} tokens) ラスト {args.final_mix_frac:.0%} で "
                                f"バッチの {args.final_mix_ratio:.0%}")
                        else:
                            log(f"  [final-mix] トークン不足 ({boost_flat.size:,}) のため無効化")
            except Exception as e:  # noqa: BLE001
                log(f"  [final-mix] 準備に失敗したため無効化: {e}")
        if is_dist:
            boost_sampler = None
            if is_main:
                log("  [final-mix] DDP では無効化します")

        # ---- v4 SFT フェーズ (--sft-data / --sft-dir): ラスト --sft-frac を高品質な指示→回答で仕上げる ----
        sft_sampler = None
        sft_desc = None
        sft_files = []
        sft_dense_sampler = None
        sft_dense_desc = None
        sft_specs = [p.strip() for p in str(args.sft_data or "").split(",") if p.strip()]
        if args.sft_dir:
            sft_specs.append(str(args.sft_dir).strip())
        if sft_specs and args.sft_frac > 0:
            try:
                from kouun.data import build_token_stream, iter_documents, resolve_sft_paths
                sft_files = resolve_sft_paths(sft_specs)
                if sft_files:
                    sft_docs = iter_documents(sft_files, text_field=args.text_field,
                                              min_chars=args.min_chars, verbose=False)
                    sft_flat = np.asarray(
                        build_token_stream(sft_docs, tokenizer, bos_id=cfg.bos_token_id,
                                           eos_id=cfg.eos_token_id, show_progress=False),
                        dtype=np.int32)
                    if sft_flat.size >= args.seq_len + 3:
                        sft_sampler = CorpusSampler(sft_flat, args.seq_len, seed=args.seed + 700 + rank,
                                                    device=device, gpu_sampler="off",
                                                    repetition_aware=rep_aware)
                        sft_desc = {"files": [os.path.basename(f) for f in sft_files],
                                    "tokens": int(sft_flat.size), "ratio": args.sft_ratio,
                                    "frac": args.sft_frac}
                        log(f"  sft-data      : {[os.path.basename(f) for f in sft_files]} "
                            f"({sft_flat.size:,} tokens) ラスト {args.sft_frac:.0%} で "
                            f"バッチの {args.sft_ratio:.0%}")
                    else:
                        log(f"  [sft-data] トークン不足 ({sft_flat.size:,}) のため無効化")
                else:
                    log("  [sft-data] SFT ファイルが見つからないため無効化")
            except Exception as e:  # noqa: BLE001
                log(f"  [sft-data] 準備に失敗したため無効化: {e}")
                sft_sampler = None

        # ---- v8: 2 段仕上げ SFT (最終 --sft-final-frac を高密度コア QA/算数/Abstention で締める) ----
        if sft_sampler is not None and args.sft_final_frac > 0:
            try:
                from kouun.data import build_token_stream, resolve_sft_paths
                dense_cap = float(args.sft_dense_abstention_cap)
                dense_cap = dense_cap if (0.0 <= dense_cap < 1.0) else None
                dense_records = collect_dense_sft_records(
                    resolve_sft_paths([p.strip() for p in str(args.sft_dense_data).split(",") if p.strip()])
                    if args.sft_dense_data else sft_files,
                    text_field=args.text_field, include_all=bool(args.sft_dense_data))
                dense_cap_stats = None
                if dense_cap is not None:
                    dense_records, dense_cap_stats = cap_abstention_ratio(
                        dense_records, max_ratio=dense_cap, seed=args.seed)
                    if dense_cap_stats["dropped_abstention"] > 0:
                        log(f"  sft-dense-abstention-cap={dense_cap:.2f}: abstention {dense_cap_stats['input_abstention']} → "
                            f"{dense_cap_stats['kept_abstention']} 件に間引き "
                            f"(比率 {dense_cap_stats['output_abstention_ratio']:.1%})")
                dense_texts = [r["text"] for r in dense_records]
                if dense_texts:
                    dense_flat = np.asarray(
                        build_token_stream(iter(dense_texts), tokenizer, bos_id=cfg.bos_token_id,
                                           eos_id=cfg.eos_token_id, show_progress=False),
                        dtype=np.int32)
                    if dense_flat.size >= args.seq_len + 3:
                        sft_dense_sampler = CorpusSampler(dense_flat, args.seq_len, seed=args.seed + 900 + rank,
                                                          device=device, gpu_sampler="off",
                                                          repetition_aware=rep_aware)
                        sft_dense_desc = {"docs": len(dense_texts), "tokens": int(dense_flat.size),
                                          "ratio": float(args.sft_dense_ratio),
                                          "final_frac": float(args.sft_final_frac),
                                          "abstention_cap": args.sft_dense_abstention_cap,
                                          "abstention_cap_stats": dense_cap_stats}
                        log(f"  sft-dense     : {len(dense_texts):,} docs ({dense_flat.size:,} tokens) "
                            f"ラスト {args.sft_final_frac:.0%} でバッチの {args.sft_dense_ratio:.0%}")
                    else:
                        log(f"  [sft-dense] トークン不足 ({dense_flat.size:,}) のため無効化")
                else:
                    log("  [sft-dense] 高密度コア SFT が見つからないため無効化")
            except Exception as e:  # noqa: BLE001
                log(f"  [sft-dense] 準備に失敗したため無効化: {e}")
                sft_dense_sampler = None

        # ---- torch.compile (v6: 失敗時は安全に eager へ自動フォールバック) ----
        # v9: mode=default / reduce-overhead を追加し、graph break 解消後の DDP でも有効化できる。
        forward_model = model
        compile_used = False
        compile_mode = str(args.compile)
        compiled_tmode = "reduce-overhead" if compile_mode == "reduce-overhead" else "default"
        if compile_mode != "off":
            if device.type != "cuda":
                log(f"  [compile] スキップ: CUDA 以外 ({device}) では無効です")
            else:
                try:
                    dyn = False if (cfg.moe_mode == "capacity" or compile_mode == "reduce-overhead") else None
                    forward_model = torch.compile(model, mode=compiled_tmode, dynamic=dyn)
                    compile_used = True
                    log(f"  [compile] torch.compile(mode={compiled_tmode}, dynamic={dyn}, ddp={is_dist}) を有効化しました "
                        f"(失敗時は eager に自動フォールバック)")
                except Exception as e:  # noqa: BLE001
                    log(f"  [compile] 初期化に失敗したため無効化: {e}")
                    forward_model = model
                    compile_used = False

        def _call_forward(ids_t, **kw):
            """compiled forward を呼ぶ。実行時に失敗したら eager にフォールバックして再実行。"""
            nonlocal forward_model, compile_used
            if compile_used:
                try:
                    return forward_model(ids_t, **kw)
                except Exception as e:  # noqa: BLE001
                    log(f"  [compile] 実行時エラー ({type(e).__name__}: {e}) → eager にフォールバックします")
                    forward_model = model
                    compile_used = False
            return forward_model(ids_t, **kw)

        w_end = (float(args.mtp_weight_end) if args.mtp_weight_end is not None
                 else float(cfg.mtp_loss_weight_final))
        # ---- v7 固定 eval 窓: --eval-file で読み込む / --save-eval-windows で保存して使う ----
        ev_ids = ev_labels = None
        fixed_eval_info = None
        if args.eval_file:
            from kouun.eval_windows import load_eval_windows, describe_eval_windows, eval_windows_sha
            ew = load_eval_windows(args.eval_file)
            ev_ids = ew["ids"].to(device)
            ev_labels = ew["labels"].to(device)
            fixed_eval_info = {"source": "file", "file": str(args.eval_file),
                               "meta": ew.get("meta", {}), "sha": eval_windows_sha(ew)}
            log(f"[eval] 固定 eval 窓を読み込み: {describe_eval_windows(ew)} file={args.eval_file}")
        elif args.save_eval_windows:
            from kouun.eval_windows import (make_eval_windows, save_eval_windows,
                                            describe_eval_windows, eval_windows_sha)
            ew = make_eval_windows(flat, args.seq_len, args.eval_batch, seed=args.seed,
                                   bos_id=cfg.bos_token_id)
            ev_ids = ew["ids"].to(device)
            ev_labels = ew["labels"].to(device)
            fixed_eval_info = {"source": "saved", "file": str(args.save_eval_windows),
                               "meta": ew.get("meta", {}), "sha": eval_windows_sha(ew)}
            if is_main:
                save_eval_windows(args.save_eval_windows, ew)
                log(f"[eval] 固定 eval 窓を保存して使用: {describe_eval_windows(ew)} → {args.save_eval_windows}")
        initial_eval = None
        if is_main:
            if ev_ids is None:
                ev_ids, ev_labels = eval_sampler.sample(args.eval_batch, device)
                fixed_eval_info = {"source": "sampled", "file": None, "meta": None, "sha": None}
            initial_eval = evaluate_loss(base_model, ev_ids, ev_labels, device, compute_dtype, w_end,
                                         z_loss=args.z_loss, chunk_size=args.ce_chunk_size,
                                         boundary_mask=boundary_mask_on)
            log(f"[eval] 学習前 (固定 eval {int(ev_ids.shape[0])}x{int(ev_ids.shape[1])}): "
                f"lm={initial_eval['lm_loss']:.4f} mtp={initial_eval['mtp_loss']:.4f} "
                f"(lm_top1={initial_eval['lm_top1_acc']:.3f}, mtp_top1={initial_eval['mtp_top1_acc']:.3f})")
        if is_dist:
            dist.barrier()

        log_path = os.path.join(out_dir, "training_log.json")
        logger_defaults = {
            "description": f"孤雲LLM {cfg.name} 学習ログ。1 row = 1 optimizer step。",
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
                "unlikelihood_loss": "float: unlikelihood penalty on repeated targets (v5)",
                "elapsed_sec": "float: wall time",
                "timestamp": "str: ISO8601 UTC",
            },
            "config_name": cfg.name,
            "hyperparameters": {
                "total_steps_planned": args.steps, "time_driven": bool(time_driven), "time_limit": args.time_limit,
                "seq_len": args.seq_len, "micro_batch": args.micro_batch,
                "grad_accum": args.grad_accum, "world_size": world_size,
                "tokens_per_step": tokens_per_step,
                "base_lr": args.lr, "warmup_steps": args.warmup_steps, "min_lr_ratio": args.min_lr_ratio,
                "weight_decay": args.weight_decay, "max_grad_norm": args.max_grad_norm,
                "time_limit_sec": args.time_limit, "seed": args.seed,
                "compute_dtype": str(compute_dtype), "device": str(device), "distributed": is_dist,
                "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                "backend": backend, "moe_mode": cfg.moe_mode, "mix": args.mix,
                "gpu_sampler": sampler.mode, "compile": bool(compile_used),
                "fused_optimizer": bool(getattr(optimizer, "_kouun_fused", False)),
                "optimizer": args.optimizer, "beta1": args.beta1, "beta2": args.beta2,
                "optimizer_bits": int(args.optimizer_bits),
                "grad_checkpoint": bool(use_grad_checkpoint),
                "muon_lr": args.muon_lr, "muon_momentum": args.muon_momentum,
                "lr_schedule": args.lr_schedule, "wsd_decay_frac": args.wsd_decay_frac,
                "min_lr": args.min_lr, "ema": bool(args.ema), "ema_decay": args.ema_decay,
                "ema_start_frac": args.ema_start_frac, "z_loss": args.z_loss,
                "ce_mode": args.ce_mode, "ce_chunk_size": args.ce_chunk_size,
                "head_mode": cfg.head_mode, "moe_router": cfg.moe_router,
                "ssm_mode": getattr(cfg, "ssm_mode", "mamba2"),
                "residual_mode": getattr(cfg, "residual_mode", "std"),
                "use_engram": bool(getattr(cfg, "use_engram", False)),
                "use_titans_lite": bool(getattr(cfg, "use_titans_lite", False)),
                "compute_controller": bool(getattr(cfg, "compute_controller", False)),
                "adaptive_mix": bool(mixer is not None),
                "ddp_find_unused_parameters": ddp_find_unused if is_dist else None,
                "ddp_static_graph": ddp_static_graph if is_dist else None,
                "ddp_gradient_as_bucket_view": ddp_grad_bucket if is_dist else None,
                "final_mix": args.final_mix, "final_mix_info": boost_desc,
                "sft_data": args.sft_data, "sft_dir": args.sft_dir,
                "sft_frac": args.sft_frac, "sft_ratio": args.sft_ratio, "sft_info": sft_desc,
                "sft_final_frac": float(args.sft_final_frac),
                "sft_dense_ratio": float(args.sft_dense_ratio),
                "sft_dense_data": args.sft_dense_data,
                "sft_dense_abstention_cap": float(args.sft_dense_abstention_cap),
                "sft_dense_info": sft_dense_desc,
                # ---- v5 ----
                "preset": cfg.name,
                "boundary_mask": bool(boundary_mask_on),
                "sft_prompt_weight": args.sft_prompt_weight,
                "sft_response_weight": args.sft_response_weight,
                "unlikelihood_weight": args.unlikelihood_weight,
                "unlikelihood_start_frac": args.unlikelihood_start_frac,
                "unlikelihood_window": args.unlikelihood_window,
                "lr_schedule_unit": args.lr_schedule_unit,
                "total_tokens_planned": total_tokens_plan,
                "save_state": args.save_state,
                "curriculum": ("auto" if curriculum_on else "off"),
                "curriculum_active": bool(mixer is not None and getattr(mixer, "curriculum", False)),
                "repetition_aware": bool(rep_aware),
                "resume": args.resume,
                # ---- v6 ----
                "warmup_frac": float(args.warmup_frac),
                "ema_every": int(args.ema_every),
                "mtp_weight_end": float(w_end),
                "progressive_seqlen": prog_stages if prog_stages else "off",
                "selective_loss_alpha": float(args.selective_loss_alpha),
                "difficulty_sampling": ("auto" if difficulty_active else "off"),
                "difficulty_gamma": float(args.difficulty_gamma),
                "difficulty_ema": float(args.difficulty_ema),
                "data_prefetch": bool(prefetch is not None),
                "moe_micro_lora": bool(getattr(cfg, "moe_micro_lora", False)),
                "moe_micro_lora_experts": int(getattr(cfg, "moe_micro_lora_experts", 0)),
                "moe_micro_lora_rank": int(getattr(cfg, "moe_micro_lora_rank", 0)),
                "moe_split_heads": int(getattr(cfg, "moe_split_heads", 0)),
                "moe_dynamic_topk": bool(getattr(cfg, "moe_dynamic_topk", False)),
                "moe_shared_bank_size": int(getattr(cfg, "moe_shared_bank_size", 0)),
                "moe_router_momentum": float(getattr(cfg, "moe_router_momentum", 0.0)),
                # ---- v7 ----
                "mtp_steps": int(getattr(cfg, "mtp_steps", 1)),
                "dynamic_batch": bool(dynamic_batch_on),
                "dynamic_batch_first": int(dyn_first), "dynamic_batch_second": int(dyn_second),
                "dynamic_batch_switch_frac": float(args.dynamic_batch_switch_frac),
                "router_bias_schedule": str(args.router_bias_schedule),
                "router_bias_start_mult": float(args.router_bias_start_mult),
                "router_bias_end_mult": float(args.router_bias_end_mult),
                "eval_windows": fixed_eval_info,
                # ---- v9 (極限高速化パック) ----
                "compile_mode": compile_mode if compile_used else "off",
                "fast_arch": str(args.fast_arch),
                "ffn_arch": getattr(cfg, "ffn_arch", "moe"),
                "dense_ff": int(getattr(cfg, "dense_ff", 0) or 0),
                "attn_window": int(getattr(cfg, "attn_window", 0) or 0),
                "ce_fp16": bool(args.ce_fp16),
                "mtp_ce_every": int(args.mtp_ce_every),
                "mtp_skip_weight": float(args.mtp_skip_weight),
                "finite_check_every": int(args.finite_check_every),
                "difficulty_update_every": int(args.difficulty_update_every),
                "ddp_bucket_cap_mb": float(args.ddp_bucket_cap_mb),
            },
            "data": {"corpus_tokens": int(flat.size), "tokenizer_vocab_size": tokenizer_vocab,
                     "vocab_size_embedding": cfg.vocab_size},
            "initial_eval": initial_eval,
            "rows": [],
        }
        logger = TrainingLogger(log_path, defaults=logger_defaults) if is_main else None

        # ---------------- 学習ループ ----------------
        model.train()
        if forward_model is not model:
            forward_model.train()
        tokens_seen = 0
        start_step = 0
        t_start = time.time()
        actual_steps = 0
        sft_steps = 0
        dense_sft_steps = 0
        stopped_early = False
        skipped_steps = 0
        nonfinite_loss_count = 0
        nonfinite_grad_count = 0
        last_eval = initial_eval
        last_lr = float(args.lr)
        ema_state = None
        ema_updates = 0
        ema_used = False
        resumed_state_loaded = False
        resumed_from_weights_only = bool(args.resume)

        def _swap_in_ema():
            if ema_state is None:
                return None
            backup = {}
            with torch.no_grad():
                for n, p in base_model.named_parameters():
                    s = ema_state.get(n)
                    if s is None:
                        continue
                    backup[n] = p.detach().clone()
                    p.data.copy_(s.to(device=p.device, dtype=p.dtype))
            return backup

        def _swap_out_ema(backup):
            if not backup:
                return
            with torch.no_grad():
                for n, p in base_model.named_parameters():
                    if n in backup:
                        p.data.copy_(backup[n])

        # ---------------- v5 ⑧ 完全 Resume (training_state.pt) ----------------
        if args.resume:
            state_path = os.path.join(args.resume, "training_state.pt")
            if os.path.exists(state_path):
                try:
                    rs = torch.load(state_path, map_location="cpu", weights_only=False)
                    if isinstance(rs, dict) and rs.get("format") == "kouun_training_state_v5":
                        optimizer.load_state_dict(rs["optimizer"])
                        if scaler.is_enabled() and rs.get("scaler"):
                            try:
                                scaler.load_state_dict(rs["scaler"])
                            except Exception:  # noqa: BLE001
                                pass
                        tokens_seen = int(rs.get("tokens_seen", 0))
                        start_step = int(rs.get("step", 0))
                        ema_state = rs.get("ema_state")
                        ema_updates = int(rs.get("ema_updates", 0))
                        if ema_state is not None:
                            ema_state = {k: v.float() for k, v in ema_state.items()}
                        gs = rs.get("sampler_gen_state")
                        if gs is not None:
                            try:
                                sampler.gen.set_state(gs.to(sampler.gen.device).to(torch.uint8))
                            except Exception:  # noqa: BLE001
                                pass
                        ds_state = rs.get("difficulty_state")
                        if ds_state is not None:
                            try:
                                if diff_sampler is not None and isinstance(ds_state, dict) and "loss_ema" in ds_state:
                                    diff_sampler.load_state_dict(ds_state)
                                elif mixer is not None and isinstance(ds_state, dict):
                                    for n_, sd_ in ds_state.items():
                                        if n_ in mixer.diff_samplers:
                                            mixer.diff_samplers[n_].load_state_dict(sd_)
                            except Exception:  # noqa: BLE001
                                pass
                        resumed_state_loaded = True
                        resumed_from_weights_only = False
                        log(f"  resume state  : training_state.pt から完全復元 "
                            f"(step={start_step}, tokens_seen={tokens_seen:,}, ema_updates={ema_updates})")
                    else:
                        log(f"  resume state  : {state_path} の形式が不明のため無視します")
                except Exception as e:  # noqa: BLE001
                    log(f"  resume state  : training_state.pt の読み込みに失敗 ({e}); 重みのみで再開します")
            else:
                log(f"  resume state  : {args.resume} に training_state.pt が無いため重みのみで再開します "
                    "(LR/optimizer は新規)")
        else:
            resumed_from_weights_only = False

        log(f"[train] 開始 " + (f"steps={args.steps}" if not time_driven
                                 else f"steps=time-driven (time_limit={args.time_limit:.0f}s)")
            + f" (start_step={start_step}) seq_len={args.seq_len} "
            f"micro_batch={args.micro_batch} grad_accum={args.grad_accum} world_size={world_size} "
            f"tokens/step={tokens_per_step:,} tokens_seen={tokens_seen:,}")

        def _save_checkpoint(current_summary: dict, stage: str, apply_ema: bool = True):
            nonlocal logger
            backup = _swap_in_ema() if (ema_state is not None and apply_ema) else None
            try:
                if is_main:
                    if logger is not None:
                        logger.data["summary"] = current_summary
                        logger.flush()
                    info = _save_trained_bundle(base_model, cfg, out_dir, args.final_save_dtype,
                                                tokenizer_path, current_summary, stage=stage,
                                                training_log_path=log_path)
                    # v5 ⑨: optimizer/scaler/EMA/tokens_seen/step を training_state.pt に保存
                    if args.save_state != "off":
                        n_params = sum(p.numel() for p in base_model.parameters())
                        est_mb = (n_params * 8 + (n_params * 4 if ema_state is not None else 0)) / (1024 ** 2)
                        if est_mb <= float(args.state_max_mb) or args.save_state == "on":
                            try:
                                st = {
                                    "format": "kouun_training_state_v5",
                                    "step": actual_steps, "tokens_seen": int(tokens_seen),
                                    "optimizer": optimizer.state_dict(),
                                    "scaler": scaler.state_dict() if scaler.is_enabled() else None,
                                    "ema_state": ({k: v.detach().cpu().clone() for k, v in ema_state.items()}
                                                  if ema_state is not None else None),
                                    "ema_updates": int(ema_updates),
                                    "lr": float(last_lr),
                                    "difficulty_state": (
                                        diff_sampler.state_dict() if diff_sampler is not None else
                                        ({n: ds.state_dict() for n, ds in mixer.diff_samplers.items()}
                                         if (mixer is not None and getattr(mixer, "difficulty_sampling", False))
                                         else None)),
                                    "sampler_gen_state": (sampler.gen.get_state().cpu()
                                                          if hasattr(sampler, "gen") else None),
                                    "saved_at": datetime.now(timezone.utc).isoformat(),
                                }
                                torch.save(st, os.path.join(out_dir, "training_state.pt"))
                            except Exception as e:  # noqa: BLE001
                                log(f"  [save-state] training_state.pt の保存に失敗: {e}")
                        else:
                            log(f"  [save-state] 推定 {est_mb:.0f}MB > {args.state_max_mb:.0f}MB のため training_state.pt はスキップ")
                    log(f"[checkpoint] 保存: {out_dir} ({info['weight_file']} {info['weight_bytes']:,} bytes, stage={stage})")
            finally:
                _swap_out_ema(backup)
            if is_dist:
                dist.barrier()

        def _summary(status: str, extra: Optional[dict] = None) -> dict:
            if logger is not None:
                logger.materialize()
            s = {
                "status": status,
                "steps_planned": args.steps, "time_driven": bool(time_driven), "steps_completed": actual_steps,
                "stopped_early_by_time_limit": stopped_early,
                "skipped_steps": skipped_steps,
                "nonfinite_loss_count": nonfinite_loss_count,
                "nonfinite_grad_count": nonfinite_grad_count,
                "tokens_seen": tokens_seen, "elapsed_sec": time.time() - t_start,
                "compute_dtype": str(compute_dtype), "device": str(device),
                "distributed": is_dist, "world_size": world_size,
                "backend": backend, "moe_mode": cfg.moe_mode,
                "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                "gpu_count": torch.cuda.device_count() if device.type == "cuda" else 0,
                "gpu_compute_capability": str(torch.cuda.get_device_capability(device)) if device.type == "cuda" else None,
                "peak_gpu_memory_allocated_gb": (torch.cuda.max_memory_allocated(device) / (1024 ** 3))
                if device.type == "cuda" else None,
                "initial_eval": initial_eval, "latest_eval": last_eval,
                "mtp_loss_weight_initial": cfg.mtp_loss_weight_initial,
                "mtp_loss_weight_final": cfg.mtp_loss_weight_final,
                "first_row": logger.data["rows"][0] if logger and logger.data["rows"] else None,
                "last_row": logger.data["rows"][-1] if logger and logger.data["rows"] else None,
                "finished_at": datetime.now(timezone.utc).isoformat(),
            }
            if extra:
                s.update(extra)
            return s

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        use_chunked = (args.ce_mode == "chunked") or (args.ce_mode == "auto" and device.type == "cuda")
        use_hidden_path = use_chunked or (cfg.head_mode == "adaptive")
        if is_main:
            log(f"  ce_mode       : {'chunked(%d)' % args.ce_chunk_size if use_chunked else 'full'} "
                f"z_loss={args.z_loss} head={cfg.head_mode} router={cfg.moe_router}")

        active_seq_len = int(args.seq_len)
        active_micro_batch = dyn_first if dynamic_batch_on else int(args.micro_batch)
        if dynamic_batch_on:
            log(f"[dynamic-batch] 開始: micro_batch={active_micro_batch} (後半 {dyn_second} へ切替 progress={args.dynamic_batch_switch_frac:.2f})")
        def _flush_difficulty(sync_if_dist: bool = False) -> int:
            """v9: update_every でためた難度更新の残りを反映する (checkpoint / 学習終了時)。"""
            if not difficulty_active:
                return 0
            n_fl = 0
            if mixer is not None and getattr(mixer, "difficulty_sampling", False):
                n_fl = mixer.flush_difficulty()
            elif diff_sampler is not None:
                n_fl = diff_sampler.flush()
            if n_fl > 0 and sync_if_dist and is_dist:
                if mixer is not None and getattr(mixer, "difficulty_sampling", False):
                    mixer.sync_difficulty_dist(device=device)
                elif diff_sampler is not None:
                    diff_sampler.sync_dist(device=device)
            return n_fl

        for step in range(start_step, steps_cap):
            optimizer.zero_grad(set_to_none=True)
            if compile_used and compile_mode == "reduce-overhead":
                # CUDAGraphs: 前 step の出力バッファ上書きエラーを防ぐ
                try:
                    torch.compiler.cudagraph_mark_step_begin()
                except Exception:  # noqa: BLE001
                    pass
            elapsed_now = time.time() - t_start
            elapsed_frac = (elapsed_now / args.time_limit) if args.time_limit else None
            # v6.1: --steps 0 は経過時間割合 (elapsed / time_limit) を唯一の進捗基準にする
            if time_driven:
                progress_now = elapsed_frac if elapsed_frac is not None else 1.0
            else:
                progress_now = max(step / max(1, args.steps - 1), elapsed_frac or 0.0)
            progress_now = min(max(progress_now, 0.0), 1.0)
            # ---- v7 動的バッチスケジュール (DDP 全 rank 一致: 小→大は全員が切替点を越えてから) ----
            mb_now = int(args.micro_batch)
            if dynamic_batch_on:
                small_local = progress_now < float(args.dynamic_batch_switch_frac)
                if is_dist:
                    fl = torch.tensor(1 if small_local else 0, device=device)
                    dist.all_reduce(fl, op=dist.ReduceOp.MAX)
                    small_local = bool(fl.item() > 0)
                mb_now = dyn_first if small_local else dyn_second
                if mb_now != active_micro_batch:
                    log(f"[dynamic-batch] step {step} (progress={progress_now:.2f}): micro_batch {active_micro_batch} -> {mb_now}")
                    active_micro_batch = mb_now
            # ---- v7 router bias 更新率 (序盤強め→終盤減衰) ----
            if args.router_bias_schedule == "linear":
                bias_rate_now = router_bias_update_rate_at(
                    progress_now, cfg.router_bias_update_rate,
                    args.router_bias_start_mult, args.router_bias_end_mult)
            else:
                bias_rate_now = float(cfg.router_bias_update_rate)
            w = mtp_loss_weight(step, args.steps, cfg.mtp_loss_weight_initial, w_end, progress=progress_now)
            # ---- v6 Progressive SeqLen: 進行度に応じて窓長を段階的に伸ばす ----
            cur_seq_len = int(args.seq_len)
            if prog_stages:
                s_idx = min(len(prog_stages) - 1, int(progress_now * len(prog_stages)))
                cur_seq_len = int(prog_stages[s_idx])
                if cur_seq_len != active_seq_len:
                    for s_obj in (sampler, sft_sampler, boost_sampler, diff_sampler):
                        if s_obj is not None:
                            s_obj.set_seq_len(cur_seq_len)
                    if mixer is not None:
                        mixer.set_seq_len(cur_seq_len)
                    active_seq_len = cur_seq_len
                    log(f"[progressive-seqlen] step {step} (progress={progress_now:.2f}): seq_len -> {cur_seq_len}")
            step_metrics = None
            step_tokens = 0
            tokens_seen_step_start = tokens_seen
            sft_phase = bool(sft_sampler is not None and progress_now >= (1.0 - args.sft_frac))
            dense_phase = bool(sft_phase and sft_dense_sampler is not None
                               and args.sft_final_frac > 0
                               and progress_now >= (1.0 - args.sft_final_frac))
            final_phase = bool(boost_sampler is not None and not sft_phase
                               and progress_now >= (1.0 - args.final_mix_frac))
            # v5 ① Adaptive Data Curriculum: 進行度に応じてロール配分をステージ進行
            if mixer is not None and getattr(mixer, "curriculum", False):
                mixer.apply_curriculum(progress_now)
            # v5 ⑤ Unlikelihood の係数 (start_frac 以降に追加; グラフ形状は毎 step 一定)
            ul_weight_now = (float(args.unlikelihood_weight)
                             if (unlikelihood_on and progress_now >= args.unlikelihood_start_frac) else 0.0)
            # この step の loss が有限だったか (デバイス上の bool テンソル。ホスト同期なしで AND 集計)
            loss_finite_t = torch.ones((), dtype=torch.bool, device=device)

            for micro in range(args.grad_accum):
                primary_n = mb_now
                if sft_phase and sft_sampler is not None and dense_phase:
                    # v8 2 段仕上げ: バッチの sft_dense_ratio を高密度コアから、残りを通常 SFT から
                    nd = max(0, min(mb_now, int(round(mb_now * float(args.sft_dense_ratio)))))
                    if nd >= mb_now:
                        ids, labels = sft_dense_sampler.sample(mb_now, device)
                        primary_n = 0
                    elif nd > 0:
                        ids_d, labels_d = sft_dense_sampler.sample(nd, device)
                        ids_s, labels_s = sft_sampler.sample(mb_now - nd, device)
                        ids = torch.cat([ids_d, ids_s], dim=0)
                        labels = torch.cat([labels_d, labels_s], dim=0)
                        primary_n = 0
                    else:
                        ids, labels = sft_sampler.sample(mb_now, device)
                        primary_n = 0
                elif sft_phase and sft_sampler is not None:
                    sft_ratio_eff = args.sft_ratio
                    if mixer is not None and getattr(mixer, "curriculum", False):
                        sft_ratio_eff = max(sft_ratio_eff, 0.8)   # 後半は SFT 80%
                    nb = max(0, min(mb_now, int(round(mb_now * sft_ratio_eff))))
                    if nb >= mb_now:
                        ids, labels = sft_sampler.sample(mb_now, device)
                        primary_n = 0
                    elif nb > 0:
                        ids_m, labels_m = _primary_sample(mb_now - nb, device)
                        ids_s, labels_s = sft_sampler.sample(nb, device)
                        ids = torch.cat([ids_m, ids_s], dim=0)
                        labels = torch.cat([labels_m, labels_s], dim=0)
                        primary_n = mb_now - nb
                    else:
                        ids, labels = _primary_sample(mb_now, device)
                        primary_n = mb_now
                elif mixer is not None:
                    ids, labels = mixer.sample(mb_now, device)
                    primary_n = mb_now
                elif final_phase:
                    nb = max(0, min(mb_now, int(round(mb_now * args.final_mix_ratio))))
                    if nb >= mb_now:
                        ids, labels = boost_sampler.sample(mb_now, device)
                        primary_n = 0
                    elif nb > 0:
                        ids_m, labels_m = _primary_sample(mb_now - nb, device)
                        ids_b, labels_b = boost_sampler.sample(nb, device)
                        ids = torch.cat([ids_m, ids_b], dim=0)
                        labels = torch.cat([labels_m, labels_b], dim=0)
                        primary_n = mb_now - nb
                    else:
                        ids, labels = _primary_sample(mb_now, device)
                        primary_n = mb_now
                else:
                    ids, labels = _primary_sample(mb_now, device)
                    primary_n = mb_now
                tokens_seen += mb_now * cur_seq_len * world_size
                step_tokens += mb_now * cur_seq_len * world_size
                # ---- v5 ⑥ 文書境界 ID / ③ 回答重み / ⑤ Unlikelihood マスク ----
                doc_ids = doc_ids_from_tokens(ids, bos_id=cfg.bos_token_id) if boundary_mask_on else None
                loss_weights = None
                if sft_weighting_on:
                    loss_weights = build_sft_token_weights(
                        ids, answer_patterns, instruction_patterns,
                        prompt_weight=args.sft_prompt_weight,
                        response_weight=args.sft_response_weight,
                        bos_id=cfg.bos_token_id)
                repeat_mask = None
                if unlikelihood_on:
                    repeat_mask = repeated_target_mask(
                        ids, window=args.unlikelihood_window, bos_id=cfg.bos_token_id,
                        ignore_ids=(cfg.bos_token_id, cfg.eos_token_id, cfg.pad_token_id))
                token_ce_buf = [] if difficulty_active else None
                # v9: MTP CE の半周期化 (--mtp-ce-every) / 終盤省略 (--mtp-skip-weight)
                mtp_skip_now = bool(use_hidden_path and (
                    (int(args.mtp_ce_every) > 1 and (step % int(args.mtp_ce_every)) != 0)
                    or (float(args.mtp_skip_weight) > 0.0 and float(w) <= float(args.mtp_skip_weight))))
                use_sync = is_dist and (micro == args.grad_accum - 1)
                ctx = model.no_sync() if (is_dist and not use_sync) else contextlib.nullcontext()
                with ctx:
                    if use_hidden_path:
                        with autocast_ctx(device, compute_dtype):
                            h, mtp_h = _call_forward(ids, grad_checkpoint=use_grad_checkpoint,
                                                     output_hidden_states=True, doc_ids=doc_ids)
                            loss, metrics = compute_kouun_loss_hidden_tensors(
                                h, mtp_h, base_model.lm_head, labels, w,
                                chunk_size=args.ce_chunk_size, z_loss=args.z_loss,
                                loss_weights=loss_weights, repeat_mask=repeat_mask,
                                unlikelihood_weight=ul_weight_now,
                                selective_loss_alpha=args.selective_loss_alpha,
                                token_ce_out=token_ce_buf,
                                ce_fp16=bool(args.ce_fp16),
                                mtp_skip=mtp_skip_now)
                        logits = mtp_logits = None
                    else:
                        with autocast_ctx(device, compute_dtype):
                            logits, mtp_logits = _call_forward(ids, grad_checkpoint=use_grad_checkpoint,
                                                               doc_ids=doc_ids)
                        loss, metrics = compute_kouun_loss_tensors(
                            logits, mtp_logits, labels, w, z_loss=args.z_loss,
                            loss_weights=loss_weights, repeat_mask=repeat_mask,
                            unlikelihood_weight=ul_weight_now,
                            selective_loss_alpha=args.selective_loss_alpha,
                            token_ce_out=token_ce_buf)
                        h = mtp_h = None
                    # v6 difficulty sampling: per-row loss (lm CE の行平均) でブロック難度 EMA を更新
                    # v9: update_every>1 のときはサンプラー内でためて N 行ごとに 1 回だけ CPU 転送 + DDP sync
                    if difficulty_active and primary_n > 0 and token_ce_buf:
                        ce_all = torch.cat(token_ce_buf, dim=0)
                        ce_mat = ce_all.reshape(ids.shape[0], ids.shape[1] - 1)
                        row_loss = ce_mat.mean(dim=1)
                        n_flushed = 0
                        if mixer is not None and getattr(mixer, "difficulty_sampling", False):
                            n_flushed = mixer.update_difficulty(row_loss[:primary_n])
                        elif diff_sampler is not None:
                            n_flushed = diff_sampler.update(row_loss[:primary_n])
                        if n_flushed > 0 and is_dist:
                            if mixer is not None and getattr(mixer, "difficulty_sampling", False):
                                mixer.sync_difficulty_dist(device=device)
                            elif diff_sampler is not None:
                                diff_sampler.sync_dist(device=device)
                    # v3: ここで .item() しない。有限性はデバイス上で集計し、backward は常に実行する
                    # (NaN が出ても DDP の allreduce は完了し、下の grad_norm チェックで step を捨てる)。
                    loss_finite_t = loss_finite_t & torch.isfinite(loss.detach())
                    scaler.scale(loss / args.grad_accum).backward()
                    step_metrics = metrics

            # --- clip + 最小限のホスト読み出し: スキップ判定は bool 1 個だけ。grad_norm の数値はログ step のみ ---
            if scaler.is_enabled():
                scaler.unscale_(optimizer)
            grad_norm_t = _clip_grad_norm(model.parameters(), args.max_grad_norm, device)
            is_log_step = (step % args.log_every == 0) or (not time_driven and step == args.steps - 1)
            # v9: --finite-check-every N で .item() 同期を N step に 1 回へ間引く
            #     (それ以外の step は GradScaler が inf/nan 勾配の optimizer.step を自動スキップし、
            #      scale の減少で検知する)。GradScaler 無効時は常にチェックする。
            finite_every = max(1, int(args.finite_check_every))
            finite_check_now = (finite_every <= 1) or (step % finite_every == 0) or is_log_step \
                or (not scaler.is_enabled())
            if finite_check_now:
                ok_t = loss_finite_t.to(torch.bool) & torch.isfinite(grad_norm_t)
                loss_ok = bool(ok_t.item())
            else:
                loss_ok = True
            grad_norm = float(grad_norm_t.item()) if is_log_step else grad_norm_t.detach().float()
            # DDP では all_reduce 済みの同一勾配から全 rank が同じ grad_norm を計算するので判断は一致する
            if not loss_ok:
                skipped_steps += 1
                if bool(loss_finite_t.item()):
                    nonfinite_grad_count += 1
                else:
                    nonfinite_loss_count += 1
                # GradScaler 有効時は unscale_() 済みなので、ここで必ず update() してから continue する
                finalize_skipped_step(scaler, optimizer)
                # スキップした step のルーティング結果を bias 更新に使わない
                for m_moe in base_model.moe_modules():
                    m_moe.last_topk_idx = None
                    m_moe.last_load_counts = None
                if is_main and logger is not None:
                    reason = "nonfinite_grad" if loss_ok else "nonfinite_loss"
                    logger.log({
                        "step": step, "tokens_seen": tokens_seen, "lr": 0.0, "loss": float("nan"),
                        "lm_loss": float("nan"), "mtp_loss": float("nan"), "mtp_weight": w,
                        "router_bias_min": 0.0, "router_bias_max": 0.0, "router_load_max_ratio": 0.0,
                        "grad_norm": 0.0, "elapsed_sec": time.time() - t_start, "skipped": True,
                        "reason": reason,
                    })
                    if step % args.log_every == 0:
                        logger.flush()
                        print(f"step {step:5d} | 非有限 loss/grad を検知したためこの step をスキップしました "
                              f"(loss_count={nonfinite_loss_count}, grad_count={nonfinite_grad_count})", flush=True)
                if is_tpu:
                    xm.mark_step()
                continue

            # --- aux-loss-free router bias 更新 (全層の負荷統計を 1 回の all_reduce にまとめる) ---
            base_model.update_router_bias(bias_rate_now, sync_dist=is_dist)
            moe_mods = base_model.moe_modules()
            if moe_mods:
                all_bias = torch.cat([m.router.e_score_correction_bias.detach() for m in moe_mods])
                bias_min_t = all_bias.min()
                bias_max_t = all_bias.max()
            else:
                bias_min_t = torch.zeros((), device=device)
                bias_max_t = torch.zeros((), device=device)
            loads = [m.last_synced_load_counts if m.last_synced_load_counts is not None else m.last_load_counts
                     for m in moe_mods]
            loads = [l for l in loads if l is not None]
            if loads:
                ld = torch.stack([l.float() for l in loads])
                # v3: 文字列変換せずデバイステンソルのまま (ログ出力 step でだけ .item())
                load_ratio_t = (ld.max(dim=-1).values / (ld.mean(dim=-1) + 1e-9)).max()
            else:
                load_ratio_t = torch.zeros((), device=device)

            # --- step ---
            elapsed_frac = ((time.time() - t_start) / args.time_limit) if args.time_limit else None
            if time_driven:
                # v6.1: 予定ステップなし → 経過時間割合のみで LR を引く (tokens 単位でも同じ)
                lr = lr_at(0, 0, args.lr, args.warmup_steps, args.min_lr_ratio,
                           schedule=args.lr_schedule, decay_frac=args.wsd_decay_frac,
                           min_lr=args.min_lr, elapsed_frac=elapsed_frac,
                           warmup_frac=args.warmup_frac)
            elif args.lr_schedule_unit == "tokens":
                # v5 ⑨ Token-Based LR: 累計トークン数から引く (Resume 後も同じ位置から続く)
                lr = lr_at_tokens(tokens_seen_step_start, total_tokens_plan, tokens_per_step,
                                  args.lr, args.warmup_steps, args.min_lr_ratio,
                                  schedule=args.lr_schedule, decay_frac=args.wsd_decay_frac,
                                  min_lr=args.min_lr, elapsed_frac=elapsed_frac,
                                  warmup_frac=args.warmup_frac)
            else:
                lr = lr_at(step, args.steps, args.lr, args.warmup_steps, args.min_lr_ratio,
                           schedule=args.lr_schedule, decay_frac=args.wsd_decay_frac,
                           min_lr=args.min_lr, elapsed_frac=elapsed_frac,
                           warmup_frac=args.warmup_frac)
            last_lr = float(lr)
            for g in optimizer.param_groups:
                g["lr"] = lr * float(g.get("lr_scale", 1.0))
            stepped = False
            scale_before = scaler.get_scale() if scaler.is_enabled() else None
            if scaler.is_enabled():
                scaler.step(optimizer)      # 勾配に inf/nan があれば GradScaler が自動でスキップ
                scaler.update()
                stepped = True
            else:
                if is_tpu:
                    try:
                        xm.optimizer_step(optimizer)
                    except Exception:  # noqa: BLE001
                        optimizer.step()
                        xm.mark_step()
                else:
                    optimizer.step()
                stepped = True
            # v9: finite check を間引いた step では .item() を見ない代わりに、GradScaler の scale 減少
            #     (= inf/nan を検知して optimizer.step をスキップした) で検知する。
            if (scaler.is_enabled() and not finite_check_now and scale_before is not None
                    and float(scaler.get_scale()) < float(scale_before)):
                stepped = False
                skipped_steps += 1
                nonfinite_grad_count += 1
                optimizer.zero_grad(set_to_none=True)
                if is_main and logger is not None:
                    logger.log({
                        "step": step, "tokens_seen": tokens_seen, "lr": 0.0, "loss": float("nan"),
                        "lm_loss": float("nan"), "mtp_loss": float("nan"), "mtp_weight": w,
                        "router_bias_min": 0.0, "router_bias_max": 0.0, "router_load_max_ratio": 0.0,
                        "grad_norm": 0.0, "elapsed_sec": time.time() - t_start, "skipped": True,
                        "reason": "gradscaler_scale_backoff",
                    })
                if is_tpu:
                    xm.mark_step()
                continue

            # --- EMA / SWA (--ema): 終盤だけ重み平均を保持 (v6: --ema-every N で更新を間引く) ---
            if args.ema and stepped:
                progress_after = (elapsed_frac or 0.0) if time_driven else max((step + 1) / max(1, args.steps), elapsed_frac or 0.0)
                if progress_after >= args.ema_start_frac:
                    if ema_state is None:
                        ema_state = {n: p.detach().clone().float() for n, p in base_model.named_parameters()}
                        ema_updates = 0
                        log(f"[ema] 終盤の重み平均を開始します (decay={args.ema_decay}, every={args.ema_every}, step={step})")
                    elif int(args.ema_every) <= 1 or ((step + 1) % int(args.ema_every) == 0):
                        d = float(args.ema_decay)
                        with torch.no_grad():
                            for n, p in base_model.named_parameters():
                                s = ema_state[n]
                                s.mul_(d).add_(p.detach().float(), alpha=1.0 - d)
                        ema_updates += 1

            actual_steps = step + 1
            if sft_phase:
                sft_steps += 1
            if dense_phase:
                dense_sft_steps += 1
            row = dict(step_metrics or {})
            row.update({
                "step": step,
                "tokens_seen": tokens_seen,
                "lr": lr,
                "router_bias_min": bias_min_t,
                "router_bias_max": bias_max_t,
                "router_load_max_ratio": load_ratio_t,
                "grad_norm": grad_norm,
                "elapsed_sec": time.time() - t_start,
                "final_boost": bool(final_phase),
                "sft_phase": bool(sft_phase),
                "dense_sft_phase": bool(dense_phase),
                "seq_len": int(cur_seq_len),
                "unlikelihood_weight_now": float(ul_weight_now),
                "curriculum_stage": (mixer.last_stage if (mixer is not None and getattr(mixer, "curriculum", False)) else None),
                "micro_batch": int(mb_now),
                "router_bias_rate": float(bias_rate_now),
            })
            if is_main and logger is not None:
                logger.log(row)
                if is_log_step:
                    logger.flush()       # ここでだけテンソルを .item() する (ログ出力 step のみ同期)
                    r = logger.data["rows"][-1]
                    if time_driven and args.time_limit:
                        el = time.time() - t_start
                        pct = min(100.0, 100.0 * el / float(args.time_limit))
                        head = f"step {step:5d} | elapsed {el:.0f}s/{args.time_limit:.0f}s ({pct:.0f}%)"
                    else:
                        head = f"step {step:5d}"
                    print(f"{head} | loss {r['loss']:.4f} (lm {r['lm_loss']:.4f}, "
                          f"mtp {r['mtp_loss']:.4f} x {r['mtp_weight']:.3f}) | lr {lr:.2e} | "
                          f"gnorm {grad_norm:.2f} | load_ratio {r['router_load_max_ratio']:.2f} | "
                          f"tokens {tokens_seen:,} | {row['elapsed_sec']:.1f}s", flush=True)

            # --- 定期 eval (rank 0 のみ) ---
            if args.eval_every > 0 and (step + 1) % args.eval_every == 0:
                if is_main:
                    last_eval = evaluate_loss(base_model, ev_ids, ev_labels, device, compute_dtype, w_end,
                                              z_loss=args.z_loss, chunk_size=args.ce_chunk_size,
                                              boundary_mask=boundary_mask_on)
                    print(f"[eval] step {step + 1}: lm={last_eval['lm_loss']:.4f} mtp={last_eval['mtp_loss']:.4f} "
                          f"(lm_top1={last_eval['lm_top1_acc']:.3f}, mtp_top1={last_eval['mtp_top1_acc']:.3f})",
                          flush=True)

            # --- Adaptive Dataset Mixer / Curriculum: ソース別 val loss で比率を更新 (rank 0 → DDP 全 rank 同期) ---
            if mixer is not None and args.adaptive_mix_every > 0 and (step + 1) % args.adaptive_mix_every == 0:
                if is_main:
                    val_losses = {}
                    was_train = base_model.training
                    base_model.eval()
                    with torch.no_grad():
                        for name in mixer.names:
                            v_ids, v_labels = mixer.val_batches[name]
                            v_ids = v_ids.to(device)
                            v_labels = v_labels.to(device)
                            with autocast_ctx(device, compute_dtype):
                                if use_hidden_path:
                                    vh, _ = base_model(v_ids, output_hidden_states=True)
                                    vloss, _ = compute_kouun_loss_hidden(
                                        vh, None, base_model.lm_head, v_labels, 0.0,
                                        chunk_size=args.ce_chunk_size, z_loss=0.0)
                                else:
                                    v_logits, _ = base_model(v_ids)
                                    vloss, _ = compute_kouun_loss(v_logits, None, v_labels, 0.0)
                            val_losses[name] = float(vloss.detach().cpu())
                    if was_train:
                        base_model.train()
                    new_w = mixer.update(val_losses, progress=progress_now)
                    log(f"[adaptive-mix] step {step + 1}" +
                        (f" stage={mixer.last_stage}" if getattr(mixer, "curriculum", False) else "") + ": "
                        + ", ".join(f"{n}={val_losses[n]:.3f}(w={new_w[n]:.3f})" for n in mixer.names))
                if is_dist:
                    # DDP 全 rank で同じ比率を使う (rank 0 の重みを broadcast)
                    w_t = mixer.weights_tensor(device=device)
                    if not is_main:
                        w_t = torch.zeros_like(w_t)
                    dist.broadcast(w_t, src=0)
                    mixer.set_weights_from_vector(w_t)

            # --- 定期チェックポイント (rank 0 のみ保存) ---
            if args.save_every > 0 and (step + 1) % args.save_every == 0 and (time_driven or (step + 1) < args.steps):
                _flush_difficulty(sync_if_dist=True)   # v9: ためた難度更新を state 保存前に反映
                _save_checkpoint(_summary("checkpoint", {"checkpoint_step": step + 1}),
                                 stage=f"checkpoint_step_{step + 1}")

            # --- 時間上限 (全 rank で同じ判断になるよう all_reduce。10 step ごとに確認) ---
            if args.time_limit and ((step % 10 == 0) or (not time_driven and step == args.steps - 1)):
                over = ((time.time() - t_start) > args.time_limit
                        and step >= (min(20, args.steps - 1) if not time_driven else 20))
                stop = torch.tensor(1 if over else 0, device=device)
                if is_dist:
                    dist.all_reduce(stop, op=dist.ReduceOp.MAX)
                if stop.item() > 0:
                    stopped_early = True
                    log(f"[時間上限] {args.time_limit:.0f}s に達したため step {step} で打ち切り "
                        f"(planned {args.steps if not time_driven else 'time-driven'}, 完了 {actual_steps} steps)")
                    break

        # ---------------- 最終 eval: raw vs EMA を同じ固定 eval で比較し良い方を採用 (v5 ⑦) ----------------
        model.eval()
        _flush_difficulty(sync_if_dist=True)   # v9: 学習終了時にためた難度更新を反映
        final_eval = None
        raw_eval = None
        ema_eval = None
        selected_weights = "raw"
        if is_main:
            raw_eval = evaluate_loss(base_model, ev_ids, ev_labels, device, compute_dtype, w_end,
                                     z_loss=args.z_loss, chunk_size=args.ce_chunk_size,
                                     boundary_mask=boundary_mask_on)
            log(f"[eval] 学習後 raw: lm={raw_eval['lm_loss']:.4f} mtp={raw_eval['mtp_loss']:.4f} "
                f"(lm_top1={raw_eval['lm_top1_acc']:.3f}, mtp_top1={raw_eval['mtp_top1_acc']:.3f})")
        if ema_state is not None:
            backup_raw = _swap_in_ema()
            if is_main:
                ema_eval = evaluate_loss(base_model, ev_ids, ev_labels, device, compute_dtype, w_end,
                                         z_loss=args.z_loss, chunk_size=args.ce_chunk_size,
                                         boundary_mask=boundary_mask_on)
                log(f"[eval] 学習後 EMA: lm={ema_eval['lm_loss']:.4f} mtp={ema_eval['mtp_loss']:.4f} "
                    f"(lm_top1={ema_eval['lm_top1_acc']:.3f}, mtp_top1={ema_eval['mtp_top1_acc']:.3f})")
            # EMA と raw の lm_loss を比較 (同値なら EMA を採用)。DDP は rank 0 の判断を共有する
            if is_main:
                ema_better = bool(ema_eval["lm_loss"] <= raw_eval["lm_loss"])
            else:
                ema_better = False
            if is_dist:
                sel = torch.tensor(1 if ema_better else 0, device=device)
                dist.broadcast(sel, src=0)
                ema_better = bool(sel.item() > 0)
            if ema_better:
                selected_weights = "ema"
                ema_used = True
                backup_raw = None   # EMA をそのままモデルに残す
                if is_main:
                    log(f"[ema] EMA 重みを最終 model.safetensors に採用 (ema_eval_lm={ema_eval['lm_loss']:.4f} <= "
                        f"raw_eval_lm={raw_eval['lm_loss']:.4f}, updates={ema_updates})")
            else:
                selected_weights = "raw"
                ema_used = False
                _swap_out_ema(backup_raw)   # raw 重みに戻す
                if is_main:
                    log(f"[ema] raw 重みを最終 model.safetensors に採用 (raw_eval_lm={raw_eval['lm_loss']:.4f} < "
                        f"ema_eval_lm={ema_eval['lm_loss']:.4f}, updates={ema_updates})")
            final_eval = ema_eval if ema_better else raw_eval
        else:
            final_eval = raw_eval
        if is_main:
            elapsed = time.time() - t_start
            print(f"[eval] 学習後: lm={final_eval['lm_loss']:.4f} mtp={final_eval['mtp_loss']:.4f} "
                  f"(lm_top1={final_eval['lm_top1_acc']:.3f}, mtp_top1={final_eval['mtp_top1_acc']:.3f}) "
                  f"selected={selected_weights}", flush=True)
            print(f"[train] 完了 step={actual_steps}" + (f"/{args.steps}" if not time_driven else " (time-driven)")
                  + f" tokens={tokens_seen:,} elapsed={elapsed:.1f}s "
                  f"dtype={compute_dtype} device={device} skipped={skipped_steps}", flush=True)
        last_eval = final_eval

        summary = _summary("completed" if not stopped_early else "stopped_by_time_limit",
                           {"final_eval": final_eval, "stopped_early_by_time_limit": stopped_early,
                            "raw_eval_lm": (raw_eval["lm_loss"] if raw_eval is not None else None),
                            "ema_eval_lm": (ema_eval["lm_loss"] if ema_eval is not None else None),
                            "selected_weights": selected_weights,
                            "ema_used": ema_used, "ema_updates": ema_updates,
                            "ce_mode": "chunked" if use_chunked else "full",
                            "adaptive_mix_weights": ({n: float(w) for n, w in zip(mixer.names, mixer.weights.tolist())}
                                                     if mixer is not None else None),
                            "curriculum": (mixer.curriculum_info() if (mixer is not None and getattr(mixer, "curriculum", False)) else None),
                            "sft_used": bool(sft_sampler is not None and sft_steps > 0),
                            "sft_steps": sft_steps,
                            "sft_dense_used": bool(sft_dense_sampler is not None and dense_sft_steps > 0),
                            "sft_dense_steps": dense_sft_steps,
                            "grad_checkpoint": bool(use_grad_checkpoint),
                            "optimizer_bits": int(args.optimizer_bits),
                            "resumed_state_loaded": resumed_state_loaded,
                            "resumed_from_weights_only": resumed_from_weights_only,
                            "lr_schedule_unit": args.lr_schedule_unit,
                            "total_tokens_planned": total_tokens_plan,
                            "time_driven": bool(time_driven),
                            "warmup_frac": float(args.warmup_frac),
                            "ema_every": int(args.ema_every),
                            "mtp_weight_end": float(w_end),
                            "progressive_seqlen": (prog_stages if prog_stages else "off"),
                            "selective_loss_alpha": float(args.selective_loss_alpha),
                            "difficulty_sampling": bool(difficulty_active),
                            "data_prefetch": bool(prefetch is not None),
                            "moe_micro_lora": bool(getattr(cfg, "moe_micro_lora", False)),
                            "moe_split_heads": int(getattr(cfg, "moe_split_heads", 0)),
                            "moe_dynamic_topk": bool(getattr(cfg, "moe_dynamic_topk", False)),
                            "moe_shared_bank_size": int(getattr(cfg, "moe_shared_bank_size", 0)),
                            "moe_router_momentum": float(getattr(cfg, "moe_router_momentum", 0.0)),
                            "mtp_steps": int(getattr(cfg, "mtp_steps", 1)),
                            "dynamic_batch": bool(dynamic_batch_on),
                            "dynamic_batch_first": int(dyn_first),
                            "dynamic_batch_second": int(dyn_second),
                            "dynamic_batch_switch_frac": float(args.dynamic_batch_switch_frac),
                            "router_bias_schedule": str(args.router_bias_schedule),
                            "eval_windows": fixed_eval_info,
                            "compile_active": bool(compile_used),
                            "compile_mode": (compile_mode if compile_used else "off"),
                            "ce_fp16": bool(args.ce_fp16),
                            "engram_stats": (base_model.engram.last_stats if getattr(base_model, "engram", None) is not None else None)})
        if is_dist:
            dist.barrier()
        _save_checkpoint(summary, stage="base_model_trained", apply_ema=False)

        if is_main:
            print("\n=== 保存ファイル ===")
            for fn in sorted(os.listdir(out_dir)):
                fp = os.path.join(out_dir, fn)
                if os.path.isfile(fp) and not fn.startswith("."):
                    print(f"  {fn:30s}: {os.path.getsize(fp):,} bytes")
            print(f"\n対話テスト: python scripts/chat.py --bundle {out_dir}")

    finally:
        for pf in (prefetchers if "prefetchers" in locals() else []):
            try:
                pf.close()
            except Exception:  # noqa: BLE001
                pass
        if is_dist and dist.is_available() and dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:  # noqa: BLE001
                pass


if __name__ == "__main__":
    main()
