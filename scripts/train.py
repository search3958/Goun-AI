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
    add_data_args,
    build_mixed_token_stream,
    parse_mix_spec,
    token_stream_from_args,
)
from kouun.io_utils import (  # noqa: E402
    autocast_ctx,
    detect_device,
    is_fp32_kept_param,
    resolve_compute_dtype,
    save_bundle,
    scaler_enabled,
)
from kouun.model import KouunLLM, print_parameter_summary, summarize_parameters  # noqa: E402


# ---------------------------------------------------------------------------
# Loss: main next-token CE + MTP (t+2) CE × weight schedule
# ---------------------------------------------------------------------------
def mtp_loss_weight(step: int, total_steps: int, initial: float = 0.3, final: float = 0.1) -> float:
    """MTP 損失重み: 学習初期 initial (0.3) → 後期 final (0.1) へ線形スケジュール。"""
    if total_steps <= 1:
        return float(final)
    t = min(max(step / (total_steps - 1), 0.0), 1.0)
    return float(initial + (final - initial) * t)


def causal_lm_loss(logits: torch.Tensor, labels: torch.Tensor, ignore_index: int = -100) -> torch.Tensor:
    return F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), labels.reshape(-1),
                           ignore_index=ignore_index)


def compute_kouun_loss(logits: torch.Tensor, mtp_logits: Optional[torch.Tensor], labels: torch.Tensor,
                       mtp_weight: float, ignore_index: int = -100):
    """main: 位置 t が token t+1 を予測 / MTP 1 段: 位置 t が token t+2 を予測。"""
    lm_loss = causal_lm_loss(logits[:, :-1], labels[:, 1:], ignore_index=ignore_index)
    if mtp_logits is not None and labels.size(1) > 2:
        mtp_loss = causal_lm_loss(mtp_logits[:, :-2], labels[:, 2:], ignore_index=ignore_index)
    else:
        mtp_loss = logits.new_zeros(())
    loss = lm_loss + mtp_weight * mtp_loss
    metrics = {
        "loss": float(loss.detach().cpu()),
        "lm_loss": float(lm_loss.detach().cpu()),
        "mtp_loss": float(mtp_loss.detach().cpu()),
        "mtp_weight": float(mtp_weight),
    }
    return loss, metrics


# ---------------------------------------------------------------------------
# Optimizer / LR schedule / data sampler / logger
# ---------------------------------------------------------------------------
def build_optimizer(model: torch.nn.Module, lr: float = 5e-4, weight_decay: float = 0.1,
                    use_fused: Optional[bool] = None):
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_no_decay = (
            p.ndim < 2
            or name.endswith(".bias")
            or is_fp32_kept_param(name)          # router / norm / sink / SSM 統計は減衰させない
            or name.endswith(".D")
        )
        (no_decay if is_no_decay else decay).append(p)
    groups = [{"params": decay, "weight_decay": weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]
    # CUDA かつ全パラメータが CUDA 上にあるときだけ fused AdamW を試す (対応版なら自動有効)
    if use_fused is None:
        params = decay + no_decay
        use_fused = bool(params) and all(p.is_cuda for p in params)
    fused_used = False
    if use_fused:
        try:
            opt = torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8, fused=True)
            fused_used = True
        except (TypeError, RuntimeError) as e:  # noqa: PERF203
            warnings.warn(f"fused AdamW を利用できないため通常 AdamW にフォールバックします: {e}")
            opt = torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8)
    else:
        opt = torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8)
    setattr(opt, "_kouun_fused", fused_used)
    return opt


def lr_at(step: int, total_steps: int, base_lr: float, warmup_steps: int,
          min_lr_ratio: float = 0.1) -> float:
    if step < warmup_steps:
        return base_lr * (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress)))


class TrainingLogger:
    """training_log.json に 1 step 1 行ずつ追記する。"""

    def __init__(self, path: str, defaults: Optional[dict] = None):
        self.path = path
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.defaults = defaults or {}
        self.data = dict(self.defaults)
        self.data.setdefault("rows", [])

    def log(self, row: dict) -> None:
        row = dict(row)
        row.setdefault("timestamp", datetime.now(timezone.utc).isoformat())
        self.data["rows"].append(row)

    def flush(self) -> None:
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False, indent=2)
            f.write("\n")


# ---------------------------------------------------------------------------
# 評価 (固定 eval バッチでの lm / mtp loss と top-1 accuracy)
# ---------------------------------------------------------------------------
def evaluate_loss(model: KouunLLM, eval_ids: torch.Tensor, eval_labels: torch.Tensor,
                  device: torch.device, compute_dtype: torch.dtype, mtp_weight: float) -> dict:
    was_training = model.training
    model.eval()
    with torch.no_grad(), autocast_ctx(device, compute_dtype):
        logits, mtp_logits = model(eval_ids)
    _, met = compute_kouun_loss(logits, mtp_logits, eval_labels, mtp_weight)
    with torch.no_grad():
        lm_pred = logits[:, :-1].argmax(-1)
        met["lm_top1_acc"] = float((lm_pred == eval_labels[:, 1:]).float().mean().cpu())
        if mtp_logits is not None and eval_labels.size(1) > 2:
            mtp_pred = mtp_logits[:, :-2].argmax(-1)
            met["mtp_top1_acc"] = float((mtp_pred == eval_labels[:, 2:]).float().mean().cpu())
        else:
            met["mtp_top1_acc"] = 0.0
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
    p.add_argument("--preset", default="0.05b", choices=list(PRESETS), help="モデル規模プリセット (既定 0.05b)")
    p.add_argument("--tiny-model", action="store_true",
                   help="動作確認用の極小モデル (d_model=64, n_q=1, expert_ff=16)。demo / テスト用")
    p.add_argument("--vocab-size", default="65536",
                   help="埋め込み語彙サイズ。数値 / auto (トークナイザ実測に合わせる) / 既定 65536")
    p.add_argument("--tokenizer", default=None, help="tokenizer.json のパス (既定: <out>/tokenizer.json)")
    p.add_argument("--out", default=None, help="保存先フォルダ (既定: outputs/kouun-<preset>)")
    p.add_argument("--steps", type=int, default=600, help="学習 step 数 (既定 600)")
    p.add_argument("--seq-len", type=int, default=256, help="系列長 (既定 256)")
    p.add_argument("--micro-batch", type=int, default=8, help="1 回の forward のバッチ (既定 8)")
    p.add_argument("--grad-accum", type=int, default=1, help="勾配蓄積数 (既定 1)")
    p.add_argument("--lr", type=float, default=5e-4)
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
    p.add_argument("--moe-mode", default=None, choices=["sparse", "capacity"],
                   help="MoE dispatch 方式。sparse=可変長 (通常の既定), capacity=固定 shape padded "
                        "(TPU / torch.compile 向け; --backend tpu で未指定なら capacity)")
    p.add_argument("--compile", default="off", choices=["off", "auto", "on"],
                   help="torch.compile の有効化 (既定 off)。auto/on は CUDA + capacity モード + "
                        "単一 GPU のときだけ有効化される")
    p.add_argument("--mix", default=None,
                   help="データ比率の上限。例: 'xuexi=0.12' でパスに xuexi を含むデータを全体の 12%% 以下に抑える "
                        "(トークン化後にブロック単位でサブサンプリング)")
    p.add_argument("--gpu-sampler", default="auto", choices=["auto", "on", "off"],
                   help="GPU 常駐トークンサンプラー。auto は VRAM に余裕があるときだけ GPU に常駐 (既定 auto)")
    p.add_argument("--checkpoint", action="store_true", help="層ごとの gradient checkpointing (メモリ節約・遅い)")
    p.add_argument("--no-bf16", action="store_true", help="BF16 対応 GPU でも BF16 を使わない (FP16)")
    p.add_argument("--resume", default=None, help="既存バンドルの重みから学習を再開")
    p.add_argument("--no-cache", action="store_true", help="トークン列キャッシュを使わず毎回トークン化する")
    p.add_argument("--log-every", type=int, default=10, help="ログ表示間隔 step")
    return p


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main(argv=None):
    args = build_parser().parse_args(argv)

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

    def log(*a):
        if is_main:
            print(*a, flush=True)

    try:
        # ---------------- config ----------------
        cfg = KouunConfig.from_preset(args.preset)
        overrides = {}
        if args.tiny_model:
            overrides.update(dict(d_model=64, n_q_heads=1, n_kv_heads=1, head_dim=64,
                                  expert_ff=16, attn_impl="sdpa", ssm_impl="torch"))
        overrides["moe_mode"] = moe_mode_resolved
        cfg = cfg.with_overrides(**overrides)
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
        if is_dist:
            if device.type == "cuda":
                ddp = torch.nn.parallel.DistributedDataParallel(
                    model, device_ids=[device.index], output_device=device.index,
                    find_unused_parameters=True,   # MoE は expert によってはトークン 0 件 → 未使用パラメータを許容
                )
            else:
                ddp = torch.nn.parallel.DistributedDataParallel(
                    model, find_unused_parameters=True,
                )
            model = ddp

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

        if (not args.no_cache) and os.path.exists(cache_path):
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
        optimizer = build_optimizer(base_model, lr=args.lr, weight_decay=args.weight_decay)
        sampler = CorpusSampler(flat, args.seq_len, seed=args.seed + rank, device=device,
                                gpu_sampler=args.gpu_sampler)
        # eval は VRAM を二重に使わないよう常に CPU 側サンプラー (pinned fallback)
        eval_sampler = CorpusSampler(flat, args.seq_len, seed=args.seed + 1000 + rank,
                                     device=device, gpu_sampler="off")
        log(f"  optimizer     : AdamW fused={'on' if getattr(optimizer, '_kouun_fused', False) else 'off'}")
        log(f"  sampler       : {sampler.describe()}")

        # ---- torch.compile (安全に使える条件のときだけ) ----
        forward_model = model
        compile_used = False
        if args.compile != "off":
            if device.type != "cuda":
                log(f"  [compile] スキップ: CUDA 以外 ({device}) では無効です")
            elif is_dist:
                log("  [compile] スキップ: DDP 実行時は無効です（単一 GPU で使用してください）")
            elif cfg.moe_mode != "capacity":
                log("  [compile] スキップ: --moe-mode capacity と併用したときだけ有効です (sparse は動的 shape)")
            else:
                try:
                    forward_model = torch.compile(model, dynamic=False)
                    compile_used = True
                    log("  [compile] torch.compile(dynamic=False) を有効化しました (moe_mode=capacity)")
                except Exception as e:  # noqa: BLE001
                    log(f"  [compile] 初期化に失敗したため無効化: {e}")
                    forward_model = model

        w_end = float(cfg.mtp_loss_weight_final)
        initial_eval = None
        if is_main:
            ev_ids, ev_labels = eval_sampler.sample(args.eval_batch, device)
            initial_eval = evaluate_loss(base_model, ev_ids, ev_labels, device, compute_dtype, w_end)
            log(f"[eval] 学習前 (固定 eval {args.eval_batch}x{args.seq_len}): "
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
                "elapsed_sec": "float: wall time",
                "timestamp": "str: ISO8601 UTC",
            },
            "config_name": cfg.name,
            "hyperparameters": {
                "total_steps_planned": args.steps, "seq_len": args.seq_len, "micro_batch": args.micro_batch,
                "grad_accum": args.grad_accum, "world_size": world_size,
                "tokens_per_step": args.micro_batch * args.seq_len * args.grad_accum * world_size,
                "base_lr": args.lr, "warmup_steps": args.warmup_steps, "min_lr_ratio": args.min_lr_ratio,
                "weight_decay": args.weight_decay, "max_grad_norm": args.max_grad_norm,
                "time_limit_sec": args.time_limit, "seed": args.seed,
                "compute_dtype": str(compute_dtype), "device": str(device), "distributed": is_dist,
                "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                "backend": backend, "moe_mode": cfg.moe_mode, "mix": args.mix,
                "gpu_sampler": sampler.mode, "compile": bool(compile_used),
                "fused_optimizer": bool(getattr(optimizer, "_kouun_fused", False)),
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
        t_start = time.time()
        actual_steps = 0
        stopped_early = False
        skipped_steps = 0
        nonfinite_loss_count = 0
        nonfinite_grad_count = 0
        last_eval = initial_eval

        log(f"[train] 開始 steps={args.steps} seq_len={args.seq_len} micro_batch={args.micro_batch} "
            f"grad_accum={args.grad_accum} world_size={world_size} "
            f"tokens/step={args.micro_batch * args.seq_len * args.grad_accum * world_size:,}")

        def _save_checkpoint(current_summary: dict, stage: str):
            nonlocal logger
            if is_main:
                if logger is not None:
                    logger.data["summary"] = current_summary
                    logger.flush()
                info = _save_trained_bundle(base_model, cfg, out_dir, args.final_save_dtype,
                                            tokenizer_path, current_summary, stage=stage,
                                            training_log_path=log_path)
                log(f"[checkpoint] 保存: {out_dir} ({info['weight_file']} {info['weight_bytes']:,} bytes, stage={stage})")
            if is_dist:
                dist.barrier()

        def _summary(status: str, extra: Optional[dict] = None) -> dict:
            s = {
                "status": status,
                "steps_planned": args.steps, "steps_completed": actual_steps,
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

        for step in range(args.steps):
            optimizer.zero_grad(set_to_none=True)
            w = mtp_loss_weight(step, args.steps, cfg.mtp_loss_weight_initial, cfg.mtp_loss_weight_final)
            step_metrics = None
            aborted = False
            step_tokens = 0

            for micro in range(args.grad_accum):
                ids, labels = sampler.sample(args.micro_batch, device)
                tokens_seen += args.micro_batch * args.seq_len * world_size
                step_tokens += args.micro_batch * args.seq_len * world_size
                use_sync = is_dist and (micro == args.grad_accum - 1)
                ctx = model.no_sync() if (is_dist and not use_sync) else contextlib.nullcontext()
                with ctx:
                    with autocast_ctx(device, compute_dtype):
                        logits, mtp_logits = forward_model(ids, grad_checkpoint=bool(args.checkpoint))
                    loss, metrics = compute_kouun_loss(logits, mtp_logits, labels, w)
                    nonfinite = not bool(torch.isfinite(loss).all().item())
                    if is_dist:
                        flag = torch.tensor(1 if nonfinite else 0, device=device)
                        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
                        nonfinite = bool(flag.item())
                    if nonfinite:
                        nonfinite_loss_count += 1
                        if use_sync:
                            # DDP はこの backward で全 rank の同期を期待するため、ゼロ勾配のダミー backward で完了させる
                            dummy = logits.float().sum() * 0.0
                            if mtp_logits is not None:
                                dummy = dummy + mtp_logits.float().sum() * 0.0
                            scaler.scale(dummy).backward()
                        aborted = True
                        break
                    scaler.scale(loss / args.grad_accum).backward()
                    step_metrics = metrics

            if aborted:
                optimizer.zero_grad(set_to_none=True)
                skipped_steps += 1
                if is_main and logger is not None:
                    logger.log({
                        "step": step, "tokens_seen": tokens_seen, "lr": 0.0, "loss": float("nan"),
                        "lm_loss": float("nan"), "mtp_loss": float("nan"), "mtp_weight": w,
                        "router_bias_min": 0.0, "router_bias_max": 0.0, "router_load_max_ratio": 0.0,
                        "grad_norm": 0.0, "elapsed_sec": time.time() - t_start, "skipped": True,
                        "reason": "nonfinite_loss",
                    })
                    if step % args.log_every == 0:
                        print(f"step {step:5d} | 非有限 loss を検知したためこの step をスキップしました "
                              f"(count={nonfinite_loss_count})", flush=True)
                if is_tpu:
                    xm.mark_step()
                continue

            # --- aux-loss-free router bias 更新 (全 rank の負荷統計を all_reduce で合算して同じ更新) ---
            bias_stats = []
            for moe in base_model.moe_modules():
                b = moe.update_router_bias(cfg.router_bias_update_rate, sync_dist=is_dist)
                if b is not None:
                    bias_stats.append(b)
            if bias_stats:
                all_bias = torch.cat(bias_stats)
                bias_min, bias_max = float(all_bias.min()), float(all_bias.max())
            else:
                bias_min = bias_max = 0.0
            load_ratio = 0.0
            loads = [m.last_synced_load_counts if m.last_synced_load_counts is not None else m.last_load_counts
                     for m in base_model.moe_modules()]
            loads = [l for l in loads if l is not None]
            if loads:
                ld = torch.stack([l.float() for l in loads])
                load_ratio = float((ld.max(dim=-1).values / (ld.mean(dim=-1) + 1e-9)).max())

            # --- clip + step ---
            if scaler.is_enabled():
                scaler.unscale_(optimizer)
            grad_norm_t = torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            grad_norm = float(grad_norm_t)
            lr = lr_at(step, args.steps, args.lr, args.warmup_steps, args.min_lr_ratio)
            for g in optimizer.param_groups:
                g["lr"] = lr

            if scaler.is_enabled():
                scaler.step(optimizer)      # 勾配に inf/nan があれば GradScaler が自動でスキップ
                scaler.update()
                if not math.isfinite(grad_norm):
                    nonfinite_grad_count += 1
            else:
                if math.isfinite(grad_norm):
                    if is_tpu:
                        try:
                            xm.optimizer_step(optimizer)
                        except Exception:  # noqa: BLE001
                            optimizer.step()
                            xm.mark_step()
                    else:
                        optimizer.step()
                else:
                    nonfinite_grad_count += 1
                    skipped_steps += 1
                    optimizer.zero_grad(set_to_none=True)

            actual_steps = step + 1
            row = dict(step_metrics or {})
            row.update({
                "step": step,
                "tokens_seen": tokens_seen,
                "lr": lr,
                "router_bias_min": bias_min,
                "router_bias_max": bias_max,
                "router_load_max_ratio": load_ratio,
                "grad_norm": grad_norm,
                "elapsed_sec": time.time() - t_start,
            })
            if is_main and logger is not None:
                logger.log(row)
                if step % args.log_every == 0 or step == args.steps - 1:
                    logger.flush()
                    print(f"step {step:5d} | loss {row['loss']:.4f} (lm {row['lm_loss']:.4f}, "
                          f"mtp {row['mtp_loss']:.4f} x {row['mtp_weight']:.3f}) | lr {lr:.2e} | "
                          f"gnorm {grad_norm:.2f} | load_ratio {load_ratio:.2f} | "
                          f"tokens {tokens_seen:,} | {row['elapsed_sec']:.1f}s", flush=True)

            # --- 定期 eval (rank 0 のみ) ---
            if args.eval_every > 0 and (step + 1) % args.eval_every == 0:
                if is_main:
                    last_eval = evaluate_loss(base_model, ev_ids, ev_labels, device, compute_dtype, w_end)
                    print(f"[eval] step {step + 1}: lm={last_eval['lm_loss']:.4f} mtp={last_eval['mtp_loss']:.4f} "
                          f"(lm_top1={last_eval['lm_top1_acc']:.3f}, mtp_top1={last_eval['mtp_top1_acc']:.3f})",
                          flush=True)

            # --- 定期チェックポイント (rank 0 のみ保存) ---
            if args.save_every > 0 and (step + 1) % args.save_every == 0 and (step + 1) < args.steps:
                _save_checkpoint(_summary("checkpoint", {"checkpoint_step": step + 1}),
                                 stage=f"checkpoint_step_{step + 1}")

            # --- 時間上限 (全 rank で同じ判断になるよう all_reduce) ---
            if args.time_limit and (time.time() - t_start) > args.time_limit and step >= min(20, args.steps - 1):
                stop = torch.tensor(1, device=device)
            else:
                stop = torch.tensor(0, device=device)
            if is_dist:
                dist.all_reduce(stop, op=dist.ReduceOp.MAX)
            if stop.item() > 0:
                stopped_early = True
                log(f"[時間上限] {args.time_limit:.0f}s に達したため step {step} で打ち切り "
                    f"(planned {args.steps}, 完了 {actual_steps} steps)")
                break

        # ---------------- 最終 eval + 保存 ----------------
        model.eval()
        final_eval = None
        if is_main:
            last_eval = evaluate_loss(base_model, ev_ids, ev_labels, device, compute_dtype, w_end)
            final_eval = last_eval
            elapsed = time.time() - t_start
            print(f"[eval] 学習後: lm={final_eval['lm_loss']:.4f} mtp={final_eval['mtp_loss']:.4f} "
                  f"(lm_top1={final_eval['lm_top1_acc']:.3f}, mtp_top1={final_eval['mtp_top1_acc']:.3f})", flush=True)
            print(f"[train] 完了 step={actual_steps}/{args.steps} tokens={tokens_seen:,} elapsed={elapsed:.1f}s "
                  f"dtype={compute_dtype} device={device} skipped={skipped_steps}", flush=True)

        summary = _summary("completed" if not stopped_early else "stopped_by_time_limit",
                           {"final_eval": final_eval, "stopped_early_by_time_limit": stopped_early})
        if is_dist:
            dist.barrier()
        _save_checkpoint(summary, stage="base_model_trained")

        if is_main:
            print("\n=== 保存ファイル ===")
            for fn in sorted(os.listdir(out_dir)):
                fp = os.path.join(out_dir, fn)
                if os.path.isfile(fp) and not fn.startswith("."):
                    print(f"  {fn:30s}: {os.path.getsize(fp):,} bytes")
            print(f"\n対話テスト: python scripts/chat.py --bundle {out_dir}")

    finally:
        if is_dist and dist.is_available() and dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:  # noqa: BLE001
                pass


if __name__ == "__main__":
    main()
