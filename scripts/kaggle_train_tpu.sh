#!/usr/bin/env bash
# =============================================================================
# 孤雲LLM (Goun-AI) — Kaggle TPU (torch_xla) 学習スクリプト
#
#   scripts/train.py --backend tpu を呼び出します:
#     - torch_xla.core.xla_model.xla_device() (TPU)
#     - bf16 autocast (router / norm / SSM 統計は FP32 固定)
#     - xm.optimizer_step(optimizer)
#     - --moe-mode capacity (固定 shape padded dispatch) で XLA コンパイル向きに
#     - xuexi_clean.jsonl は --mix "xuexi=$XUEXI_MAX_RATIO" で比率上限
#     - 単一プロセス (1 TPU device) 実行。torchrun / DDP は使いません。
#
#   ⚠️ 注意:
#     - このリポジトリの開発環境には TPU がないため、この経路は実走検証していません。
#       CPU 上での capacity モード等価性テストと、このスクリプトの --dry-run のみ確認済みです。
#     - Kaggle で TPU VM を選んだ場合、torch_xla は環境に同梱されているのが通常です
#       (無い場合は `pip install torch_xla[tpu]` や Kaggle の推奨手順に従ってください)。
#     - 環境変数 PJRT_DEVICE=TPU を設定して実行します (torch_xla 2.x 系)。
#     - テンソル形状を固定するため --moe-mode capacity を既定にしています。
#
#   使い方:
#     ./scripts/kaggle_train_tpu.sh
#     ./scripts/kaggle_train_tpu.sh --profile starter --steps 3000 --time-limit 1800
#     ./scripts/kaggle_train_tpu.sh --dry-run
#     ./scripts/kaggle_train_tpu.sh --help
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

# ---------------------------------------------------------------------------
# 既定値（環境変数で上書き可。コマンドライン引数が最優先）
# ---------------------------------------------------------------------------
PROFILE="${PROFILE:-starter}"
PRESET="${PRESET:-0.1b}"
STEPS="${STEPS:-6000}"
TIME_LIMIT="${TIME_LIMIT:-2400}"
FINAL_SAVE_DTYPE="${FINAL_SAVE_DTYPE:-float16}"
VOCAB_SIZE="${VOCAB_SIZE:-16384}"
MICRO_BATCH="${MICRO_BATCH:-16}"
GRAD_ACCUM="${GRAD_ACCUM:-1}"
SEQ_LEN="${SEQ_LEN:-256}"
SAVE_EVERY="${SAVE_EVERY:-200}"
XUEXI_MAX_RATIO="${XUEXI_MAX_RATIO:-0.0}"
LR="${LR:-8e-4}"
LR_SCHEDULE="${LR_SCHEDULE:-wsd}"
Z_LOSS="${Z_LOSS:-1e-4}"
BETA2="${BETA2:-0.95}"
TOKENIZER_MAX_MB="${TOKENIZER_MAX_MB:-128}"
OPTIMIZER="${OPTIMIZER:-adamw}"
EMA="${EMA:-0}"
OUT_DIR="${OUT_DIR:-}"
DRY_RUN=0
USE_XUEXI=1

CORPUS_DIR="data/corpus"
CORPUS_MANIFEST="$CORPUS_DIR/manifest.json"
XUEXI_CLEAN="data/xuexi_clean.jsonl"

usage() {
  cat <<'EOF'
孤雲LLM (Goun-AI) — Kaggle TPU (torch_xla) 学習スクリプト

使い方:
  ./scripts/kaggle_train_tpu.sh [オプション]

既定値（環境変数でも指定可・コマンドライン引数が優先）:
  PROFILE=starter       多ソースコーパスの量 (starter ~150MB | standard ~750MB | large ~2.2GB)
  PRESET=0.1b           モデル規模プリセット (v5 既定 0.1b)
  STEPS=6000            この実行での最大 step 数（TIME_LIMIT で早く止まることもあり）
  TIME_LIMIT=2400       学習ループの壁時計上限 秒（既定 40 分）
  FINAL_SAVE_DTYPE=float16  保存時の重み dtype
  VOCAB_SIZE=16384      トークナイザ語彙サイズ上限
  MICRO_BATCH=16        1 回の forward のバッチ
  GRAD_ACCUM=1          勾配蓄積数
  SEQ_LEN=256           系列長
  SAVE_EVERY=200        N step ごとにチェックポイント保存
  XUEXI_MAX_RATIO=0.0   xuexi_clean.jsonl の比率上限（v5 既定 0.0 = 不使用）
  LR=8e-4               v5 既定 max_lr (ADAMW)
  LR_SCHEDULE=wsd       cosine | wsd
  Z_LOSS=1e-4           z-loss 係数
  OPTIMIZER=adamw       adamw | muon
  OUT_DIR=outputs/kouun-<preset>  出力先フォルダ

やること:
  0) torch_xla の有無を確認
  1) prepare_corpus.py … data/corpus/manifest.json が無いときだけ取得
  2) xuexi-data-1 自動検出 → clean_xuexi.py --drop-apology --drop-code-heavy
  3) train_tokenizer.py … tokenizer.json が無いときだけ学習
  4) python scripts/train.py --backend tpu --moe-mode capacity --mix "xuexi=<ratio>" ...
  5) 軽い推論スモークテスト（chat.py --prompt 3 問）
  6) tar.gz 作成コマンドの案内

オプション:
  --profile <p>          starter | standard | large
  --preset <p>           モデル規模 (既定 0.1b)
  --steps <N>            この実行での最大 step 数 (既定 6000)
  --time-limit <sec>     壁時計上限 秒 (既定 2400 = 40 分; 0 で無制限)
  --final-save-dtype <d> float16 (既定) | bfloat16 | float32
  --vocab-size <N>       トークナイザ語彙サイズ上限 (既定 16384)
  --micro-batch <N>      マイクロバッチ (既定 16)
  --grad-accum <N>       勾配蓄積 (既定 1)
  --seq-len <N>          系列長 (既定 256)
  --save-every <N>       チェックポイント間隔 step (既定 200)
  --xuexi-ratio <r>      xuexi データの比率上限 (既定 0.0 = 不使用)
  --lr <v>               学習率 (既定 8e-4)
  --out <dir>            出力先 (既定 outputs/kouun-<preset>)
  --dry-run              実行予定のコマンドを表示するだけ（何も変更しない）
  -h, --help             このヘルプ
EOF
}

die() {
  echo "[エラー] $*" >&2
  echo "  ./scripts/kaggle_train_tpu.sh --help で使い方を確認してください。" >&2
  exit 1
}

need_value() {
  [[ "$2" -ge 2 ]] || die "$1 には値が必要です"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --profile)          need_value "$1" "$#"; PROFILE="$2"; shift ;;
    --profile=*)        PROFILE="${1#*=}" ;;
    --preset)           need_value "$1" "$#"; PRESET="$2"; shift ;;
    --preset=*)         PRESET="${1#*=}" ;;
    --steps)            need_value "$1" "$#"; STEPS="$2"; shift ;;
    --steps=*)          STEPS="${1#*=}" ;;
    --time-limit)       need_value "$1" "$#"; TIME_LIMIT="$2"; shift ;;
    --time-limit=*)     TIME_LIMIT="${1#*=}" ;;
    --final-save-dtype) need_value "$1" "$#"; FINAL_SAVE_DTYPE="$2"; shift ;;
    --final-save-dtype=*) FINAL_SAVE_DTYPE="${1#*=}" ;;
    --vocab-size)       need_value "$1" "$#"; VOCAB_SIZE="$2"; shift ;;
    --vocab-size=*)     VOCAB_SIZE="${1#*=}" ;;
    --micro-batch)      need_value "$1" "$#"; MICRO_BATCH="$2"; shift ;;
    --micro-batch=*)    MICRO_BATCH="${1#*=}" ;;
    --grad-accum)       need_value "$1" "$#"; GRAD_ACCUM="$2"; shift ;;
    --grad-accum=*)     GRAD_ACCUM="${1#*=}" ;;
    --seq-len)          need_value "$1" "$#"; SEQ_LEN="$2"; shift ;;
    --seq-len=*)        SEQ_LEN="${1#*=}" ;;
    --save-every)       need_value "$1" "$#"; SAVE_EVERY="$2"; shift ;;
    --save-every=*)     SAVE_EVERY="${1#*=}" ;;
    --xuexi-ratio)      need_value "$1" "$#"; XUEXI_MAX_RATIO="$2"; shift ;;
    --xuexi-ratio=*)    XUEXI_MAX_RATIO="${1#*=}" ;;
    --lr)               need_value "$1" "$#"; LR="$2"; shift ;;
    --lr=*)             LR="${1#*=}" ;;
    --out)              need_value "$1" "$#"; OUT_DIR="$2"; shift ;;
    --out=*)            OUT_DIR="${1#*=}" ;;
    --dry-run)          DRY_RUN=1 ;;
    *) die "未知のオプション: $1" ;;
  esac
  shift
done

case "$PROFILE" in starter|standard|large) ;; *) die "未知の profile: $PROFILE (starter|standard|large)" ;; esac
case "$FINAL_SAVE_DTYPE" in float16|bfloat16|float32) ;; *) die "未知の --final-save-dtype: $FINAL_SAVE_DTYPE (float16|bfloat16|float32)" ;; esac
if [[ -z "$OUT_DIR" ]]; then OUT_DIR="outputs/kouun-$PRESET"; fi
case "$XUEXI_MAX_RATIO" in 0|0.0|0.00) USE_XUEXI=0 ;; esac

PY="${PYTHON:-python}"
if ! command -v "$PY" >/dev/null 2>&1; then PY=python3; fi
command -v "$PY" >/dev/null 2>&1 || die "python が見つかりません"

echo "===== 孤雲LLM Kaggle TPU (torch_xla) 学習 ====="
echo "  profile          : $PROFILE"
echo "  preset           : $PRESET"
echo "  steps (この実行) : $STEPS"
echo "  time-limit       : ${TIME_LIMIT}s ($(( TIME_LIMIT / 60 )) 分) ※ 0=無制限"
echo "  final-save-dtype : $FINAL_SAVE_DTYPE"
echo "  vocab-size       : $VOCAB_SIZE"
echo "  micro-batch      : $MICRO_BATCH   grad-accum: $GRAD_ACCUM   seq-len: $SEQ_LEN"
echo "  xuexi-max-ratio  : $XUEXI_MAX_RATIO"
echo "  lr / schedule    : $LR  $LR_SCHEDULE   optimizer: $OPTIMIZER"
echo "  save-every       : $SAVE_EVERY"
echo "  out              : $OUT_DIR"
echo "  dry-run          : $DRY_RUN"
echo ""

run() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '  [dry-run] %s\n' "$*"
  else
    echo "+ $*"
    "$@"
  fi
}

# ===========================================================================
# 0) torch_xla の確認
# ===========================================================================
echo "== 0) torch_xla の確認 =="
if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "  [dry-run] import torch_xla.core.xla_model を確認（無ければ Kaggle TPU VM の手順で導入）"
else
  if ! "$PY" - <<'PY' >/dev/null 2>&1
import torch_xla.core.xla_model  # noqa: F401
PY
  then
    echo "[エラー] torch_xla が見つかりません。" >&2
    echo "  Kaggle の Notebook 設定で Accelerator を TPU VM (例: v5e-8) にし、" >&2
    echo "  torch_xla が入っている環境で実行してください (pip install torch_xla[tpu])。" >&2
    exit 1
  fi
  echo "[OK] torch_xla が利用できます"
fi

# ===========================================================================
# 1) 多ソースコーパス（未取得時のみ）
# ===========================================================================
echo ""
echo "== 1) 多ソースコーパス (profile=$PROFILE) =="
if [[ -f "$CORPUS_MANIFEST" ]]; then
  echo "[OK] 既存のコーパスを使います: $CORPUS_DIR (manifest.json あり)"
else
  echo "[情報] $CORPUS_MANIFEST が無いので取得します (profile=$PROFILE)"
  run "$PY" scripts/prepare_corpus.py --profile "$PROFILE" --out-dir "$CORPUS_DIR"
fi

# ===========================================================================
# 2) xuexi-data-1 の自動検出 → clean_xuexi.py (XUEXI_MAX_RATIO > 0 のときだけ)
# ===========================================================================
echo ""
echo "== 2) xuexi-data-1 の自動検出と掃除 =="
XUEXI_INPUT=""
if [[ "$USE_XUEXI" == "0" ]]; then
  echo "[OK] XUEXI_MAX_RATIO=$XUEXI_MAX_RATIO のため xuexi は使いません"
elif [[ -f "$XUEXI_CLEAN" ]]; then
  echo "[OK] 既存の掃除済み xuexi データを使います: $XUEXI_CLEAN"
else
  shopt -s nullglob
  XUEXI_CANDIDATES=(
    /kaggle/input/datasets/zaicianri/xuexi-data-1
    /kaggle/input/xuexi-data-1
    /kaggle/input/xuexi-data-1/*
    ./xuexi-data-1
    ./data/xuexi-data-1
    "$HOME/Downloads/xuexi-data-1"
  )
  for cand in "${XUEXI_CANDIDATES[@]}"; do
    if [[ -e "$cand" ]]; then XUEXI_INPUT="$cand"; break; fi
  done
  shopt -u nullglob
  if [[ -n "$XUEXI_INPUT" ]]; then
    echo "[情報] $XUEXI_INPUT を見つけました → clean_xuexi.py --drop-apology --drop-code-heavy で $XUEXI_CLEAN を作ります"
    run "$PY" scripts/clean_xuexi.py --input "$XUEXI_INPUT" --output "$XUEXI_CLEAN" --drop-apology --drop-code-heavy
  else
    echo "[情報] xuexi-data-1 が見つかりません → xuexi なしで続行します"
  fi
fi

DATA_PARTS="$CORPUS_DIR"
MIX_ARGS=()
if [[ "$USE_XUEXI" == "1" && -f "$XUEXI_CLEAN" ]]; then
  DATA_PARTS="$DATA_PARTS,$XUEXI_CLEAN"
  MIX_ARGS=(--mix "xuexi=$XUEXI_MAX_RATIO")
fi
if [[ "$DRY_RUN" -eq 0 && ! -f "$CORPUS_MANIFEST" ]]; then
  die "$CORPUS_MANIFEST が作られませんでした（prepare_corpus.py の出力を確認してください）"
fi
echo "[情報] 学習データ (--data): $DATA_PARTS"

# ===========================================================================
# 3) トークナイザ学習（未作成時のみ）
# ===========================================================================
echo ""
echo "== 3) トークナイザ (Byte-level BPE, vocab 上限 $VOCAB_SIZE) =="
TOKENIZER="$OUT_DIR/tokenizer.json"
if [[ -f "$TOKENIZER" ]]; then
  echo "[OK] 既存のトークナイザを使います: $TOKENIZER"
else
  echo "[情報] トークナイザを学習します: $TOKENIZER"
  TOK_EXTRA=()
  if [[ -n "$TOKENIZER_MAX_MB" ]]; then TOK_EXTRA=(--max-mb "$TOKENIZER_MAX_MB"); fi
  run "$PY" scripts/train_tokenizer.py --data "$DATA_PARTS" --out "$TOKENIZER" --vocab-size "$VOCAB_SIZE" ${TOK_EXTRA[@]+"${TOK_EXTRA[@]}"}
fi

# ===========================================================================
# 4) TPU 学習 (--backend tpu --moe-mode capacity)
# ===========================================================================
echo ""
echo "== 4) TPU 学習 (backend=tpu, moe-mode=capacity, preset=$PRESET, steps=$STEPS, time-limit=${TIME_LIMIT}s) =="

EMA_ARGS=()
if [[ "$EMA" == "1" ]]; then EMA_ARGS=(--ema --ema-start-frac 0.85); fi
RESUME=0
if [[ -f "$OUT_DIR/model.safetensors" || -f "$OUT_DIR/pytorch_model.bin" ]]; then
  if [[ -f "$TOKENIZER" && -f "$OUT_DIR/config.json" ]]; then
    RESUME=1
  fi
fi

TRAIN_ARGS=(
  "$PY" scripts/train.py
  --backend tpu
  --moe-mode capacity
  --data "$DATA_PARTS"
  --tokenizer "$TOKENIZER"
  --out "$OUT_DIR"
  --preset "$PRESET"
  --vocab-size auto
  --steps "$STEPS"
  --seq-len "$SEQ_LEN"
  --micro-batch "$MICRO_BATCH"
  --grad-accum "$GRAD_ACCUM"
  --save-every "$SAVE_EVERY"
  --final-save-dtype "$FINAL_SAVE_DTYPE"
  --time-limit "$TIME_LIMIT"
  --lr "$LR"
  --lr-schedule "$LR_SCHEDULE"
  --z-loss "$Z_LOSS"
  --beta2 "$BETA2"
  --optimizer "$OPTIMIZER"
  --boundary-mask auto
  --curriculum auto
  --repetition-aware on
  --save-state on
  --sft-prompt-weight 0.2
  --unlikelihood-weight 0.05
  --unlikelihood-start-frac 0.6
  ${EMA_ARGS[@]+"${EMA_ARGS[@]}"}
  ${MIX_ARGS[@]+"${MIX_ARGS[@]}"}
)
if [[ "$RESUME" -eq 1 ]]; then
  echo "[情報] 既存の重みを検出 → --resume $OUT_DIR で続きから学習します"
  TRAIN_ARGS+=(--resume "$OUT_DIR")
else
  echo "[情報] 最初から学習します（既存の重みなし）"
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
  printf '  [dry-run] PJRT_DEVICE=TPU %s\n' "${TRAIN_ARGS[*]}"
else
  echo "+ PJRT_DEVICE=TPU ${TRAIN_ARGS[*]}"
  PJRT_DEVICE="${PJRT_DEVICE:-TPU}" "${TRAIN_ARGS[@]}"
fi

# ===========================================================================
# 5) 軽い推論スモークテスト
# ===========================================================================
echo ""
echo "== 5) 推論スモークテスト (chat.py --prompt, 日本語・英語・コードの 3 問) =="
SMOKE_PROMPTS=(
  "qa_ja|日本の首都はどこですか？"
  "qa_en|What is Python?"
  "qa_code|Write a Python function named add that adds two numbers."
)
for item in "${SMOKE_PROMPTS[@]}"; do
  mode="${item%%|*}"
  prompt="${item#*|}"
  echo ""
  echo "--- [$mode] $prompt ---"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '  [dry-run] %s scripts/chat.py --bundle %s --mode %s --prompt "%s" --max-new-tokens 48 --temperature 0\n' "$PY" "$OUT_DIR" "$mode" "$prompt"
  else
    if ! "$PY" scripts/chat.py --bundle "$OUT_DIR" --mode "$mode" --prompt "$prompt" \
         --max-new-tokens 48 --temperature 0 --seed 20261223; then
      echo "[注意] スモークテスト ($mode) が失敗しました（学習自体は完了しています。chat.py の出力を確認してください）"
    fi
  fi
done

# ===========================================================================
# 6) 配布用 tar.gz の案内
# ===========================================================================
echo ""
echo "== 6) 完成品のまとめ方 =="
echo "  tar -czf kouun-latest.tar.gz -C $OUT_DIR config.json tokenizer.json model.safetensors metadata.json training_log.json"
echo "  → Mac の Goun-AI 直下で: mkdir -p outputs/latest && tar -xzf kouun-latest.tar.gz -C outputs/latest && ./scripts/run_mac_demo.sh"
echo "  ※ 重みは絶対に git commit しないこと（.gitignore の outputs/ 維持・配布は Release アセットで）。"
echo ""
echo "===== 完了 ====="
