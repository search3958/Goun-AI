#!/usr/bin/env bash
# =============================================================================
# 孤雲LLM (Goun-AI) — Kaggle T4×2 節約 DDP 学習スクリプト
#
#   Kaggle の無料枠を使いすぎないよう、既定で安全・短時間に区切ります:
#     PROFILE=starter / STEPS=6000 / TIME_LIMIT=1200 (20 分で安全停止＆保存)
#     FINAL_SAVE_DTYPE=float16 (0.05B で約 48MB・超軽量)
#     VOCAB_SIZE=16384 (v2: 語彙縮小で lm_head/embedding を軽く・学習を速く)
#     MICRO_BATCH=24 / GRAD_ACCUM=1 (VRAM 15GB の余裕を活かして 1 step あたりのトークン数を増やし CPU/Python オーバーヘッドを削減)
#     XUEXI_MAX_RATIO=0.05 (xuexi-data-1 はコーパス全体の 5% 程度に上限)
#     LR_SCHEDULE=wsd (warmup-stable-decay。time-limit 残り 20% で lr を min_lr まで cos decay)
#     OPTIMIZER=adamw (adamw | muon: Muon は 2D 隠れ層重みに Newton-Schulz 直交化 + 他は AdamW)
#     BETA2=0.95 / Z_LOSS=1e-4 / EMA=1 (ema-decay 0.995, 終盤 30% で重み平均)
#     FINAL_MIX=oasst_ja,wiki_ja (SFT 無効時のラスト 15% 対話・知識ブースト)
#     SFT_ENABLE=1 / SFT_DATA=data/sft/sft.jsonl / SFT_FRAC=0.15 / SFT_RATIO=0.7
#       (v4: prepare_sft.py で日本語＋英語のクリーン指示→回答を作り、ラスト 15% を SFT フェーズで仕上げる)
#
#   実行内容:
#     0) 不足している依存 (safetensors / tqdm / datasets / tokenizers) を確認
#     1) prepare_corpus.py … data/corpus/manifest.json が無いときだけ取得（日本語会話・Web 主役の新比率）
#     2) xuexi-data-1 を自動検出したら clean_xuexi.py --drop-apology --drop-code-heavy で掃除して学習データに追加
#     2.5) prepare_sft.py … data/sft/sft.jsonl (日本語＋英語の SFT 指示→回答) が無いときだけ生成
#     3) train_tokenizer.py --max-mb … outputs/.../tokenizer.json が無いときだけ学習
#     4) torchrun --standalone --nproc_per_node=2 scripts/train.py ... --mix "xuexi=$XUEXI_MAX_RATIO"
#        --lr-schedule wsd --optimizer <adamw|muon> --z-loss 1e-4 --beta2 0.95 [--ema] [--final-mix ...]
#        （既存の重みがあれば --resume で途中再開を自動判定）
#     5) 軽い推論スモークテスト（chat.py --prompt で日本語・英語・コード 3 問）
#     6) 最後に tar.gz 作成コマンド＋ダウンロード／配布の案内を表示
#
#   使い方:
#     ./scripts/kaggle_train_t4x2.sh
#     ./scripts/kaggle_train_t4x2.sh --profile standard --steps 3000 --time-limit 1800
#     ./scripts/kaggle_train_t4x2.sh --help
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

# ---------------------------------------------------------------------------
# 既定値（環境変数で上書き可。コマンドライン引数が最優先）
# ---------------------------------------------------------------------------
PROFILE="${PROFILE:-starter}"
PRESET="${PRESET:-0.05b}"
STEPS="${STEPS:-6000}"
TIME_LIMIT="${TIME_LIMIT:-1200}"
FINAL_SAVE_DTYPE="${FINAL_SAVE_DTYPE:-float16}"
VOCAB_SIZE="${VOCAB_SIZE:-16384}"
MICRO_BATCH="${MICRO_BATCH:-24}"
GRAD_ACCUM="${GRAD_ACCUM:-1}"
SEQ_LEN="${SEQ_LEN:-256}"
SAVE_EVERY="${SAVE_EVERY:-200}"
XUEXI_MAX_RATIO="${XUEXI_MAX_RATIO:-0.05}"
LR_SCHEDULE="${LR_SCHEDULE:-wsd}"
OPTIMIZER="${OPTIMIZER:-adamw}"
BETA2="${BETA2:-0.95}"
Z_LOSS="${Z_LOSS:-1e-4}"
EMA="${EMA:-1}"
EMA_DECAY="${EMA_DECAY:-0.995}"
EMA_START_FRAC="${EMA_START_FRAC:-0.85}"
FINAL_MIX="${FINAL_MIX:-oasst_ja,wiki_ja}"
FINAL_MIX_FRAC="${FINAL_MIX_FRAC:-0.15}"
FINAL_MIX_RATIO="${FINAL_MIX_RATIO:-0.5}"
SFT_ENABLE="${SFT_ENABLE:-1}"
SFT_DATA="${SFT_DATA:-data/sft/sft.jsonl}"
SFT_FRAC="${SFT_FRAC:-0.15}"
SFT_RATIO="${SFT_RATIO:-0.7}"
SFT_MAX_PER_SOURCE="${SFT_MAX_PER_SOURCE:-12000}"
TOKENIZER_MAX_MB="${TOKENIZER_MAX_MB:-128}"
MUON_LR="${MUON_LR:-}"
MIN_LR="${MIN_LR:-}"
CE_MODE="${CE_MODE:-auto}"
MOE_MODE="${MOE_MODE:-}"
MOE_ROUTER="${MOE_ROUTER:-}"
HEAD_MODE="${HEAD_MODE:-}"
SSM_MODE="${SSM_MODE:-}"
RESIDUAL_MODE="${RESIDUAL_MODE:-}"
ENGRAM="${ENGRAM:-0}"
TITANS_LITE="${TITANS_LITE:-0}"
COMPUTE_CONTROLLER="${COMPUTE_CONTROLLER:-0}"
ADAPTIVE_MIX="${ADAPTIVE_MIX:-0}"
OUT_DIR="${OUT_DIR:-}"
NPROC="${NPROC:-auto}"
DRY_RUN=0

CORPUS_DIR="data/corpus"
CORPUS_MANIFEST="$CORPUS_DIR/manifest.json"
XUEXI_CLEAN="data/xuexi_clean.jsonl"

usage() {
  cat <<'EOF'
孤雲LLM (Goun-AI) — Kaggle T4×2 節約 DDP 学習スクリプト

使い方:
  ./scripts/kaggle_train_t4x2.sh [オプション]

既定値（環境変数でも指定可・コマンドライン引数が優先）:
  PROFILE=starter       多ソースコーパスの量 (starter ~150MB | standard ~750MB | large ~2.2GB)
  PRESET=0.05b          モデル規模プリセット
  STEPS=6000            この実行での最大 step 数（TIME_LIMIT で早く止まることもあり）
  TIME_LIMIT=1200       学習ループの壁時計上限 秒（既定 20 分。到達したら安全停止して保存）
  FINAL_SAVE_DTYPE=float16  保存時の重み dtype（float16 で 0.05B は約 69MB・軽量）
  VOCAB_SIZE=16384      トークナイザ語彙サイズ上限
  MICRO_BATCH=24        1 回の forward のバッチ（VRAM 15GB の余裕を活かす。OOM するときは 16→8 に下げる）
  GRAD_ACCUM=1          勾配蓄積数（実効バッチ = micro-batch × grad-accum × GPU 枚数）
  SEQ_LEN=256           系列長
  SAVE_EVERY=200        N step ごとにチェックポイント保存
  XUEXI_MAX_RATIO=0.05  xuexi_clean.jsonl の比率上限（コーパス全体のこの割合以下にブロック間引き）
  LR_SCHEDULE=wsd       cosine | wsd (warmup-stable-decay, time-limit 残り 20% で decay)
  OPTIMIZER=adamw       adamw | muon (Muon: 2D 隠れ層重みに直交化更新 + 他は AdamW)
  BETA2=0.95            AdamW beta2
  Z_LOSS=1e-4           z-loss 係数 (0 で無効)
  EMA=1                 1 なら終盤の重み平均 (EMA/SWA) を保存
  FINAL_MIX=oasst_ja,wiki_ja  ラスト FINAL_MIX_FRAC で比重を上げるデータ (SFT 無効時。空で無効)
  SFT_ENABLE=1          1 なら prepare_sft.py で SFT データを生成してラスト SFT_FRAC を仕上げる
  SFT_DATA=data/sft/sft.jsonl  SFT データの出力先 (JSONL)
  SFT_FRAC=0.15         SFT フェーズの割合 (学習のラスト何割か)
  SFT_RATIO=0.7         SFT フェーズのバッチに占める SFT データの割合
  SFT_MAX_PER_SOURCE=12000  prepare_sft.py の 1 ソースあたり上限件数
  TOKENIZER_MAX_MB=128  トークナイザ学習に使うテキスト上限 MiB (空で無制限)
  CE_MODE=auto          cross entropy 方式 auto | chunked | full
  MOE_MODE= / MOE_ROUTER= / HEAD_MODE= / SSM_MODE= / RESIDUAL_MODE=  各 v2/v3 スイッチ (空で既定)
  ENGRAM=0 / TITANS_LITE=0 / COMPUTE_CONTROLLER=0 / ADAPTIVE_MIX=0   1 で有効
  OUT_DIR=outputs/kouun-<preset>  出力先フォルダ
  NPROC=auto            torchrun のプロセス数（T4×2 なら 2 / CLI で --nproc 指定可）

やること:
  0) 依存ライブラリの不足チェック（足りなければ pip install）
  1) prepare_corpus.py … data/corpus/manifest.json が無いときだけ取得
  2) xuexi-data-1 自動検出（/kaggle/input/... など）→ clean_xuexi.py --drop-apology --drop-code-heavy → data/xuexi_clean.jsonl
  2.5) prepare_sft.py … data/sft/sft.jsonl (日本語＋英語の SFT 指示→回答) が無いときだけ生成 (v4)
  3) train_tokenizer.py --max-mb … tokenizer.json が無いときだけ学習
  4) torchrun --standalone --nproc_per_node=<N> scripts/train.py ... --mix "xuexi=$XUEXI_MAX_RATIO" --sft-data ... --sft-frac ... --final-save-dtype <...> --time-limit <...> --lr-schedule wsd ...
     ※ 既存の重みがあれば --resume で途中再開を自動判定（語彙が変わったときは最初から）
  5) 軽い推論スモークテスト（chat.py --prompt で日本語・英語・コード 3 問）
  6) tar.gz 作成コマンドとダウンロード／Release 配布の案内

オプション:
  --profile <p>          starter | standard | large
  --preset <p>           モデル規模 (既定 0.05b)
  --steps <N>            この実行での最大 step 数 (既定 6000)
  --time-limit <sec>     壁時計上限 秒 (既定 1200 = 20 分; 0 で無制限)
  --final-save-dtype <d> float16 (既定) | bfloat16 | float32
  --vocab-size <N>       トークナイザ語彙サイズ上限 (既定 16384)
  --micro-batch <N>      マイクロバッチ (既定 24)
  --grad-accum <N>       勾配蓄積 (既定 1)
  --seq-len <N>          系列長 (既定 256)
  --save-every <N>       チェックポイント間隔 step (既定 200)
  --xuexi-ratio <r>      xuexi データの比率上限 (既定 0.05 = 5%)
  --out <dir>            出力先 (既定 outputs/kouun-<preset>)
  --nproc <N>            torchrun のプロセス数 (既定 auto: T4×2 で 2)
  --optimizer <o>        最適化器 adamw | muon (既定 adamw)
  --lr-schedule <s>      学習率 cosine | wsd (既定 wsd)
  --ema / --no-ema       EMA/SWA の有効/無効 (既定 有効)
  --z-loss <v>           z-loss 係数 (既定 1e-4)
  --no-sft                SFT フェーズを無効化して final-mix を使う
  --sft-data <path>      SFT データの出力先 JSONL (既定 data/sft/sft.jsonl)
  --sft-frac <f>         SFT フェーズの割合 (既定 0.15)
  --sft-ratio <r>        SFT フェーズのバッチに占める SFT 割合 (既定 0.7)
  --sft-max-per-source <N>  prepare_sft.py の 1 ソースあたり上限件数 (既定 12000)
  --dry-run              実行予定のコマンドを表示するだけ（何も変更しない）
  -h, --help             このヘルプ

例:
  ./scripts/kaggle_train_t4x2.sh
  ./scripts/kaggle_train_t4x2.sh --profile standard --steps 3000 --time-limit 1800
  ./scripts/kaggle_train_t4x2.sh --time-limit 600 --final-save-dtype float16
EOF
}

die() {
  echo "[エラー] $*" >&2
  echo "  ./scripts/kaggle_train_t4x2.sh --help で使い方を確認してください。" >&2
  exit 1
}

# ---------------------------------------------------------------------------
# 引数解析
# ---------------------------------------------------------------------------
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
    --optimizer)        need_value "$1" "$#"; OPTIMIZER="$2"; shift ;;
    --optimizer=*)      OPTIMIZER="${1#*=}" ;;
    --lr-schedule)      need_value "$1" "$#"; LR_SCHEDULE="$2"; shift ;;
    --lr-schedule=*)    LR_SCHEDULE="${1#*=}" ;;
    --z-loss)           need_value "$1" "$#"; Z_LOSS="$2"; shift ;;
    --z-loss=*)         Z_LOSS="${1#*=}" ;;
    --ema)              EMA=1 ;;
    --no-ema)           EMA=0 ;;
    --final-mix)        need_value "$1" "$#"; FINAL_MIX="$2"; shift ;;
    --final-mix=*)      FINAL_MIX="${1#*=}" ;;
    --sft-enable)       SFT_ENABLE=1 ;;
    --no-sft)           SFT_ENABLE=0 ;;
    --sft-data)         need_value "$1" "$#"; SFT_DATA="$2"; shift ;;
    --sft-data=*)       SFT_DATA="${1#*=}" ;;
    --sft-frac)         need_value "$1" "$#"; SFT_FRAC="$2"; shift ;;
    --sft-frac=*)       SFT_FRAC="${1#*=}" ;;
    --sft-ratio)        need_value "$1" "$#"; SFT_RATIO="$2"; shift ;;
    --sft-ratio=*)      SFT_RATIO="${1#*=}" ;;
    --sft-max-per-source) need_value "$1" "$#"; SFT_MAX_PER_SOURCE="$2"; shift ;;
    --sft-max-per-source=*) SFT_MAX_PER_SOURCE="${1#*=}" ;;
    --out)              need_value "$1" "$#"; OUT_DIR="$2"; shift ;;
    --out=*)            OUT_DIR="${1#*=}" ;;
    --nproc)            need_value "$1" "$#"; NPROC="$2"; shift ;;
    --nproc=*)          NPROC="${1#*=}" ;;
    --dry-run)          DRY_RUN=1 ;;
    *) die "未知のオプション: $1" ;;
  esac
  shift
done

# 値の検証
case "$PROFILE" in starter|standard|large) ;; *) die "未知の profile: $PROFILE (starter|standard|large)" ;; esac
case "$FINAL_SAVE_DTYPE" in float16|bfloat16|float32) ;; *) die "未知の --final-save-dtype: $FINAL_SAVE_DTYPE (float16|bfloat16|float32)" ;; esac
case "$OPTIMIZER" in adamw|muon) ;; *) die "未知の --optimizer: $OPTIMIZER (adamw|muon)" ;; esac
case "$LR_SCHEDULE" in cosine|wsd) ;; *) die "未知の --lr-schedule: $LR_SCHEDULE (cosine|wsd)" ;; esac
if [[ -z "$OUT_DIR" ]]; then OUT_DIR="outputs/kouun-$PRESET"; fi

PY="${PYTHON:-python}"
if ! command -v "$PY" >/dev/null 2>&1; then PY=python3; fi
command -v "$PY" >/dev/null 2>&1 || die "python が見つかりません"

echo "===== 孤雲LLM Kaggle T4×2 節約 DDP 学習 ====="
echo "  profile          : $PROFILE"
echo "  preset           : $PRESET"
echo "  steps (この実行) : $STEPS"
echo "  time-limit       : ${TIME_LIMIT}s ($(( TIME_LIMIT / 60 )) 分) ※ 0=無制限"
echo "  final-save-dtype : $FINAL_SAVE_DTYPE"
echo "  vocab-size       : $VOCAB_SIZE"
echo "  micro-batch      : $MICRO_BATCH   grad-accum: $GRAD_ACCUM   seq-len: $SEQ_LEN"
echo "  xuexi-max-ratio  : $XUEXI_MAX_RATIO"
echo "  lr-schedule      : $LR_SCHEDULE   optimizer: $OPTIMIZER   beta2: $BETA2   z-loss: $Z_LOSS"
echo "  ema              : $EMA (decay=$EMA_DECAY, start=$EMA_START_FRAC)"
echo "  final-mix        : ${FINAL_MIX:-off}"
echo "  sft              : enable=$SFT_ENABLE data=$SFT_DATA frac=$SFT_FRAC ratio=$SFT_RATIO max_per_source=$SFT_MAX_PER_SOURCE"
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
# 0) 依存ライブラリの確認
# ===========================================================================
echo "== 0) 依存ライブラリの確認 =="
if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "  [dry-run] import torch, tokenizers, safetensors, tqdm, datasets を確認（足りなければ pip install）"
else
  if ! "$PY" - <<'PY' >/dev/null 2>&1
import importlib.util, sys
missing = [m for m in ("torch", "tokenizers", "safetensors", "tqdm", "datasets") if importlib.util.find_spec(m) is None]
sys.exit(1 if missing else 0)
PY
  then
    echo "[情報] 不足している依存を pip install します (safetensors tqdm datasets tokenizers)"
    "$PY" -m pip install -q --upgrade safetensors tqdm datasets tokenizers
  else
    echo "[OK] 必要な依存は揃っています"
  fi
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
# 2) xuexi-data-1 の自動検出 → clean_xuexi.py
# ===========================================================================
echo ""
echo "== 2) xuexi-data-1 の自動検出と掃除 =="
XUEXI_INPUT=""
if [[ -f "$XUEXI_CLEAN" ]]; then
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
if [[ -f "$XUEXI_CLEAN" ]]; then
  DATA_PARTS="$DATA_PARTS,$XUEXI_CLEAN"
  MIX_ARGS=(--mix "xuexi=$XUEXI_MAX_RATIO")
fi
if [[ "$DRY_RUN" -eq 0 && ! -f "$CORPUS_MANIFEST" ]]; then
  die "$CORPUS_MANIFEST が作られませんでした（prepare_corpus.py の出力を確認してください）"
fi
echo "[情報] 学習データ (--data): $DATA_PARTS"

# ===========================================================================
# 2.5) SFT データセット (v4: 日本語＋英語の指示→回答) 未生成時のみ
# ===========================================================================
echo ""
echo "== 2.5) SFT データセット (prepare_sft.py, 出力: $SFT_DATA) =="
if [[ "$SFT_ENABLE" == "1" ]]; then
  if [[ -f "$SFT_DATA" ]]; then
    echo "[OK] 既存の SFT データを使います: $SFT_DATA"
  else
    echo "[情報] $SFT_DATA が無いので prepare_sft.py で生成します (max-per-source=$SFT_MAX_PER_SOURCE)"
    run "$PY" scripts/prepare_sft.py --out "$SFT_DATA" --max-per-source "$SFT_MAX_PER_SOURCE"
  fi
else
  echo "[情報] SFT は無効 (--no-sft / SFT_ENABLE=0)。ラスト区間は final-mix を使います"
fi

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
# 4) DDP 学習（--resume 自動判定 / time-limit で安全停止）
# ===========================================================================
echo ""
echo "== 4) DDP 学習 (preset=$PRESET, steps=$STEPS, time-limit=${TIME_LIMIT}s, dtype=$FINAL_SAVE_DTYPE) =="

# GPU 枚数 → nproc 自動判定
if [[ "$NPROC" == "auto" ]]; then
  if [[ "$DRY_RUN" -eq 1 ]]; then
    NPROC=2
  else
    GPU_COUNT="$("$PY" - <<'PY' 2>/dev/null || echo 0
import torch
print(torch.cuda.device_count() if torch.cuda.is_available() else 0)
PY
)"
    if [[ "${GPU_COUNT:-0}" -ge 2 ]]; then
      NPROC=2
    elif [[ "${GPU_COUNT:-0}" -eq 1 ]]; then
      echo "[注意] GPU が 1 枚しか見えません。nproc=1 で実行します（T4×2 なら Accelerator を GPU T4 x2 に設定してください）"
      NPROC=1
    else
      echo "[注意] CUDA GPU が見えません（CPU 実行になります）。nproc=1 で実行します"
      NPROC=1
    fi
  fi
fi

TORCHRUN_CMD=()
if command -v torchrun >/dev/null 2>&1; then
  TORCHRUN_CMD=(torchrun)
else
  TORCHRUN_CMD=("$PY" -m torch.distributed.run)
fi

# 途中再開の自動判定: 重みとトークナイザが揃っていれば --resume
RESUME=0
if [[ -f "$OUT_DIR/model.safetensors" || -f "$OUT_DIR/pytorch_model.bin" ]]; then
  if [[ -f "$TOKENIZER" && -f "$OUT_DIR/config.json" ]]; then
    RESUME=1
  fi
fi

EXTRA_ARGS=(
  --lr-schedule "$LR_SCHEDULE"
  --optimizer "$OPTIMIZER"
  --beta2 "$BETA2"
  --z-loss "$Z_LOSS"
  --ce-mode "$CE_MODE"
)
if [[ "$EMA" == "1" ]]; then
  EXTRA_ARGS+=(--ema --ema-decay "$EMA_DECAY" --ema-start-frac "$EMA_START_FRAC")
fi
if [[ "$SFT_ENABLE" == "1" ]]; then
  EXTRA_ARGS+=(--sft-data "$SFT_DATA" --sft-frac "$SFT_FRAC" --sft-ratio "$SFT_RATIO")
elif [[ -n "$FINAL_MIX" ]]; then
  EXTRA_ARGS+=(--final-mix "$FINAL_MIX" --final-mix-frac "$FINAL_MIX_FRAC" --final-mix-ratio "$FINAL_MIX_RATIO")
fi
if [[ -n "$MUON_LR" ]]; then EXTRA_ARGS+=(--muon-lr "$MUON_LR"); fi
if [[ -n "$MIN_LR" ]]; then EXTRA_ARGS+=(--min-lr "$MIN_LR"); fi
if [[ -n "$MOE_MODE" ]]; then EXTRA_ARGS+=(--moe-mode "$MOE_MODE"); fi
if [[ -n "$MOE_ROUTER" ]]; then EXTRA_ARGS+=(--moe-router "$MOE_ROUTER"); fi
if [[ -n "$HEAD_MODE" ]]; then EXTRA_ARGS+=(--head-mode "$HEAD_MODE"); fi
if [[ -n "$SSM_MODE" ]]; then EXTRA_ARGS+=(--ssm-mode "$SSM_MODE"); fi
if [[ -n "$RESIDUAL_MODE" ]]; then EXTRA_ARGS+=(--residual-mode "$RESIDUAL_MODE"); fi
if [[ "$ENGRAM" == "1" ]]; then EXTRA_ARGS+=(--engram); fi
if [[ "$TITANS_LITE" == "1" ]]; then EXTRA_ARGS+=(--titans-lite); fi
if [[ "$COMPUTE_CONTROLLER" == "1" ]]; then EXTRA_ARGS+=(--compute-controller); fi
if [[ "$ADAPTIVE_MIX" == "1" ]]; then EXTRA_ARGS+=(--adaptive-mix); fi

TRAIN_ARGS=(
  "${TORCHRUN_CMD[@]}" --standalone --nproc_per_node="$NPROC" scripts/train.py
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
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
  ${MIX_ARGS[@]+"${MIX_ARGS[@]}"}
)
if [[ "$RESUME" -eq 1 ]]; then
  echo "[情報] 既存の重みを検出 → --resume $OUT_DIR で続きから学習します"
  TRAIN_ARGS+=(--resume "$OUT_DIR")
else
  echo "[情報] 最初から学習します（既存の重みなし）"
fi

run "${TRAIN_ARGS[@]}"

# ===========================================================================
# 5) 軽い推論スモークテスト（日本語・英語・コード 3 問）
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
# 6) 配布用 tar.gz の作成コマンド / ダウンロード案内
# ===========================================================================
echo ""
echo "== 6) 完成品のまとめ方 =="
WEIGHT_FILE="model.safetensors"
if [[ "$DRY_RUN" -eq 0 && ! -f "$OUT_DIR/model.safetensors" && -f "$OUT_DIR/pytorch_model.bin" ]]; then
  WEIGHT_FILE="pytorch_model.bin"
fi
PACK_FILES=(config.json tokenizer.json "$WEIGHT_FILE")
for opt in metadata.json training_log.json; do
  if [[ "$DRY_RUN" -eq 1 || -f "$OUT_DIR/$opt" ]]; then PACK_FILES+=("$opt"); fi
done

echo "  1) Kaggle 上で tar.gz にまとめる:"
echo "     tar -czf kouun-latest.tar.gz -C $OUT_DIR ${PACK_FILES[*]}"
echo ""
echo "  2) Kaggle Notebook 右パネルの Output (/kaggle/working) から kouun-latest.tar.gz をダウンロード"
echo "     → Mac の Goun-AI 直下に置いて:"
echo "       mkdir -p outputs/latest && tar -xzf kouun-latest.tar.gz -C outputs/latest && ./scripts/run_mac_demo.sh"
echo ""
echo "  3) そのまま GitHub Release に配布する場合（Mac 側 or 認証済み環境で）:"
echo "     ./scripts/publish_release.sh latest $OUT_DIR"
echo "     → Mac では ./scripts/run_mac_demo.sh 一発で Release を取得＆起動できます。"
echo ""
echo "  ※ 重みは絶対に git commit しないこと（.gitignore の outputs/ 維持・配布は Release アセットで）。"
if [[ -f "$OUT_DIR/training_log.json" ]]; then
  echo "  ※ 時間上限で止まった場合も $OUT_DIR にチェックポイントが保存されています。次回同じスクリプトを実行すると --resume で続きを学習します。"
fi
echo ""
echo "===== 完了 ====="
