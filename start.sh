#!/usr/bin/env bash
# =============================================================================
# 孤雲LLM (Goun-AI) — Mac 一発起動スクリプト
#
#   ./start.sh を 1 コマンド叩くだけで、次の 5 ステップを順に自動実行し、
#   学習が終わったらそのまま対話 CLI を開きます。
#
#     Step 1  環境セットアップ (.venv が無ければ setup_mac.sh → 有効化 → MPS 確認)
#     Step 2  学習データ準備     (多ソースコーパス starter ~150MB / xuexi-data-1 があれば掃除して追加)
#     Step 3  トークナイザ学習   (Byte-level BPE, vocab 上限 16384)
#     Step 4  本格学習           (preset 0.1b / steps 1000 / seq_len 256 / micro_batch 4)
#     Step 5  対話 CLI           (python scripts/chat.py --bundle outputs/kouun-0.05b)
#
#   オプション・環境変数の一覧: ./start.sh --help
#   実行予定の確認だけ (何も変更しない): ./start.sh --dry-run
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# ---------------------------------------------------------------------------
# 既定値（環境変数で上書き可。コマンドライン引数が最優先）
# ---------------------------------------------------------------------------
PROFILE="${PROFILE:-starter}"
PRESET="${PRESET:-0.1b}"
STEPS="${STEPS:-1000}"
VOCAB_SIZE="${VOCAB_SIZE:-16384}"
SEQ_LEN="${SEQ_LEN:-256}"
MICRO_BATCH="${MICRO_BATCH:-4}"
SAVE_EVERY="${SAVE_EVERY:-200}"
OUT_DIR="${OUT_DIR:-}"

CHAT_ONLY=0
RETRAIN=0
DRY_RUN=0

CORPUS_DIR="data/corpus"
CORPUS_MANIFEST="$CORPUS_DIR/manifest.json"
XUEXI_CLEAN="data/xuexi_clean.jsonl"
STATE_BASENAME=".start_sh_state"

# ---------------------------------------------------------------------------
# ヘルプ
# ---------------------------------------------------------------------------
usage() {
  cat <<'EOF'
孤雲LLM (Goun-AI) — Mac 一発起動スクリプト

使い方:
  ./start.sh [オプション]
  ./start.sh --help

やること (5 ステップを順に実行し、最後に対話 CLI を開く):
  Step 1  環境セットアップ   .venv が無ければ ./scripts/setup_mac.sh を実行 → .venv を有効化 → MPS 検出を表示
  Step 2  学習データ準備     data/corpus/manifest.json が無ければ多ソースコーパスを取得 (既定 starter 約 150MB)
                             ~/Downloads/xuexi-data-1 (または ./xuexi-data-1, ./data/xuexi-data-1) があり
                             data/xuexi_clean.jsonl が無ければ clean_xuexi.py で掃除して学習データに追加
                             (xuexi-data-1 が無ければスキップしてそのまま続行)
  Step 3  トークナイザ学習   outputs/kouun-<preset>/tokenizer.json が無ければ学習 (既定 vocab 上限 16384)
  Step 4  本格学習           scripts/train.py (v5 既定 preset=0.1b, steps=1000, seq_len=256, micro_batch=4, save_every=200)
                             ・完了済み        → 学習をスキップして対話 CLI へ
                             ・途中チェックポイントだけ → --resume で残りの step 数だけ再開
                             ・--retrain       → 既存の重みを無視して最初から
  Step 5  対話 CLI           exec python scripts/chat.py --bundle outputs/kouun-<preset>

オプション:
  --profile <名前>    多ソースコーパスの量: starter (既定, ~150MB) | standard (~750MB) | large (~2.2GB)
  --preset <名前>     モデル規模プリセット (既定: 0.1b)
  --steps <N>         学習 step 数の目標 (既定: 1000)。途中再開時は残りの step 数を自動計算して渡す
  --vocab-size <N>    トークナイザの語彙サイズ上限 (既定: 16384)
  --seq-len <N>       系列長 (既定: 256)
  --micro-batch <N>   1 回の forward のバッチ (既定: 4)
  --save-every <N>    N step ごとにチェックポイント保存 (既定: 200)
  --out <dir>         出力先フォルダ (既定: outputs/kouun-<preset>)
  --chat-only         学習・データ準備をスキップして、今すぐ対話 CLI を開く (--out と併用可)
  --retrain           既存の重みを無視して最初から学習し直す
  --dry-run           実行予定のコマンドを表示するだけで、何も変更しない
  -h, --help          このヘルプ

環境変数 (同じ意味。コマンドライン引数が優先):
  PROFILE=starter    PRESET=0.1b    STEPS=1000    VOCAB_SIZE=16384
  SEQ_LEN=256        MICRO_BATCH=4   SAVE_EVERY=200
  OUT_DIR=outputs/kouun-<preset>

例:
  ./start.sh                                    # 最初の一発 (セットアップ → 学習 → 対話 CLI)
  ./start.sh --profile standard --steps 2000    # データ多め・学習長め
  ./start.sh --chat-only                        # 学習済みモデルで対話だけ開く
  ./start.sh --retrain                          # 学習を最初からやり直す
  ./start.sh --dry-run                          # 実行予定の確認だけ (何も変更しない)
  ./start.sh --steps 1500                       # 完了済みモデルに続きの step を足す

※ 生成されたデータ・トークナイザ・学習成果物は data/ と outputs/ (.gitignore 済み) に置かれ、コミットされません。
EOF
}

# ---------------------------------------------------------------------------
# 引数解析 (コマンドライン引数 > 環境変数 > 既定値)
# ---------------------------------------------------------------------------
die() {
  echo "[エラー] $*" >&2
  echo "  ./start.sh --help で使い方を確認してください。" >&2
  exit 2
}

need_value() {  # $1=オプション名 $2=個数
  if [[ "$2" -lt 2 ]]; then
    die "$1 には値が必要です"
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --dry-run)
      DRY_RUN=1
      ;;
    --chat-only)
      CHAT_ONLY=1
      ;;
    --retrain)
      RETRAIN=1
      ;;
    --profile)
      need_value "$1" "$#"; PROFILE="$2"; shift
      ;;
    --profile=*)
      PROFILE="${1#*=}"
      ;;
    --preset)
      need_value "$1" "$#"; PRESET="$2"; shift
      ;;
    --preset=*)
      PRESET="${1#*=}"
      ;;
    --steps)
      need_value "$1" "$#"; STEPS="$2"; shift
      ;;
    --steps=*)
      STEPS="${1#*=}"
      ;;
    --vocab-size)
      need_value "$1" "$#"; VOCAB_SIZE="$2"; shift
      ;;
    --vocab-size=*)
      VOCAB_SIZE="${1#*=}"
      ;;
    --seq-len)
      need_value "$1" "$#"; SEQ_LEN="$2"; shift
      ;;
    --seq-len=*)
      SEQ_LEN="${1#*=}"
      ;;
    --micro-batch)
      need_value "$1" "$#"; MICRO_BATCH="$2"; shift
      ;;
    --micro-batch=*)
      MICRO_BATCH="${1#*=}"
      ;;
    --save-every)
      need_value "$1" "$#"; SAVE_EVERY="$2"; shift
      ;;
    --save-every=*)
      SAVE_EVERY="${1#*=}"
      ;;
    --out)
      need_value "$1" "$#"; OUT_DIR="$2"; shift
      ;;
    --out=*)
      OUT_DIR="${1#*=}"
      ;;
    *)
      die "不明な引数です: $1"
      ;;
  esac
  shift
done

# ---- 値の検証 ----
case "$PROFILE" in
  starter|standard|large) ;;
  *) die "--profile は starter | standard | large のいずれかです (指定: $PROFILE)" ;;
esac

for _pair in "steps:$STEPS" "vocab-size:$VOCAB_SIZE" "seq-len:$SEQ_LEN" "micro-batch:$MICRO_BATCH" "save-every:$SAVE_EVERY"; do
  _name="${_pair%%:*}"
  _val="${_pair#*:}"
  if ! [[ "$_val" =~ ^[0-9]+$ ]]; then
    die "--$_name は 0 以上の整数で指定してください (指定: $_val)"
  fi
done
if [[ "$STEPS" -lt 1 ]]; then
  die "--steps は 1 以上にしてください (指定: $STEPS)"
fi

if [[ -z "$OUT_DIR" ]]; then
  OUT_DIR="outputs/kouun-${PRESET}"
fi

# ---------------------------------------------------------------------------
# 表示・実行ヘルパー
# ---------------------------------------------------------------------------
CURRENT_STEP="準備"
CURRENT_CMD=""

quote_cmd() {
  local out="" a
  for a in "$@"; do
    case "$a" in
      ""|*[!A-Za-z0-9_./:=,@%+-]*)
        out="$out '$a'"
        ;;
      *)
        out="$out $a"
        ;;
    esac
  done
  printf '%s' "${out# }"
}

print_cmd() {
  CURRENT_CMD="$(quote_cmd "$@")"
  printf '  $ %s\n' "$CURRENT_CMD"
}

run_cmd() {
  print_cmd "$@"
  if [[ $DRY_RUN -eq 1 ]]; then
    return 0
  fi
  "$@"
}

step() {
  CURRENT_STEP="$1"
  printf '\n========== %s ==========\n' "$1"
}

on_error() {
  local code="$1" line="$2"
  echo "" >&2
  echo "[エラー] ${CURRENT_STEP} で失敗しました (exit=${code}, line=${line})" >&2
  if [[ -n "$CURRENT_CMD" ]]; then
    echo "  失敗したコマンド: $CURRENT_CMD" >&2
  fi
  echo "  上のエラーメッセージを確認してください。修正後にもう一度 ./start.sh を実行すると、" >&2
  echo "  完了済みの部分 (.venv / コーパス / トークナイザ / 学習チェックポイント) はスキップして続きから進みます。" >&2
  exit "$code"
}
trap 'on_error $? $LINENO' ERR

# ---------------------------------------------------------------------------
# 学習状態の判定 (完了済みスキップ / 途中再開 / --retrain / 最初から)
# ---------------------------------------------------------------------------
weights_exist() {
  [[ -f "$OUT_DIR/model.safetensors" || -f "$OUT_DIR/pytorch_model.bin" ]]
}

pick_python() {
  if [[ -x ".venv/bin/python" ]]; then
    echo ".venv/bin/python"
  elif command -v python3 >/dev/null 2>&1; then
    echo "python3"
  elif command -v python >/dev/null 2>&1; then
    echo "python"
  else
    echo ""
  fi
}

META_STAGE=""
TRAIN_STATUS=""
STEPS_DONE=0
STEPS_PLANNED=0

read_bundle_state() {
  # $OUT_DIR/metadata.json と training_log.json から stage / status / steps_completed / steps_planned を読む
  META_STAGE=""
  TRAIN_STATUS=""
  STEPS_DONE=0
  STEPS_PLANNED=0
  local py="$1"
  if [[ -z "$py" ]]; then
    return 0
  fi
  local out=""
  out="$("$py" - "$OUT_DIR" <<'PY'
import json
import os
import sys

out = sys.argv[1]


def load(name):
    try:
        with open(os.path.join(out, name), encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


meta = load("metadata.json")
log = load("training_log.json")
summary = log.get("summary") if isinstance(log, dict) and isinstance(log.get("summary"), dict) else None
if not summary:
    t = meta.get("training") if isinstance(meta, dict) else None
    summary = t if isinstance(t, dict) else {}


def as_int(v):
    try:
        return int(v)
    except Exception:
        return 0


print("|".join([
    str(meta.get("stage") or "") if isinstance(meta, dict) else "",
    str(summary.get("status") or ""),
    str(as_int(summary.get("steps_completed"))),
    str(as_int(summary.get("steps_planned"))),
]))
PY
)"
  IFS='|' read -r META_STAGE TRAIN_STATUS STEPS_DONE STEPS_PLANNED <<< "$out" || true
  [[ -n "${STEPS_DONE:-}" ]] || STEPS_DONE=0
  [[ -n "${STEPS_PLANNED:-}" ]] || STEPS_PLANNED=0
}

state_file_path() { echo "$OUT_DIR/$STATE_BASENAME"; }

state_field() {  # $1=base_steps|plan_steps → 値 (無ければ空)
  local f
  f="$(state_file_path)"
  if [[ ! -f "$f" ]]; then
    return 0
  fi
  sed -n "s/^$1=\\([0-9][0-9]*\\)\$/\\1/p" "$f" | head -n 1
}

write_state() {  # $1=学習開始時点の累積 base, $2=今回の plan
  mkdir -p "$OUT_DIR"
  printf 'base_steps=%s\nplan_steps=%s\nupdated_at=%s\n' "$1" "$2" "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" \
    > "$(state_file_path)"
}

PY_READ="$(pick_python)"

STATE="fresh"     # fresh | retrain | resume | completed
BASE_DONE=0       # 学習開始時点で済んでいる累積 step 数
TRAIN_STEPS="$STEPS"
STEPS_HINT=""     # 画面表示用の補足

if ! weights_exist; then
  STATE="fresh"
  BASE_DONE=0
else
  read_bundle_state "$PY_READ"
  s_base="$(state_field base_steps || true)"
  s_plan="$(state_field plan_steps || true)"
  s_file="$(state_file_path)"
  meta_file="$OUT_DIR/metadata.json"

  # この状態ファイル (.start_sh_state) が記録した学習ジョブの結果を metadata が持っているか
  state_match=0
  if [[ -n "$s_base" && -n "$s_plan" && -f "$meta_file" && "$s_plan" == "$STEPS_PLANNED" ]]; then
    if [[ ! "$meta_file" -ot "$s_file" ]]; then
      state_match=1
    fi
  fi

  if [[ $state_match -eq 1 ]]; then
    if [[ "$TRAIN_STATUS" == "completed" ]]; then
      BASE_DONE=$(( s_base + s_plan ))
    else
      # 途中チェックポイント (stage=checkpoint_step_N / stopped_by_time_limit など)
      BASE_DONE=$(( s_base + STEPS_DONE ))
    fi
  elif [[ -n "$s_base" && -f "$s_file" && -f "$meta_file" && "$meta_file" -ot "$s_file" ]]; then
    # 状態ファイルを書いたあと、まだ一度も保存されていない → 重みは開始時点 (base) のまま
    BASE_DONE="$s_base"
  else
    # 状態ファイル無し (train.py を直接実行した場合など) → metadata の値をそのまま使う
    BASE_DONE="$STEPS_DONE"
  fi

  if [[ $RETRAIN -eq 1 ]]; then
    STATE="retrain"
    BASE_DONE=0
    TRAIN_STEPS="$STEPS"
  elif [[ "$TRAIN_STATUS" == "completed" && "$BASE_DONE" -ge "$STEPS" ]]; then
    STATE="completed"
    TRAIN_STEPS=0
  else
    STATE="resume"
    TRAIN_STEPS=$(( STEPS - BASE_DONE ))
    if [[ "$TRAIN_STEPS" -le 0 ]]; then
      # 完了扱いではないのに目標以上まで進んでいる → 追加で STEPS 回続ける
      TRAIN_STEPS="$STEPS"
    elif [[ "$TRAIN_STATUS" == "completed" ]]; then
      STEPS_HINT="完了済み (${BASE_DONE} steps) だが --steps ${STEPS} まで足りないので残りを学習"
    elif [[ -z "$TRAIN_STATUS" ]]; then
      STEPS_HINT="学習ログが読めないため、重みからあと ${TRAIN_STEPS} steps 続行"
    else
      STEPS_HINT="途中チェックポイント (${BASE_DONE} steps 済み) から再開"
    fi
  fi
fi

case "$STATE" in
  fresh)     STATE_LABEL="未学習（最初から学習します）" ;;
  retrain)   STATE_LABEL="--retrain（最初から学習し直します）" ;;
  resume)    STATE_LABEL="途中再開（済み ${BASE_DONE} steps / 目標 ${STEPS} → 残り ${TRAIN_STEPS} steps）" ;;
  completed) STATE_LABEL="学習完了済み（${BASE_DONE} steps）→ 学習はスキップして対話 CLI へ" ;;
  *)         STATE_LABEL="$STATE" ;;
esac

echo "== 孤雲LLM (Goun-AI) 一発起動 =="
echo "  repo      : $SCRIPT_DIR"
echo "  OS / arch : $(uname -s) $(uname -r) / $(uname -m)"
echo "  出力先    : $OUT_DIR"
echo "  mode      : $STATE_LABEL"
echo "  学習設定  : preset=$PRESET  steps=$STEPS  seq_len=$SEQ_LEN  micro_batch=$MICRO_BATCH  save_every=$SAVE_EVERY"
echo "  データ    : profile=$PROFILE  corpus=$CORPUS_DIR  xuexi=$XUEXI_CLEAN"
if [[ $DRY_RUN -eq 1 ]]; then
  echo ""
  echo "***** dry-run: 以下は実行予定の表示のみで、何も変更しません *****"
fi

# ===========================================================================
# --chat-only : 学習もデータ準備もせず、いますぐ対話 CLI
# ===========================================================================
if [[ $CHAT_ONLY -eq 1 ]]; then
  step "対話 CLI (--chat-only: データ準備・トークナイザ・学習はスキップ)"
  if [[ $DRY_RUN -eq 1 ]]; then
    if [[ ! -f "$OUT_DIR/config.json" || ! -f "$OUT_DIR/tokenizer.json" ]] || ! weights_exist; then
      echo "[!] $OUT_DIR に学習済みバンドルが見つかりません（--chat-only では先に学習が必要です）"
    fi
    echo "  $ source .venv/bin/activate"
    print_cmd python scripts/chat.py --bundle "$OUT_DIR"
    echo ""
    echo "===== dry-run 完了（何も変更していません） ====="
    exit 0
  fi
  if [[ ! -f ".venv/bin/activate" ]]; then
    echo "[エラー] .venv がまだありません。先に ./start.sh を一度実行してください（.venv が作られます）。" >&2
    exit 1
  fi
  missing=""
  [[ -f "$OUT_DIR/config.json" ]] || missing="$missing config.json"
  [[ -f "$OUT_DIR/tokenizer.json" ]] || missing="$missing tokenizer.json"
  if ! weights_exist; then
    missing="$missing model.safetensors"
  fi
  if [[ -n "$missing" ]]; then
    echo "[エラー] 学習済みバンドルがありません: $OUT_DIR (不足:${missing})" >&2
    echo "        先に ./start.sh を実行して学習してください。" >&2
    exit 1
  fi
  set +u
  # shellcheck disable=SC1091
  source .venv/bin/activate
  set -u
  step "Step 5/5 対話 CLI を起動"
  echo "対話 CLI を開きます: python scripts/chat.py --bundle $OUT_DIR  (終了は /quit)"
  CURRENT_STEP="Step 5/5 対話 CLI ($OUT_DIR)"
  exec python scripts/chat.py --bundle "$OUT_DIR"
fi

# ===========================================================================
# Step 1/5  環境セットアップ
# ===========================================================================
step "Step 1/5 環境セットアップ (.venv / 依存 / MPS 確認)"
if [[ -f .venv/bin/activate ]]; then
  echo "[OK] 既存の .venv を使います"
else
  echo "[情報] .venv が無いので ./scripts/setup_mac.sh を実行します（初回は torch のダウンロードで数分かかります）"
  run_cmd ./scripts/setup_mac.sh
fi

if [[ $DRY_RUN -eq 1 ]]; then
  echo "  $ source .venv/bin/activate"
  print_cmd python -c 'import torch; print("MPS:", torch.backends.mps.is_available())'
else
  set +u
  # shellcheck disable=SC1091
  source .venv/bin/activate
  set -u
  echo "[OK] .venv を有効化: $(command -v python) ($(python --version 2>&1))"
  python -c 'import torch; print("MPS:", torch.backends.mps.is_available())'
fi

# ===========================================================================
# Step 2〜4  (学習が完了済みならスキップして Step 5 へ)
# ===========================================================================
if [[ "$STATE" == "completed" ]]; then
  step "Step 2/5 学習データ準備 — スキップ（学習は完了済み）"
  echo "[スキップ] 学習は完了済みです: $OUT_DIR (${BASE_DONE} steps / 目標 ${STEPS} steps)"
  echo "  データ準備・トークナイザ学習・学習は行わず、対話 CLI へ進みます。"
  echo "  ・もっと学習したい   → ./start.sh --steps <大きい数>  (残りの step 数を計算して再開)"
  echo "  ・最初からやり直す   → ./start.sh --retrain"
  step "Step 3/5 トークナイザ学習 — スキップ（学習は完了済み）"
  step "Step 4/5 本格学習 — スキップ（学習は完了済み）"
else
  # -------------------------------------------------------------------------
  # Step 2/5  学習データ準備
  # -------------------------------------------------------------------------
  step "Step 2/5 学習データ準備 (多ソースコーパス + xuexi-data-1)"

  CORPUS_READY=0
  if [[ -f "$CORPUS_MANIFEST" ]]; then
    echo "[OK] 既存の多ソースコーパスを使います: $CORPUS_DIR (manifest.json あり)"
    CORPUS_READY=1
  else
    echo "[情報] $CORPUS_MANIFEST が無いので多ソースコーパスを取得します (profile=$PROFILE)"
    run_cmd python scripts/prepare_corpus.py --profile "$PROFILE" --out-dir "$CORPUS_DIR"
    CORPUS_READY=1
    if [[ $DRY_RUN -eq 0 && ! -f "$CORPUS_MANIFEST" ]]; then
      echo "[エラー] $CORPUS_MANIFEST が作られませんでした (prepare_corpus.py の出力を確認してください)" >&2
      exit 1
    fi
  fi

  XUEXI_READY=0
  XUEXI_INPUT=""
  for cand in "$HOME/Downloads/xuexi-data-1" "$SCRIPT_DIR/xuexi-data-1" "$SCRIPT_DIR/data/xuexi-data-1"; do
    if [[ -e "$cand" ]]; then
      XUEXI_INPUT="$cand"
      break
    fi
  done

  if [[ -f "$XUEXI_CLEAN" ]]; then
    echo "[OK] 既存の掃除済み xuexi データを使います: $XUEXI_CLEAN"
    XUEXI_READY=1
  elif [[ -n "$XUEXI_INPUT" ]]; then
    xdisp="${XUEXI_INPUT/#$HOME/~}"
    echo "[情報] $xdisp が見つかったので掃除して $XUEXI_CLEAN を作ります (clean_xuexi.py)"
    run_cmd python scripts/clean_xuexi.py --input "$XUEXI_INPUT" --output "$XUEXI_CLEAN" --drop-apology --drop-code-heavy
    XUEXI_READY=1
    if [[ $DRY_RUN -eq 0 && ! -f "$XUEXI_CLEAN" ]]; then
      echo "[エラー] $XUEXI_CLEAN が作られませんでした (clean_xuexi.py の出力を確認してください)" >&2
      exit 1
    fi
  else
    echo "[情報] xuexi-data-1 が見つかりません (~/Downloads/xuexi-data-1, ./xuexi-data-1, ./data/xuexi-data-1) → xuexi なしで続行します"
  fi

  DATA_PARTS=""
  if [[ $CORPUS_READY -eq 1 ]]; then
    DATA_PARTS="$CORPUS_DIR"
  fi
  if [[ $XUEXI_READY -eq 1 ]]; then
    if [[ -n "$DATA_PARTS" ]]; then
      DATA_PARTS="$DATA_PARTS,$XUEXI_CLEAN"
    else
      DATA_PARTS="$XUEXI_CLEAN"
    fi
  fi
  if [[ -z "$DATA_PARTS" ]]; then
    echo "[エラー] 学習に使えるデータがありません。ネットワーク接続と $CORPUS_MANIFEST を確認してください。" >&2
    exit 1
  fi
  echo "[情報] 学習データ (--data): $DATA_PARTS"
  MIX_ARGS=()
  if [[ $XUEXI_READY -eq 1 && $CORPUS_READY -eq 1 ]]; then
    MIX_ARGS=(--mix "xuexi=0.05")
    echo "[情報] --mix xuexi=0.05 (xuexi_clean.jsonl はコーパス全体の 5% 以下に間引き)"
  fi

  # -------------------------------------------------------------------------
  # Step 3/5  トークナイザ学習
  # -------------------------------------------------------------------------
  step "Step 3/5 トークナイザ学習 (Byte-level BPE, vocab 上限 $VOCAB_SIZE)"
  TOKENIZER="$OUT_DIR/tokenizer.json"
  if [[ -f "$TOKENIZER" ]]; then
    echo "[OK] 既存のトークナイザを使います: $TOKENIZER"
  else
    if [[ "$STATE" == "resume" ]]; then
      echo "[!] 途中再開のはずが $TOKENIZER がありません → 語彙が変わると再開できないので最初から学習します"
      STATE="fresh"
      BASE_DONE=0
      TRAIN_STEPS="$STEPS"
      STEPS_HINT=""
    fi
    echo "[情報] トークナイザを学習します: $TOKENIZER"
    run_cmd python scripts/train_tokenizer.py --data "$DATA_PARTS" --out "$TOKENIZER" --vocab-size "$VOCAB_SIZE"
  fi

  # -------------------------------------------------------------------------
  # Step 4/5  本格学習
  # -------------------------------------------------------------------------
  step "Step 4/5 本格学習 (preset=$PRESET, ${TRAIN_STEPS} steps)"
  echo "  出力先      : $OUT_DIR"
  echo "  データ      : $DATA_PARTS"
  echo "  tokenizer   : $TOKENIZER"
  echo "  steps       : $TRAIN_STEPS  (目標 STEPS=$STEPS)"
  echo "  seq_len     : $SEQ_LEN"
  echo "  micro_batch : $MICRO_BATCH"
  echo "  save_every  : $SAVE_EVERY"

  if [[ "$STATE" == "retrain" ]]; then
    echo "[情報] --retrain: 既存の重みは使わず最初から学習します（$OUT_DIR は上書きされます）"
  elif [[ "$STATE" == "resume" ]]; then
    if [[ "$TRAIN_STATUS" == "completed" ]]; then
      echo "[情報] 完了済みの重みから続きを学習します (--resume $OUT_DIR): ${STEPS_HINT:-残り ${TRAIN_STEPS} steps}"
    else
      echo "[情報] 途中チェックポイントから再開します (--resume $OUT_DIR): ${STEPS_HINT:-済み ${BASE_DONE} steps → 残り ${TRAIN_STEPS} steps}"
    fi
  else
    echo "[情報] 最初から学習します (済み 0 steps / 目標 ${STEPS} steps)"
  fi

  if [[ $DRY_RUN -eq 0 ]]; then
    # 次回の「完了済み / 途中再開」判定用に、今回のベースと計画を記録 (outputs/ は .gitignore 済み)
    write_state "$BASE_DONE" "$TRAIN_STEPS"
  else
    echo "  (dry-run: $OUT_DIR/$STATE_BASENAME に base_steps=$BASE_DONE, plan_steps=$TRAIN_STEPS を記録予定)"
  fi

  TRAIN_ARGS=(python scripts/train.py
    --data "$DATA_PARTS"
    --tokenizer "$TOKENIZER"
    --out "$OUT_DIR"
    --preset "$PRESET"
    --vocab-size auto
    --steps "$TRAIN_STEPS"
    --seq-len "$SEQ_LEN"
    --micro-batch "$MICRO_BATCH"
    --save-every "$SAVE_EVERY"
    --lr 8e-4
    --lr-schedule wsd
    --lr-schedule-unit tokens
    --z-loss 1e-4
    --boundary-mask auto
    --curriculum auto
    --repetition-aware on
    --save-state on
    --sft-prompt-weight 0.2
    --unlikelihood-weight 0.05
    --unlikelihood-start-frac 0.6
    ${MIX_ARGS[@]+"${MIX_ARGS[@]}"})
  if [[ "$STATE" == "resume" ]]; then
    TRAIN_ARGS+=(--resume "$OUT_DIR")
  fi
  run_cmd "${TRAIN_ARGS[@]}"

  if [[ $DRY_RUN -eq 1 ]]; then
    echo "  (dry-run: 学習完了後、$OUT_DIR の重みで対話 CLI へ進みます)"
  fi
fi

# ===========================================================================
# Step 5/5  対話 CLI を開く
# ===========================================================================
step "Step 5/5 対話 CLI を起動"
if [[ $DRY_RUN -eq 1 ]]; then
  print_cmd python scripts/chat.py --bundle "$OUT_DIR"
  echo ""
  echo "===== dry-run 完了（何も変更していません） ====="
  exit 0
fi

CURRENT_STEP="Step 5/5 対話 CLI ($OUT_DIR)"
if [[ ! -f "$OUT_DIR/config.json" || ! -f "$OUT_DIR/tokenizer.json" ]]; then
  echo "[エラー] $OUT_DIR にバンドルが揃っていません (config.json / tokenizer.json がありません)" >&2
  exit 1
fi
if ! weights_exist; then
  echo "[エラー] $OUT_DIR に重みがありません (model.safetensors / pytorch_model.bin がありません)" >&2
  exit 1
fi
echo "対話 CLI を開きます: python scripts/chat.py --bundle $OUT_DIR  (終了は /quit)"
exec python scripts/chat.py --bundle "$OUT_DIR"
