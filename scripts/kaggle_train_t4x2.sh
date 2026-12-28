#!/usr/bin/env bash
# =============================================================================
# 孤雲LLM (Goun-AI) — Kaggle T4×2 節約 DDP 学習スクリプト
#
#   v6.1: 10分プリセット (--ten-min / TEN_MIN=1) を追加。前処理 (コーパス/SFT/トークナイザ) は、
#   別枠で、学習ループだけを TIME_LIMIT=600 秒に収める設計です。
#     STEPS=0 (予定ステップなし・経過時間割合 elapsed/time_limit を唯一の進捗基準にし、
#               時間の 100% を LR/WSD/SFT/EMA/MTP のスケジュールに使い切る)
#     SEQ_LEN=256 固定 / PROGRESSIVE_SEQLEN=off (seq64 区間の tok/s 低下を回避)
#     LR=1.2e-3 / WSD_DECAY_FRAC=0.35 / WARMUP_FRAC=0.02 / MTP_WEIGHT_END=0.02
#     EMA_DECAY=0.985 / EMA_EVERY=4 / EMA_START_FRAC=0.70 / MICRO_BATCH=32 (T4 15GB の安全上限)
#     SELECTIVE_LOSS_ALPHA=0.2 / DIFFICULTY_SAMPLING=auto / DATA_PREFETCH=auto
#     SFT は知識解説・自然日本語対話・実用コード説明に寄せたソースと比率を使用
#
#   キャッシュ (--cache-dir / CACHE_DIR): 前処理結果 (corpus / sft / tokenizer) を Kaggle Dataset に
#   置いておくと自動検出してスキップします。
#     レイアウト: <cache>/corpus/manifest.json, <cache>/sft/sft.jsonl, <cache>/tokenizer.json
#     作成手順: 1 回目の実行で --save-cache /tmp/goun-cache を付ける → /kaggle/working に
#       コピーされる → Kaggle の「New Dataset」でアップロード → 次の実行で
#       --cache-dir /kaggle/input/<dataset名> (または /kaggle/input/goun-cache に置くと自動検出)
#     自動検出パス: /kaggle/input/goun-cache, /kaggle/input/goun-ai-cache,
#       /kaggle/input/datasets/*/goun-cache
#
#   Kaggle の無料枠を使いすぎないよう、既定で安全・短時間に区切ります (v5 既定):
#     PROFILE=starter / PRESET=0.1b (12層: SSM 9・Attn 3, d=512, 12+1 experts top-2, ff=192, vocab 16,384 → ~74M/active ~39M)
#     STEPS=6000 / TIME_LIMIT=2400 (40 分で安全停止＆保存。環境変数で上書き可)
#     FINAL_SAVE_DTYPE=float16 (重みのみの最終保存は軽量)
#     VOCAB_SIZE=16384 (v2: 語彙縮小で lm_head/embedding を軽く・学習を速く)
#     MICRO_BATCH=32 / GRAD_ACCUM=1 (VRAM 15GB を活かす。OOM 時は 24 → 16 へ自動降格してリトライ)
#     LR=8e-4 (v5 既定 max_lr, ADAMW) / LR_SCHEDULE=wsd / LR_SCHEDULE_UNIT=tokens (累計トークン基準)
#     XUEXI_MAX_RATIO=0.0 (v5: Gemini 口調汚染を排除。opt-in で 0.01 などに)
#     OPTIMIZER=adamw (adamw | muon: Muon は 2D 隠れ層重みに Newton-Schulz 直交化 + 他は AdamW)
#     BETA2=0.95 / Z_LOSS=1e-4 / EMA=1 (ema-decay 0.995, 終盤の重み平均 → v5 ⑦ では raw と固定 eval 比較して良い方を採用)
#     FINAL_MIX=oasst_ja,wiki_ja (SFT 無効時のラスト 15% 対話・知識ブースト)
#     SFT_ENABLE=1 / SFT_DATA=data/sft/sft.jsonl / SFT_FRAC=0.15 / SFT_RATIO=0.7
#       (v4: prepare_sft.py で日本語＋英語のクリーン指示→回答を作り、ラスト 15% を SFT フェーズで仕上げる)
#     v5: BOUNDARY_MASK=auto (⑥文書境界マスク) / SFT_PROMPT_WEIGHT=0.2 (③回答重み付け) /
#         UNLIKELIHOOD_WEIGHT=0.05 (⑤反復抑制, 後半 60% から) / CURRICULUM=auto (①ステージ進行) /
#         REPETITION_AWARE=on (⑧均等シャッフル抽出) / SAVE_STATE=on (⑨training_state.pt で完全 Resume)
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
#     5.5) 固定評価スイート (scripts/eval_suite.py → eval/fixed_eval_suite.json, JSON 保存)
#     6) 最後に tar.gz 作成コマンド＋ダウンロード／配布の案内を表示
#
#   使い方:
#     ./scripts/kaggle_train_t4x2.sh
#     ./scripts/kaggle_train_t4x2.sh --ten-min                      # 10分プリセット
#     ./scripts/kaggle_train_t4x2.sh --ten-min --cache-dir /kaggle/input/goun-cache
#     ./scripts/kaggle_train_t4x2.sh --ten-min --save-cache /tmp/goun-cache   # キャッシュ作成
#     ./scripts/kaggle_train_t4x2.sh --profile standard --steps 3000 --time-limit 1800
#     ./scripts/kaggle_train_t4x2.sh --help
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

# ---------------------------------------------------------------------------
# 既定値（環境変数で上書き可。コマンドライン引数が最優先）
# ---------------------------------------------------------------------------
# どの変数が環境変数 / CLI で明示指定されたかを追跡 (10分プリセットは未指定項目だけ上書き)
SET_KEYS=" "
mark_set() { SET_KEYS="$SET_KEYS$1 "; }
is_set() { [[ "$SET_KEYS" == *" $1 "* ]]; }
for _k in PROFILE PRESET MODEL_SIZE STEPS TIME_LIMIT FINAL_SAVE_DTYPE VOCAB_SIZE MICRO_BATCH GRAD_ACCUM SEQ_LEN SAVE_EVERY; do
  [[ -n "${!_k+x}" ]] && mark_set "$_k"
done
for _k in LR LR_SCHEDULE WSD_DECAY_FRAC WARMUP_FRAC EMA_DECAY EMA_EVERY EMA_START_FRAC MTP_WEIGHT_END PROGRESSIVE_SEQLEN SELECTIVE_LOSS_ALPHA DIFFICULTY_SAMPLING SFT_FRAC SFT_RATIO SFT_MAX_PER_SOURCE SFT_SOURCES CORPUS_WEIGHTS COMPILE; do
  [[ -n "${!_k+x}" ]] && mark_set "$_k"
done
for _k in DYNAMIC_BATCH DYNAMIC_BATCH_FIRST DYNAMIC_BATCH_SWITCH_FRAC ROUTER_BIAS_SCHEDULE ROUTER_BIAS_START_MULT ROUTER_BIAS_END_MULT MTP_STEPS EVAL_FILE SAVE_EVAL_WINDOWS INCLUDE_V7_DENSE; do
  [[ -n "${!_k+x}" ]] && mark_set "$_k"
done
for _k in TWENTY_MIN GRAD_CHECKPOINT OPTIMIZER_BITS SFT_FINAL_FRAC SFT_DENSE_RATIO SFT_DENSE_DATA SFT_DENSE_ABSTENTION_CAP V8_DENSE_WEIGHT INCLUDE_V8_DENSE INCLUDE_V10_DENSE V10_DENSE_WEIGHT EVAL_RUNTIME_TOOLS MAX_SYNTHETIC_PER_SOURCE CORPUS_WEIGHTS_PROFILE; do
  [[ -n "${!_k+x}" ]] && mark_set "$_k"
done
for _k in FAST_ARCH FFN_ARCH DENSE_FF ATTN_WINDOW CE_FP16 MTP_CE_EVERY MTP_SKIP_WEIGHT FINITE_CHECK_EVERY DIFFICULTY_UPDATE_EVERY DDP_BUCKET_CAP_MB; do
  [[ -n "${!_k+x}" ]] && mark_set "$_k"
done

PROFILE="${PROFILE:-starter}"
PRESET="${PRESET:-0.1b}"
MODEL_SIZE="${MODEL_SIZE:-}"
STEPS="${STEPS:-6000}"
TIME_LIMIT="${TIME_LIMIT:-2400}"
FINAL_SAVE_DTYPE="${FINAL_SAVE_DTYPE:-float16}"
VOCAB_SIZE="${VOCAB_SIZE:-16384}"
MICRO_BATCH="${MICRO_BATCH:-32}"
GRAD_ACCUM="${GRAD_ACCUM:-1}"
SEQ_LEN="${SEQ_LEN:-256}"
SAVE_EVERY="${SAVE_EVERY:-200}"
XUEXI_MAX_RATIO="${XUEXI_MAX_RATIO:-0.0}"
LR="${LR:-8e-4}"
LR_SCHEDULE="${LR_SCHEDULE:-wsd}"
LR_SCHEDULE_UNIT="${LR_SCHEDULE_UNIT:-tokens}"
OPTIMIZER="${OPTIMIZER:-adamw}"
BETA2="${BETA2:-0.95}"
Z_LOSS="${Z_LOSS:-1e-4}"
EMA="${EMA:-1}"
EMA_DECAY="${EMA_DECAY:-0.995}"
EMA_START_FRAC="${EMA_START_FRAC:-0.85}"
BOUNDARY_MASK="${BOUNDARY_MASK:-auto}"
SFT_PROMPT_WEIGHT="${SFT_PROMPT_WEIGHT:-0.2}"
SFT_RESPONSE_WEIGHT="${SFT_RESPONSE_WEIGHT:-1.0}"
UNLIKELIHOOD_WEIGHT="${UNLIKELIHOOD_WEIGHT:-0.05}"
UNLIKELIHOOD_START_FRAC="${UNLIKELIHOOD_START_FRAC:-0.6}"
CURRICULUM="${CURRICULUM:-auto}"
REPETITION_AWARE="${REPETITION_AWARE:-on}"
SAVE_STATE="${SAVE_STATE:-on}"
OOM_FALLBACK="${OOM_FALLBACK:-1}"
EVAL_SUITE="${EVAL_SUITE:-1}"
FINAL_MIX="${FINAL_MIX:-oasst_ja,wiki_ja}"
FINAL_MIX_FRAC="${FINAL_MIX_FRAC:-0.15}"
FINAL_MIX_RATIO="${FINAL_MIX_RATIO:-0.5}"
SFT_ENABLE="${SFT_ENABLE:-1}"
SFT_DATA="${SFT_DATA:-data/sft/sft.jsonl}"
SFT_FRAC="${SFT_FRAC:-0.15}"
SFT_RATIO="${SFT_RATIO:-0.7}"
SFT_MAX_PER_SOURCE="${SFT_MAX_PER_SOURCE:-12000}"
MAX_SYNTHETIC_PER_SOURCE="${MAX_SYNTHETIC_PER_SOURCE:-0}"
SFT_SOURCES="${SFT_SOURCES:-}"
INCLUDE_PRACTICAL="${INCLUDE_PRACTICAL:-1}"
CORPUS_WEIGHTS="${CORPUS_WEIGHTS:-}"
CORPUS_WEIGHTS_PROFILE="${CORPUS_WEIGHTS_PROFILE:-}"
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
# ---- v6 ----
TEN_MIN="${TEN_MIN:-0}"
CACHE_DIR="${CACHE_DIR:-}"
SAVE_CACHE_DIR="${SAVE_CACHE_DIR:-}"
WARMUP_FRAC="${WARMUP_FRAC:-}"
WSD_DECAY_FRAC="${WSD_DECAY_FRAC:-0.2}"
EMA_EVERY="${EMA_EVERY:-}"
MTP_WEIGHT_END="${MTP_WEIGHT_END:-}"
PROGRESSIVE_SEQLEN="${PROGRESSIVE_SEQLEN:-}"
SELECTIVE_LOSS_ALPHA="${SELECTIVE_LOSS_ALPHA:-}"
DIFFICULTY_SAMPLING="${DIFFICULTY_SAMPLING:-}"
DIFFICULTY_GAMMA="${DIFFICULTY_GAMMA:-0.5}"
DATA_PREFETCH="${DATA_PREFETCH:-auto}"
COMPILE="${COMPILE:-off}"
MOE_MICRO_LORA="${MOE_MICRO_LORA:-0}"
MOE_MICRO_LORA_EXPERTS="${MOE_MICRO_LORA_EXPERTS:-}"
MOE_MICRO_LORA_RANK="${MOE_MICRO_LORA_RANK:-}"
MOE_SPLIT_HEADS="${MOE_SPLIT_HEADS:-}"
MOE_DYNAMIC_TOPK="${MOE_DYNAMIC_TOPK:-0}"
MOE_SHARED_BANK_SIZE="${MOE_SHARED_BANK_SIZE:-}"
MOE_ROUTER_MOMENTUM="${MOE_ROUTER_MOMENTUM:-}"
EVAL_SUITE_FILE="${EVAL_SUITE_FILE:-}"
OUT_DIR="${OUT_DIR:-}"
NPROC="${NPROC:-auto}"
# ---- v7 ----
DYNAMIC_BATCH="${DYNAMIC_BATCH:-0}"
DYNAMIC_BATCH_FIRST="${DYNAMIC_BATCH_FIRST:-16}"
DYNAMIC_BATCH_SWITCH_FRAC="${DYNAMIC_BATCH_SWITCH_FRAC:-0.25}"
ROUTER_BIAS_SCHEDULE="${ROUTER_BIAS_SCHEDULE:-off}"
ROUTER_BIAS_START_MULT="${ROUTER_BIAS_START_MULT:-2.5}"
ROUTER_BIAS_END_MULT="${ROUTER_BIAS_END_MULT:-0.35}"
MTP_STEPS="${MTP_STEPS:-}"
DATASET_CACHE_DIR="${DATASET_CACHE_DIR:-}"
EXPORT_CACHE_DIR="${EXPORT_CACHE_DIR:-}"
CACHE_LINK=0
EVAL_FILE="${EVAL_FILE:-}"
SAVE_EVAL_WINDOWS="${SAVE_EVAL_WINDOWS:-}"
INCLUDE_V7_DENSE="${INCLUDE_V7_DENSE:-1}"
# ---- v8 (0.25b / 0.5b / 2 段仕上げ SFT / 省メモリ最適化) ----
TWENTY_MIN="${TWENTY_MIN:-0}"
GRAD_CHECKPOINT="${GRAD_CHECKPOINT:-0}"
OPTIMIZER_BITS="${OPTIMIZER_BITS:-32}"
SFT_FINAL_FRAC="${SFT_FINAL_FRAC:-0}"
SFT_DENSE_RATIO="${SFT_DENSE_RATIO:-0.8}"
SFT_DENSE_DATA="${SFT_DENSE_DATA:-}"
SFT_DENSE_ABSTENTION_CAP="${SFT_DENSE_ABSTENTION_CAP:-0.04}"
V8_DENSE_WEIGHT="${V8_DENSE_WEIGHT:-1.0}"
INCLUDE_V8_DENSE="${INCLUDE_V8_DENSE:-1}"
V10_DENSE_WEIGHT="${V10_DENSE_WEIGHT:-1.0}"
INCLUDE_V10_DENSE="${INCLUDE_V10_DENSE:-1}"
EVAL_RUNTIME_TOOLS="${EVAL_RUNTIME_TOOLS:-0}"
# ---- v9 (極限高速化パック) ----
FAST_ARCH="${FAST_ARCH:-off}"
FFN_ARCH="${FFN_ARCH:-}"
DENSE_FF="${DENSE_FF:-}"
ATTN_WINDOW="${ATTN_WINDOW:-}"
CE_FP16="${CE_FP16:-0}"
MTP_CE_EVERY="${MTP_CE_EVERY:-}"
MTP_SKIP_WEIGHT="${MTP_SKIP_WEIGHT:-}"
FINITE_CHECK_EVERY="${FINITE_CHECK_EVERY:-}"
DIFFICULTY_UPDATE_EVERY="${DIFFICULTY_UPDATE_EVERY:-}"
DDP_BUCKET_CAP_MB="${DDP_BUCKET_CAP_MB:-}"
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
  PRESET=0.1b           モデル規模プリセット (v5 既定 0.1b。0.05b も利用可)
  STEPS=6000            この実行での最大 step 数（0 で予定ステップなし: TIME_LIMIT まで経過時間割合だけで進捗）
  TIME_LIMIT=2400       学習ループの壁時計上限 秒（既定 40 分。到達したら安全停止して保存）
  FINAL_SAVE_DTYPE=float16  保存時の重み dtype
  VOCAB_SIZE=16384      トークナイザ語彙サイズ上限
  MICRO_BATCH=32        1 回の forward のバッチ（OOM 時は 24 → 16 へ自動降格してリトライ）
  GRAD_ACCUM=1          勾配蓄積数（実効バッチ = micro-batch × grad-accum × GPU 枚数）
  SEQ_LEN=256           系列長
  SAVE_EVERY=200        N step ごとにチェックポイント保存
  XUEXI_MAX_RATIO=0.0   xuexi_clean.jsonl の比率上限（v5 既定 0.0 = 不使用で Gemini 口調汚染を排除。opt-in 例 0.01）
  LR=8e-4               v5 既定 max_lr (ADAMW)
  LR_SCHEDULE=wsd       cosine | wsd (warmup-stable-decay, time-limit 残り 20% で decay)
  LR_SCHEDULE_UNIT=tokens  tokens (v5 ⑨ 累計トークン基準) | steps
  OPTIMIZER=adamw       adamw | muon (Muon: 2D 隠れ層重みに直交化更新 + 他は AdamW)
  BETA2=0.95            AdamW beta2
  Z_LOSS=1e-4           z-loss 係数 (0 で無効)
  EMA=1                 1 なら終盤の重み平均 (EMA/SWA)。v5 ⑦ は raw と固定 eval 比較して良い方を保存
  FINAL_MIX=oasst_ja,wiki_ja  ラスト FINAL_MIX_FRAC で比重を上げるデータ (SFT 無効時。空で無効)
  SFT_ENABLE=1          1 なら prepare_sft.py で SFT データを生成してラスト SFT_FRAC を仕上げる
  SFT_DATA=data/sft/sft.jsonl  SFT データの出力先 (JSONL)
  SFT_FRAC=0.15         SFT フェーズの割合 (学習のラスト何割か)
  SFT_RATIO=0.7         SFT フェーズのバッチに占める SFT データの割合
  SFT_PROMPT_WEIGHT=0.2 v5 ③ SFT プロンプト部分の損失重み (回答は SFT_RESPONSE_WEIGHT=1.0)
  SFT_MAX_PER_SOURCE=12000  prepare_sft.py の 1 ソースあたり上限件数
  BOUNDARY_MASK=auto    v5 ⑥ 文書境界マスク auto|on|off
  UNLIKELIHOOD_WEIGHT=0.05 / UNLIKELIHOOD_START_FRAC=0.6  v5 ⑤ 反復抑制 (logits ベース)
  CURRICULUM=auto       v5 ① Adaptive Data Curriculum auto|off (DDP 全 rank 同期)
  REPETITION_AWARE=on   v5 ⑧ Repetition-Aware Sampling auto|on|off
  SAVE_STATE=on         v5 ⑨ training_state.pt (optimizer/scaler/EMA/tokens_seen) を保存して完全 Resume
  OOM_FALLBACK=1        CUDA OOM 時に micro-batch を 24 → 16 へ自動降格してリトライ
  EVAL_SUITE=1          学習後に scripts/eval_suite.py で固定 16 問評価を JSON 保存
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
  --preset <p>           モデル規模 (既定 0.1b)
  --steps <N>            この実行での最大 step 数 (既定 6000; 0 で時間主導・--time-limit 必須)
  --time-limit <sec>     壁時計上限 秒 (既定 2400 = 40 分; 0 で無制限)
  --final-save-dtype <d> float16 (既定) | bfloat16 | float32
  --vocab-size <N>       トークナイザ語彙サイズ上限 (既定 16384)
  --micro-batch <N>      マイクロバッチ (既定 32; OOM 時 24 → 16 へ自動フォールバック)
  --grad-accum <N>       勾配蓄積 (既定 1)
  --seq-len <N>          系列長 (既定 256)
  --save-every <N>       チェックポイント間隔 step (既定 200)
  --xuexi-ratio <r>      xuexi データの比率上限 (既定 0.0 = 不使用)
  --lr <v>               学習率 (既定 8e-4)
  --out <dir>            出力先 (既定 outputs/kouun-<preset>)
  --nproc <N>            torchrun のプロセス数 (既定 auto: T4×2 で 2)
  --optimizer <o>        最適化器 adamw | muon (既定 adamw)
  --lr-schedule <s>      学習率 cosine | wsd (既定 wsd)
  --lr-schedule-unit <u> tokens | steps (既定 tokens)
  --curriculum <c>       auto | off (既定 auto)
  --boundary-mask <b>    auto | on | off (既定 auto)
  --sft-prompt-weight <w>  SFT プロンプト部分の損失重み (既定 0.2)
  --unlikelihood-weight <w> 反復抑制係数 (既定 0.05)
  --repetition-aware <r> auto | on | off (既定 on)
  --save-state <s>       on | auto | off (既定 on)
  --ema / --no-ema       EMA/SWA の有効/無効 (既定 有効)
  --z-loss <v>           z-loss 係数 (既定 1e-4)
  --no-sft                SFT フェーズを無効化して final-mix を使う
  --sft-data <path>      SFT データの出力先 JSONL (既定 data/sft/sft.jsonl)
  --sft-frac <f>         SFT フェーズの割合 (既定 0.15)
  --sft-ratio <r>        SFT フェーズのバッチに占める SFT 割合 (既定 0.7)
  --sft-max-per-source <N>  prepare_sft.py の 1 ソースあたり上限件数 (既定 12000)
  --dry-run              実行予定のコマンドを表示するだけ（何も変更しない）
  -h, --help             このヘルプ

v6 オプション (--ten-min で一括設定可):
  --ten-min              10分プリセット: TIME_LIMIT=600, STEPS=0 (時間主導・予定ステップなし), SEQ_LEN=256 固定,
                         PROGRESSIVE_SEQLEN=off, LR=1.2e-3, warmup_frac=0.02, wsd_decay_frac=0.35,
                         ema_decay=0.985 / ema_every=4, mtp_weight_end=0.02,
                         selective_loss_alpha=0.2, difficulty_sampling=auto, MICRO_BATCH=32,
                         SFT/corpus 比率を知識解説・自然日本語対話・実用コード説明寄りに調整
  --cache-dir <dir>      前処理キャッシュのフォルダ。レイアウト:
                           <dir>/corpus/manifest.json, <dir>/sft/sft.jsonl, <dir>/tokenizer.json
                         未指定なら /kaggle/input/goun-cache 等を自動検出。あれば corpus/SFT/tokenizer をスキップ
  --save-cache <dir>     生成した corpus/SFT/tokenizer を <dir> にコピーして Kaggle Dataset 化を支援
  --warmup-frac <f>      総 progress の warmup 割合 (0=従来の warmup_steps)
  --wsd-decay-frac <f>   wsd の終盤 cooldown 割合 (既定 0.20, ten-min 0.35)
  --ema-every <N>        EMA を N step に 1 回更新 (ten-min 4)
  --mtp-weight-end <w>   MTP 損失重みの終端値 (ten-min 0.05)
  --progressive-seqlen <l>  SEQ_LEN を段階的に伸ばす (例 64,128,256)
  --selective-loss-alpha <a> 簡単な低損失トークンの重みを下げる Selective Loss
  --difficulty-sampling <auto|off>  オンライン難度ベース・サンプリング (per-block loss EMA、DDP 同期)
  --data-prefetch <auto|on|off>     非同期先読み (pinned memory / non_blocking)
  --compile <off|auto|on|default|reduce-overhead>  torch.compile (v9: DDP でも有効。失敗時は自動で eager へ fallback)
  --corpus-weights <spec>           prepare_corpus.py の --weights 上書き (例 wiki_ja=36,fineweb_ja=28,...)
  --sft-sources <list>              prepare_sft.py の --sources (ten-min は知識解説/自然日本語対話/実用コード説明寄り)
  --no-practical                    prepare_sft の実用合成 SFT (scripts/build_practical_sft.py) 統合を無効化
  --eval-suite-file <path>          評価スイート JSON (既定 eval/fixed_eval_suite_v6.json があればそれ)

v7 オプション (--ten-min で dynamic-batch と router-bias linear が既定 on):
  --dataset-cache <dir>   読み専用の前処理キャッシュ (corpus/sft/tokenizer/eval_windows.pt) から
                           数秒でリンク/コピーして前処理を丸ごとスキップ
  --export-cache-dir <dir> 前処理成果物 + 固定 eval 窓を <dir> に書き出して Kaggle Dataset 化
  --dynamic-batch         動的バッチ: 前半 (progress<0.55) micro_batch=16 → 後半 32 (更新回数を約 1.4〜1.8×)
  --dynamic-batch-first <N> / --dynamic-batch-switch-frac <f>  前半バッチ / 切替 progress
  --router-bias-schedule <linear|off>  aux-free router bias 更新率を序盤強め→終盤減衰
  --mtp-steps <N>         多段 MTP (1=従来, 2〜4)
  --eval-file <path>      固定 eval 窓 (.pt) を読み込んで 100% 同一バッチ比較
  --save-eval-windows <path>  評価用トークン窓を固定保存し、この実行からその窓で評価
  --no-v7-dense           prepare_sft の v7 超高密度合成 SFT 統合を無効化

v8 オプション (0.25b / 0.5b を MODEL_SIZE で指定すると推奨既定を自動設定):
  --model-size <p>        モデル規模を指定 (--preset の別名。例: 0.25b / 0.5b)
                          MODEL_SIZE=0.25b の環境変数でも可
  --twenty-min            20 分プリセット (TIME_LIMIT=1200, STEPS=0, 10分と同じ高密度設定)
  --grad-checkpoint       ブロック単位 gradient checkpointing (use_reentrant=False)。
                          v8.1: 0.25b は既定 OFF (再計算なしで高速)、OOM 時のみ自動 ON へ降格。0.5b は既定 ON
  --optimizer-bits <n>    AdamW 状態のビット数 32(既定) | 16(BF16) | 8(ブロック int8)。0.25b/0.5b 推奨 8
  --sft-final-frac <f>    2 段仕上げ SFT の最終フェーズ割合 (例 0.08)
  --sft-dense-ratio <r>   最終 SFT フェーズで高密度コア (priority) を使うバッチ割合 (既定 0.8)
  --sft-dense-data <p>    高密度コア専用 SFT データ (省略時は sft.jsonl から自動抽出)
  --sft-dense-abstention-cap <r>  v8.1: 最終 SFT 高密度コアの abstention 比率上限 (既定 0.04)
  --max-synthetic-per-source <N>  v8.1: 合成 SFT の上限 (既定 0 = 無制限。--max-per-source では打ち切らない)
  --corpus-weights-profile <p>    v8.1: prepare_corpus の weights-profile (default|v8|v8_1。0.25b 既定 v8_1)
  --router-bias-start-mult / --router-bias-end-mult <x>  router bias 更新率の始点/終点倍率
  --v8-dense-weight <w>   v8 高密度 SFT の priority 例のオーバーサンプリング倍率 (既定 1.0)
  --no-v8-dense           prepare_sft の v8 超高密度合成 SFT 統合を無効化
  --v10-dense-weight <w>  v10 高密度 SFT (位取り算数/基礎事実/HTML衛生) の priority 例倍率 (既定 1.0)
  --no-v10-dense          prepare_sft の v10 超高密度合成 SFT 統合を無効化
  ※ 0.25b 既定 (v8.1): micro_batch=12, seq_len=256, grad_checkpoint=OFF, optimizer-bits 8, LR 8e-4,
     dynamic-batch 8→12 (switch=0.25), router-bias linear (4.0→1.0), SFT_FINAL_FRAC=0.08,
     OOM 降格: mb12/gc0 → mb12/gc1 → mb6/gc1 → mb3/gc1 → mb2/gc1
  ※ 0.5b 既定: micro_batch=8, seq_len=512, grad-checkpoint, optimizer-bits 8, LR 6e-4,
     dynamic-batch 4→8 (switch=0.25), router-bias linear (4.0→1.0), SFT_FINAL_FRAC=0.08,
     OOM 降格: mb8/gc1 → mb4/gc1 → mb2/gc1

v9 オプション (極限高速化パック。--preset 0.1b_turbo で推奨既定を一括設定):
  --preset 0.1b_turbo     全 12 層 Attention + Dense SwiGLU (ff=576) の高速構成 (総 28.95M / active 28.95M)
  --fast-arch <off|turbo> 別プリセットに turbo 構成 (全層 Attention + Dense FFN) を強制適用
  --ffn-arch <moe|dense>  FFN 方式。dense=Dense SwiGLU (MoE dispatch なし)
  --dense-ff <N>          dense FFN の次元 (未指定は expert_ff*(1+top_k); 0.1b は 576)
  --attn-window <W>       Attention の sliding window (直近 W トークン。0=full causal)
  --ce-fp16               FP16/BF16 logits のまま log_softmax+CE (FP32 cast/logsumexp 廃止)
  --mtp-ce-every <N>      MTP CE を N step に 1 回だけ計算 (2=半周期化, 1=毎 step)
  --mtp-skip-weight <w>   MTP 損失重みが w 以下の step は MTP CE を省略 (例 0.02)
  --finite-check-every <N>  loss/grad 有限性チェック (.item 同期) を N step に 1 回 (GradScaler が skip 制御)
  --difficulty-update-every <N>  DifficultyBlockSampler 更新 (.cpu().tolist 同期) を N step にまとめて 1 回
  --ddp-bucket-cap-mb <MB>  DDP gradient bucket (既定 v9: 100MB)
  ※ 0.1b_turbo 既定: compile=default, ce-fp16, mtp-ce-every=2, finite-check-every=4, difficulty-update-every=8,
     ddp-bucket-cap-mb=100, SFT_FINAL_FRAC=0.04 (終盤 SFT 過学習を和らげる穏やかな値)

例:
  ./scripts/kaggle_train_t4x2.sh --preset 0.1b_turbo --ten-min --time-limit 120 --save-every 0 --no-eval-suite
  ./scripts/kaggle_train_t4x2.sh
  ./scripts/kaggle_train_t4x2.sh --ten-min
  ./scripts/kaggle_train_t4x2.sh --ten-min --cache-dir /kaggle/input/goun-cache
  ./scripts/kaggle_train_t4x2.sh --ten-min --save-cache /tmp/goun-cache   # キャッシュ作成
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
    --profile)          need_value "$1" "$#"; PROFILE="$2"; shift ; mark_set PROFILE ;;
    --profile=*)        PROFILE="${1#*=}" ; mark_set PROFILE ;;
    --preset)           need_value "$1" "$#"; PRESET="$2"; shift ; mark_set PRESET ;;
    --preset=*)         PRESET="${1#*=}" ; mark_set PRESET ;;
    --model-size)       need_value "$1" "$#"; MODEL_SIZE="$2"; PRESET="$2"; shift ; mark_set MODEL_SIZE ; mark_set PRESET ;;
    --model-size=*)     MODEL_SIZE="${1#*=}"; PRESET="$MODEL_SIZE" ; mark_set MODEL_SIZE ; mark_set PRESET ;;
    --steps)            need_value "$1" "$#"; STEPS="$2"; shift ; mark_set STEPS ;;
    --steps=*)          STEPS="${1#*=}" ; mark_set STEPS ;;
    --time-limit)       need_value "$1" "$#"; TIME_LIMIT="$2"; shift ; mark_set TIME_LIMIT ;;
    --time-limit=*)     TIME_LIMIT="${1#*=}" ; mark_set TIME_LIMIT ;;
    --final-save-dtype) need_value "$1" "$#"; FINAL_SAVE_DTYPE="$2"; shift ; mark_set FINAL_SAVE_DTYPE ;;
    --final-save-dtype=*) FINAL_SAVE_DTYPE="${1#*=}" ; mark_set FINAL_SAVE_DTYPE ;;
    --vocab-size)       need_value "$1" "$#"; VOCAB_SIZE="$2"; shift ; mark_set VOCAB_SIZE ;;
    --vocab-size=*)     VOCAB_SIZE="${1#*=}" ; mark_set VOCAB_SIZE ;;
    --micro-batch)      need_value "$1" "$#"; MICRO_BATCH="$2"; shift ; mark_set MICRO_BATCH ;;
    --micro-batch=*)    MICRO_BATCH="${1#*=}" ; mark_set MICRO_BATCH ;;
    --grad-accum)       need_value "$1" "$#"; GRAD_ACCUM="$2"; shift ; mark_set GRAD_ACCUM ;;
    --grad-accum=*)     GRAD_ACCUM="${1#*=}" ; mark_set GRAD_ACCUM ;;
    --seq-len)          need_value "$1" "$#"; SEQ_LEN="$2"; shift ; mark_set SEQ_LEN ;;
    --seq-len=*)        SEQ_LEN="${1#*=}" ; mark_set SEQ_LEN ;;
    --save-every)       need_value "$1" "$#"; SAVE_EVERY="$2"; shift ; mark_set SAVE_EVERY ;;
    --save-every=*)     SAVE_EVERY="${1#*=}" ; mark_set SAVE_EVERY ;;
    --xuexi-ratio)      need_value "$1" "$#"; XUEXI_MAX_RATIO="$2"; shift ;;
    --xuexi-ratio=*)    XUEXI_MAX_RATIO="${1#*=}" ;;
    --lr)               need_value "$1" "$#"; LR="$2"; shift ; mark_set LR ;;
    --lr=*)             LR="${1#*=}" ; mark_set LR ;;
    --lr-schedule-unit) need_value "$1" "$#"; LR_SCHEDULE_UNIT="$2"; shift ;;
    --lr-schedule-unit=*) LR_SCHEDULE_UNIT="${1#*=}" ;;
    --curriculum)       need_value "$1" "$#"; CURRICULUM="$2"; shift ;;
    --curriculum=*)     CURRICULUM="${1#*=}" ;;
    --boundary-mask)    need_value "$1" "$#"; BOUNDARY_MASK="$2"; shift ;;
    --boundary-mask=*)  BOUNDARY_MASK="${1#*=}" ;;
    --sft-prompt-weight) need_value "$1" "$#"; SFT_PROMPT_WEIGHT="$2"; shift ;;
    --sft-prompt-weight=*) SFT_PROMPT_WEIGHT="${1#*=}" ;;
    --unlikelihood-weight) need_value "$1" "$#"; UNLIKELIHOOD_WEIGHT="$2"; shift ;;
    --unlikelihood-weight=*) UNLIKELIHOOD_WEIGHT="${1#*=}" ;;
    --repetition-aware) need_value "$1" "$#"; REPETITION_AWARE="$2"; shift ;;
    --repetition-aware=*) REPETITION_AWARE="${1#*=}" ;;
    --save-state)       need_value "$1" "$#"; SAVE_STATE="$2"; shift ;;
    --save-state=*)     SAVE_STATE="${1#*=}" ;;
    --no-oom-fallback)  OOM_FALLBACK=0 ;;
    --no-eval-suite)    EVAL_SUITE=0 ;;
    --optimizer)        need_value "$1" "$#"; OPTIMIZER="$2"; shift ;;
    --optimizer=*)      OPTIMIZER="${1#*=}" ;;
    --lr-schedule)      need_value "$1" "$#"; LR_SCHEDULE="$2"; shift ; mark_set LR_SCHEDULE ;;
    --lr-schedule=*)    LR_SCHEDULE="${1#*=}" ; mark_set LR_SCHEDULE ;;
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
    --ten-min)          TEN_MIN=1 ;;
    --cache-dir)        need_value "$1" "$#"; CACHE_DIR="$2"; shift ;;
    --cache-dir=*)      CACHE_DIR="${1#*=}" ;;
    --save-cache)       need_value "$1" "$#"; SAVE_CACHE_DIR="$2"; shift ;;
    --save-cache=*)     SAVE_CACHE_DIR="${1#*=}" ;;
    --warmup-frac)      need_value "$1" "$#"; WARMUP_FRAC="$2"; mark_set WARMUP_FRAC; shift ;;
    --warmup-frac=*)    WARMUP_FRAC="${1#*=}"; mark_set WARMUP_FRAC ;;
    --wsd-decay-frac)   need_value "$1" "$#"; WSD_DECAY_FRAC="$2"; mark_set WSD_DECAY_FRAC; shift ;;
    --wsd-decay-frac=*) WSD_DECAY_FRAC="${1#*=}"; mark_set WSD_DECAY_FRAC ;;
    --ema-every)        need_value "$1" "$#"; EMA_EVERY="$2"; mark_set EMA_EVERY; shift ;;
    --ema-every=*)      EMA_EVERY="${1#*=}"; mark_set EMA_EVERY ;;
    --mtp-weight-end)   need_value "$1" "$#"; MTP_WEIGHT_END="$2"; mark_set MTP_WEIGHT_END; shift ;;
    --mtp-weight-end=*) MTP_WEIGHT_END="${1#*=}"; mark_set MTP_WEIGHT_END ;;
    --progressive-seqlen) need_value "$1" "$#"; PROGRESSIVE_SEQLEN="$2"; mark_set PROGRESSIVE_SEQLEN; shift ;;
    --progressive-seqlen=*) PROGRESSIVE_SEQLEN="${1#*=}"; mark_set PROGRESSIVE_SEQLEN ;;
    --selective-loss-alpha) need_value "$1" "$#"; SELECTIVE_LOSS_ALPHA="$2"; mark_set SELECTIVE_LOSS_ALPHA; shift ;;
    --selective-loss-alpha=*) SELECTIVE_LOSS_ALPHA="${1#*=}"; mark_set SELECTIVE_LOSS_ALPHA ;;
    --difficulty-sampling) need_value "$1" "$#"; DIFFICULTY_SAMPLING="$2"; mark_set DIFFICULTY_SAMPLING; shift ;;
    --difficulty-sampling=*) DIFFICULTY_SAMPLING="${1#*=}"; mark_set DIFFICULTY_SAMPLING ;;
    --data-prefetch)    need_value "$1" "$#"; DATA_PREFETCH="$2"; shift ;;
    --data-prefetch=*)  DATA_PREFETCH="${1#*=}" ;;
    --compile)          need_value "$1" "$#"; COMPILE="$2"; mark_set COMPILE; shift ;;
    --compile=*)        COMPILE="${1#*=}"; mark_set COMPILE ;;
    --corpus-weights)   need_value "$1" "$#"; CORPUS_WEIGHTS="$2"; mark_set CORPUS_WEIGHTS; shift ;;
    --corpus-weights=*) CORPUS_WEIGHTS="${1#*=}"; mark_set CORPUS_WEIGHTS ;;
    --sft-sources)      need_value "$1" "$#"; SFT_SOURCES="$2"; mark_set SFT_SOURCES; shift ;;
    --sft-sources=*)    SFT_SOURCES="${1#*=}"; mark_set SFT_SOURCES ;;
    --sft-max-per-source) need_value "$1" "$#"; SFT_MAX_PER_SOURCE="$2"; mark_set SFT_MAX_PER_SOURCE; shift ;;
    --sft-max-per-source=*) SFT_MAX_PER_SOURCE="${1#*=}"; mark_set SFT_MAX_PER_SOURCE ;;
    --include-practical) INCLUDE_PRACTICAL=1 ;;
    --no-practical)     INCLUDE_PRACTICAL=0 ;;
    --eval-suite-file)  need_value "$1" "$#"; EVAL_SUITE_FILE="$2"; shift ;;
    --eval-suite-file=*) EVAL_SUITE_FILE="${1#*=}" ;;
    --dataset-cache)    need_value "$1" "$#"; DATASET_CACHE_DIR="$2"; CACHE_DIR="$2"; CACHE_LINK=1; shift ;;
    --dataset-cache=*)  DATASET_CACHE_DIR="${1#*=}"; CACHE_DIR="$DATASET_CACHE_DIR"; CACHE_LINK=1 ;;
    --export-cache-dir) need_value "$1" "$#"; EXPORT_CACHE_DIR="$2"; SAVE_CACHE_DIR="$2"; shift ;;
    --export-cache-dir=*) EXPORT_CACHE_DIR="${1#*=}"; SAVE_CACHE_DIR="$EXPORT_CACHE_DIR" ;;
    --dynamic-batch)    DYNAMIC_BATCH=1 ; mark_set DYNAMIC_BATCH ;;
    --no-dynamic-batch) DYNAMIC_BATCH=0 ; mark_set DYNAMIC_BATCH ;;
    --dynamic-batch-first) need_value "$1" "$#"; DYNAMIC_BATCH_FIRST="$2"; mark_set DYNAMIC_BATCH_FIRST; shift ;;
    --dynamic-batch-first=*) DYNAMIC_BATCH_FIRST="${1#*=}"; mark_set DYNAMIC_BATCH_FIRST ;;
    --dynamic-batch-switch-frac) need_value "$1" "$#"; DYNAMIC_BATCH_SWITCH_FRAC="$2"; mark_set DYNAMIC_BATCH_SWITCH_FRAC; shift ;;
    --dynamic-batch-switch-frac=*) DYNAMIC_BATCH_SWITCH_FRAC="${1#*=}"; mark_set DYNAMIC_BATCH_SWITCH_FRAC ;;
    --router-bias-schedule) need_value "$1" "$#"; ROUTER_BIAS_SCHEDULE="$2"; mark_set ROUTER_BIAS_SCHEDULE; shift ;;
    --router-bias-schedule=*) ROUTER_BIAS_SCHEDULE="${1#*=}"; mark_set ROUTER_BIAS_SCHEDULE ;;
    --router-bias-start-mult) need_value "$1" "$#"; ROUTER_BIAS_START_MULT="$2"; mark_set ROUTER_BIAS_START_MULT; shift ;;
    --router-bias-start-mult=*) ROUTER_BIAS_START_MULT="${1#*=}"; mark_set ROUTER_BIAS_START_MULT ;;
    --router-bias-end-mult) need_value "$1" "$#"; ROUTER_BIAS_END_MULT="$2"; mark_set ROUTER_BIAS_END_MULT; shift ;;
    --router-bias-end-mult=*) ROUTER_BIAS_END_MULT="${1#*=}"; mark_set ROUTER_BIAS_END_MULT ;;
    --corpus-weights-profile) need_value "$1" "$#"; CORPUS_WEIGHTS_PROFILE="$2"; mark_set CORPUS_WEIGHTS_PROFILE; shift ;;
    --corpus-weights-profile=*) CORPUS_WEIGHTS_PROFILE="${1#*=}"; mark_set CORPUS_WEIGHTS_PROFILE ;;
    --max-synthetic-per-source) need_value "$1" "$#"; MAX_SYNTHETIC_PER_SOURCE="$2"; mark_set MAX_SYNTHETIC_PER_SOURCE; shift ;;
    --max-synthetic-per-source=*) MAX_SYNTHETIC_PER_SOURCE="${1#*=}"; mark_set MAX_SYNTHETIC_PER_SOURCE ;;
    --mtp-steps)        need_value "$1" "$#"; MTP_STEPS="$2"; shift ;;
    --mtp-steps=*)      MTP_STEPS="${1#*=}" ;;
    --eval-file)        need_value "$1" "$#"; EVAL_FILE="$2"; shift ;;
    --eval-file=*)      EVAL_FILE="${1#*=}" ;;
    --save-eval-windows) need_value "$1" "$#"; SAVE_EVAL_WINDOWS="$2"; shift ;;
    --save-eval-windows=*) SAVE_EVAL_WINDOWS="${1#*=}" ;;
    --no-v7-dense)      INCLUDE_V7_DENSE=0 ;;
    --include-v7-dense) INCLUDE_V7_DENSE=1 ;;
    --no-v8-dense)      INCLUDE_V8_DENSE=0 ; mark_set INCLUDE_V8_DENSE ;;
    --include-v8-dense) INCLUDE_V8_DENSE=1 ; mark_set INCLUDE_V8_DENSE ;;
    --v8-dense-weight)  need_value "$1" "$#"; V8_DENSE_WEIGHT="$2"; mark_set V8_DENSE_WEIGHT; shift ;;
    --v8-dense-weight=*) V8_DENSE_WEIGHT="${1#*=}"; mark_set V8_DENSE_WEIGHT ;;
    --no-v10-dense)     INCLUDE_V10_DENSE=0 ; mark_set INCLUDE_V10_DENSE ;;
    --include-v10-dense) INCLUDE_V10_DENSE=1 ; mark_set INCLUDE_V10_DENSE ;;
    --v10-dense-weight) need_value "$1" "$#"; V10_DENSE_WEIGHT="$2"; mark_set V10_DENSE_WEIGHT; shift ;;
    --v10-dense-weight=*) V10_DENSE_WEIGHT="${1#*=}"; mark_set V10_DENSE_WEIGHT ;;
    --runtime-tools-eval) EVAL_RUNTIME_TOOLS=1 ; mark_set EVAL_RUNTIME_TOOLS ;;
    --grad-checkpoint)  GRAD_CHECKPOINT=1 ; mark_set GRAD_CHECKPOINT ;;
    --no-grad-checkpoint) GRAD_CHECKPOINT=0 ; mark_set GRAD_CHECKPOINT ;;
    --optimizer-bits)   need_value "$1" "$#"; OPTIMIZER_BITS="$2"; mark_set OPTIMIZER_BITS; shift ;;
    --optimizer-bits=*) OPTIMIZER_BITS="${1#*=}"; mark_set OPTIMIZER_BITS ;;
    --sft-final-frac)   need_value "$1" "$#"; SFT_FINAL_FRAC="$2"; mark_set SFT_FINAL_FRAC; shift ;;
    --sft-final-frac=*) SFT_FINAL_FRAC="${1#*=}"; mark_set SFT_FINAL_FRAC ;;
    --sft-dense-ratio)  need_value "$1" "$#"; SFT_DENSE_RATIO="$2"; mark_set SFT_DENSE_RATIO; shift ;;
    --sft-dense-ratio=*) SFT_DENSE_RATIO="${1#*=}"; mark_set SFT_DENSE_RATIO ;;
    --sft-dense-data)   need_value "$1" "$#"; SFT_DENSE_DATA="$2"; shift ;;
    --sft-dense-data=*) SFT_DENSE_DATA="${1#*=}" ;;
    --sft-dense-abstention-cap) need_value "$1" "$#"; SFT_DENSE_ABSTENTION_CAP="$2"; mark_set SFT_DENSE_ABSTENTION_CAP; shift ;;
    --sft-dense-abstention-cap=*) SFT_DENSE_ABSTENTION_CAP="${1#*=}"; mark_set SFT_DENSE_ABSTENTION_CAP ;;
    --twenty-min)       TWENTY_MIN=1 ;;
    --fast-arch)        need_value "$1" "$#"; FAST_ARCH="$2"; mark_set FAST_ARCH; shift ;;
    --fast-arch=*)      FAST_ARCH="${1#*=}"; mark_set FAST_ARCH ;;
    --ffn-arch)         need_value "$1" "$#"; FFN_ARCH="$2"; mark_set FFN_ARCH; shift ;;
    --ffn-arch=*)       FFN_ARCH="${1#*=}"; mark_set FFN_ARCH ;;
    --dense-ff)         need_value "$1" "$#"; DENSE_FF="$2"; mark_set DENSE_FF; shift ;;
    --dense-ff=*)       DENSE_FF="${1#*=}"; mark_set DENSE_FF ;;
    --attn-window)      need_value "$1" "$#"; ATTN_WINDOW="$2"; mark_set ATTN_WINDOW; shift ;;
    --attn-window=*)    ATTN_WINDOW="${1#*=}"; mark_set ATTN_WINDOW ;;
    --ce-fp16)          CE_FP16=1 ; mark_set CE_FP16 ;;
    --no-ce-fp16)       CE_FP16=0 ; mark_set CE_FP16 ;;
    --mtp-ce-every)     need_value "$1" "$#"; MTP_CE_EVERY="$2"; mark_set MTP_CE_EVERY; shift ;;
    --mtp-ce-every=*)   MTP_CE_EVERY="${1#*=}"; mark_set MTP_CE_EVERY ;;
    --mtp-skip-weight)  need_value "$1" "$#"; MTP_SKIP_WEIGHT="$2"; mark_set MTP_SKIP_WEIGHT; shift ;;
    --mtp-skip-weight=*) MTP_SKIP_WEIGHT="${1#*=}"; mark_set MTP_SKIP_WEIGHT ;;
    --finite-check-every) need_value "$1" "$#"; FINITE_CHECK_EVERY="$2"; mark_set FINITE_CHECK_EVERY; shift ;;
    --finite-check-every=*) FINITE_CHECK_EVERY="${1#*=}"; mark_set FINITE_CHECK_EVERY ;;
    --difficulty-update-every) need_value "$1" "$#"; DIFFICULTY_UPDATE_EVERY="$2"; mark_set DIFFICULTY_UPDATE_EVERY; shift ;;
    --difficulty-update-every=*) DIFFICULTY_UPDATE_EVERY="${1#*=}"; mark_set DIFFICULTY_UPDATE_EVERY ;;
    --ddp-bucket-cap-mb) need_value "$1" "$#"; DDP_BUCKET_CAP_MB="$2"; mark_set DDP_BUCKET_CAP_MB; shift ;;
    --ddp-bucket-cap-mb=*) DDP_BUCKET_CAP_MB="${1#*=}"; mark_set DDP_BUCKET_CAP_MB ;;
    --dry-run)          DRY_RUN=1 ;;
    *) die "未知のオプション: $1" ;;
  esac
  shift
done

# 値の検証
# v8: MODEL_SIZE=0.25b などの環境変数を PRESET に反映 (--preset 明示が優先)
if [[ -n "$MODEL_SIZE" ]] && ! is_set PRESET; then PRESET="$MODEL_SIZE"; fi
case "$OPTIMIZER_BITS" in 32|16|8) ;; *) die "未知の --optimizer-bits: $OPTIMIZER_BITS (32|16|8)" ;; esac
case "$PROFILE" in starter|standard|large) ;; *) die "未知の profile: $PROFILE (starter|standard|large)" ;; esac
case "$FINAL_SAVE_DTYPE" in float16|bfloat16|float32) ;; *) die "未知の --final-save-dtype: $FINAL_SAVE_DTYPE (float16|bfloat16|float32)" ;; esac
case "$OPTIMIZER" in adamw|muon) ;; *) die "未知の --optimizer: $OPTIMIZER (adamw|muon)" ;; esac
case "$LR_SCHEDULE" in cosine|wsd) ;; *) die "未知の --lr-schedule: $LR_SCHEDULE (cosine|wsd)" ;; esac
case "$LR_SCHEDULE_UNIT" in tokens|steps) ;; *) die "未知の --lr-schedule-unit: $LR_SCHEDULE_UNIT (tokens|steps)" ;; esac
case "$CURRICULUM" in auto|off) ;; *) die "未知の --curriculum: $CURRICULUM (auto|off)" ;; esac
case "$BOUNDARY_MASK" in auto|on|off) ;; *) die "未知の --boundary-mask: $BOUNDARY_MASK (auto|on|off)" ;; esac
case "$REPETITION_AWARE" in auto|on|off) ;; *) die "未知の --repetition-aware: $REPETITION_AWARE (auto|on|off)" ;; esac
case "$SAVE_STATE" in auto|on|off) ;; *) die "未知の --save-state: $SAVE_STATE (auto|on|off)" ;; esac

# ===========================================================================
# v6: 10分プリセット / v8: 20分プリセット (明示指定されていない項目だけ上書き)
# ===========================================================================
if [[ "$TWENTY_MIN" == "1" ]]; then TEN_MIN=1; fi
if [[ "$TEN_MIN" == "1" ]]; then
  if ! is_set TIME_LIMIT; then
    if [[ "$TWENTY_MIN" == "1" ]]; then TIME_LIMIT=1200; else TIME_LIMIT=600; fi
  fi
  # v6.1: 予定ステップなし (elapsed/time_limit を唯一の進捗基準にする。誤解を招く /6000 分母をやめる)
  is_set STEPS || STEPS=0
  # v6.1: SEQ_LEN=256 固定 & PROGRESSIVE_SEQLEN=off — 前回実走で seq64 区間 (steps 0-605) が
  #   tok/s を落とした (9.11M vs v5 10.50M)。seq256 固定で同じ 600s のトークン数を最大化する。
  is_set SEQ_LEN || SEQ_LEN=256
  is_set PROGRESSIVE_SEQLEN || PROGRESSIVE_SEQLEN="off"
  # LR=1.2e-3: v6 実走で LR=1.0e-3 のとき gnorm 0.65-0.70 / skipped=0 と余裕があった。
  #   10分で学習量を稼ぐため +20%。崩れるようなら 1.0e-3 に戻す。
  is_set LR || LR=1.2e-3
  is_set LR_SCHEDULE || LR_SCHEDULE=wsd
  # cooldown 35% は前回実走で loss が順調に落ちたので維持。warmup は 3%→2% に短縮して安定区間を稼ぐ。
  is_set WSD_DECAY_FRAC || WSD_DECAY_FRAC=0.35
  is_set WARMUP_FRAC || WARMUP_FRAC=0.02
  is_set EMA_DECAY || EMA_DECAY=0.985
  is_set EMA_EVERY || EMA_EVERY=4
  is_set EMA_START_FRAC || EMA_START_FRAC=0.70
  # MTP は LM より難しく終盤も loss が高い (実走 mtp 4.11 vs lm 4.20)。0.05→0.02 で最終盤は LM に集中。
  is_set MTP_WEIGHT_END || MTP_WEIGHT_END=0.02
  is_set SELECTIVE_LOSS_ALPHA || SELECTIVE_LOSS_ALPHA=0.2
  is_set DIFFICULTY_SAMPLING || DIFFICULTY_SAMPLING=auto
  # MICRO_BATCH は 32 のまま (seq256・mb32 で VRAM peak 10.84GB / T4 15GB を実測済み。
  #   40 に上げると OOM 時に 24 へ落ちるリスクがあり、32 が安全上限)。
  is_set SAVE_EVERY || SAVE_EVERY=100
  is_set SFT_FRAC || SFT_FRAC=0.20
  is_set SFT_RATIO || SFT_RATIO=0.7
  is_set SFT_MAX_PER_SOURCE || SFT_MAX_PER_SOURCE=4000
  is_set SFT_SOURCES || SFT_SOURCES="jp_curated_chat,jp_qa_reasoning,smol_smoltalk,dolly_ja,oasst_ja,code_ja,gsm8k_en"
  is_set CORPUS_WEIGHTS || CORPUS_WEIGHTS="wiki_ja=40,fineweb_ja=8,fineweb_edu=18,wiki_en=16,tinystories=1,stack_python=3,code_ja=3,oasst_ja=10,dolly_ja=8,oasst_en=3,dolly_en=3,alpaca_en=3,code_en=1,jp_qa_reasoning=18,jp_curated_chat=16,smol_smoltalk=10,gsm8k_en=6"
  # 10分予算で optimizer step 数を稼ぐため、前半 16 → 後半 32 の動的バッチを既定 on。
  # aux-free router bias は序盤強め→終盤減衰 (短ランでも一部 Expert が遊ばないように)。
  is_set DYNAMIC_BATCH || DYNAMIC_BATCH=1
  is_set ROUTER_BIAS_SCHEDULE || ROUTER_BIAS_SCHEDULE=linear
  is_set VOCAB_SIZE || VOCAB_SIZE=16384
  echo "[ten-min] TIME_LIMIT=$TIME_LIMIT STEPS=$STEPS SEQ_LEN=$SEQ_LEN LR=$LR warmup_frac=$WARMUP_FRAC ema_decay=$EMA_DECAY ema_every=$EMA_EVERY mtp_weight_end=$MTP_WEIGHT_END progressive=$PROGRESSIVE_SEQLEN selective=$SELECTIVE_LOSS_ALPHA difficulty=$DIFFICULTY_SAMPLING dynamic_batch=$DYNAMIC_BATCH router_bias=$ROUTER_BIAS_SCHEDULE"
fi

# ===========================================================================
# v8: 0.25b / 0.5b 向けの T4×2 推奨既定 (未指定項目だけ上書き)
# ===========================================================================
case "$PRESET" in
  0.25b)
    # v8.1: VRAM 6.0/15.4GB しか使えていなかった v8 の反省から grad_checkpoint を既定 OFF にし、
    #   seq_len=256 / micro_batch=12 (理論 11.2 GiB、誤差込みでも 15.36 GiB に収まる) で再計算なし学習。
    #   動的バッチ 8→12 (前半は更新回数を稼ぎ、後半は大きいバッチで安定)。
    is_set MICRO_BATCH || MICRO_BATCH=12
    is_set SEQ_LEN || SEQ_LEN=256
    is_set GRAD_CHECKPOINT || GRAD_CHECKPOINT=0
    is_set OPTIMIZER_BITS || OPTIMIZER_BITS=8
    is_set LR || LR=8e-4
    is_set DYNAMIC_BATCH || DYNAMIC_BATCH=1
    is_set DYNAMIC_BATCH_FIRST || DYNAMIC_BATCH_FIRST=8
    is_set DYNAMIC_BATCH_SWITCH_FRAC || DYNAMIC_BATCH_SWITCH_FRAC=0.25
    is_set ROUTER_BIAS_SCHEDULE || ROUTER_BIAS_SCHEDULE=linear
    # v8.1: load_ratio median 3.50 対策 — bias 更新率の減衰を緩やかにし、終盤も 1.0x を保つ
    is_set ROUTER_BIAS_START_MULT || ROUTER_BIAS_START_MULT=4.0
    is_set ROUTER_BIAS_END_MULT || ROUTER_BIAS_END_MULT=1.0
    is_set CORPUS_WEIGHTS_PROFILE || CORPUS_WEIGHTS_PROFILE=v8_1
    is_set SFT_FRAC || SFT_FRAC=0.22
    is_set SFT_FINAL_FRAC || SFT_FINAL_FRAC=0.08
    is_set SFT_DENSE_RATIO || SFT_DENSE_RATIO=0.8
    is_set SFT_DENSE_ABSTENTION_CAP || SFT_DENSE_ABSTENTION_CAP=0.04
    is_set SAVE_EVERY || SAVE_EVERY=100
    echo "[v8 0.25b] micro_batch=$MICRO_BATCH seq_len=$SEQ_LEN grad_checkpoint=$GRAD_CHECKPOINT optimizer_bits=$OPTIMIZER_BITS dynamic_batch=$DYNAMIC_BATCH(first=$DYNAMIC_BATCH_FIRST,switch=$DYNAMIC_BATCH_SWITCH_FRAC) router_bias=$ROUTER_BIAS_SCHEDULE($ROUTER_BIAS_START_MULT->$ROUTER_BIAS_END_MULT) lr=$LR sft_final_frac=$SFT_FINAL_FRAC dense_ratio=$SFT_DENSE_RATIO abstention_cap=$SFT_DENSE_ABSTENTION_CAP"
    ;;
  0.5b)
    is_set MICRO_BATCH || MICRO_BATCH=8
    is_set SEQ_LEN || SEQ_LEN=512
    is_set GRAD_CHECKPOINT || GRAD_CHECKPOINT=1
    is_set OPTIMIZER_BITS || OPTIMIZER_BITS=8
    is_set LR || LR=6e-4
    is_set DYNAMIC_BATCH || DYNAMIC_BATCH=1
    is_set DYNAMIC_BATCH_FIRST || DYNAMIC_BATCH_FIRST=4
    is_set DYNAMIC_BATCH_SWITCH_FRAC || DYNAMIC_BATCH_SWITCH_FRAC=0.25
    is_set ROUTER_BIAS_SCHEDULE || ROUTER_BIAS_SCHEDULE=linear
    is_set ROUTER_BIAS_START_MULT || ROUTER_BIAS_START_MULT=4.0
    is_set ROUTER_BIAS_END_MULT || ROUTER_BIAS_END_MULT=1.0
    is_set CORPUS_WEIGHTS_PROFILE || CORPUS_WEIGHTS_PROFILE=v8_1
    is_set SFT_FRAC || SFT_FRAC=0.22
    is_set SFT_FINAL_FRAC || SFT_FINAL_FRAC=0.08
    is_set SFT_DENSE_RATIO || SFT_DENSE_RATIO=0.8
    is_set SFT_DENSE_ABSTENTION_CAP || SFT_DENSE_ABSTENTION_CAP=0.04
    is_set SAVE_EVERY || SAVE_EVERY=100
    echo "[v8 0.5b] micro_batch=$MICRO_BATCH seq_len=$SEQ_LEN grad_checkpoint=$GRAD_CHECKPOINT optimizer_bits=$OPTIMIZER_BITS dynamic_batch=$DYNAMIC_BATCH(first=$DYNAMIC_BATCH_FIRST,switch=$DYNAMIC_BATCH_SWITCH_FRAC) router_bias=$ROUTER_BIAS_SCHEDULE($ROUTER_BIAS_START_MULT->$ROUTER_BIAS_END_MULT) lr=$LR sft_final_frac=$SFT_FINAL_FRAC dense_ratio=$SFT_DENSE_RATIO abstention_cap=$SFT_DENSE_ABSTENTION_CAP"
    ;;
  0.1b_turbo)
    # v9 高速 0.1B: 全 12 層 Attention + Dense SwiGLU ff576 (SSD 0 層、総 28.95M / active 28.95M)。
    #   compile=default を既定にし、FP16 CE / MTP CE 半周期 / 同期削減 / DDP bucket 100MB を有効化。
    #   会話品質: 終盤 80 step 集中 SFT の過学習を避けるため SFT_FINAL_FRAC は 0.04 と穏やかにし、
    #   知識偏重を戻して対話 (jp_curated_chat / oasst_ja / dolly_ja / smol_smoltalk) を厚めにする。
    is_set MICRO_BATCH || MICRO_BATCH=32
    is_set SEQ_LEN || SEQ_LEN=256
    is_set COMPILE || COMPILE=default
    is_set CE_FP16 || CE_FP16=1
    is_set MTP_CE_EVERY || MTP_CE_EVERY=2
    is_set FINITE_CHECK_EVERY || FINITE_CHECK_EVERY=4
    is_set DIFFICULTY_UPDATE_EVERY || DIFFICULTY_UPDATE_EVERY=8
    is_set DDP_BUCKET_CAP_MB || DDP_BUCKET_CAP_MB=100
    is_set SFT_FINAL_FRAC || SFT_FINAL_FRAC=0.04
    is_set SFT_FRAC || SFT_FRAC=0.18
    is_set SFT_DENSE_ABSTENTION_CAP || SFT_DENSE_ABSTENTION_CAP=0.04
    is_set ROUTER_BIAS_START_MULT || ROUTER_BIAS_START_MULT=4.0
    is_set ROUTER_BIAS_END_MULT || ROUTER_BIAS_END_MULT=1.0
    is_set CORPUS_WEIGHTS || CORPUS_WEIGHTS="wiki_ja=24,fineweb_ja=8,fineweb_edu=14,wiki_en=12,tinystories=1,stack_python=3,code_ja=3,oasst_ja=16,dolly_ja=12,oasst_en=5,dolly_en=5,alpaca_en=5,code_en=1,jp_qa_reasoning=16,jp_curated_chat=24,smol_smoltalk=16,gsm8k_en=6"
    echo "[v9 0.1b_turbo] micro_batch=$MICRO_BATCH seq_len=$SEQ_LEN compile=$COMPILE ce_fp16=$CE_FP16 mtp_ce_every=$MTP_CE_EVERY finite_check_every=$FINITE_CHECK_EVERY difficulty_update_every=$DIFFICULTY_UPDATE_EVERY ddp_bucket_cap_mb=$DDP_BUCKET_CAP_MB sft_final_frac=$SFT_FINAL_FRAC sft_frac=$SFT_FRAC router_bias=$ROUTER_BIAS_SCHEDULE($ROUTER_BIAS_START_MULT->$ROUTER_BIAS_END_MULT)"
    ;;
  0.1b_v10)
    # v10: v9 高速構成 (0.1b_turbo) のまま、10 分予算を回答品質に寄せる SFT 重点スケジュール + v10 高密度データ。
    #   ・v9 は 600s のうち SFT 18% / 最終高密度 4% だけだった。v10 は SFT 38% / 最終高密度 15% に増やし、
    #     v10 の位取り算数・基礎事実・HTML 衛生データをこの区間で集中的に学習する。
    #   ・速度は v9 のベンチ最速構成 (mb32 / compile default / ce-fp16 / mtp-ce-every 4 / attn-window 128)。
    is_set MICRO_BATCH || MICRO_BATCH=32
    is_set SEQ_LEN || SEQ_LEN=256
    is_set COMPILE || COMPILE=default
    is_set CE_FP16 || CE_FP16=1
    is_set MTP_CE_EVERY || MTP_CE_EVERY=4
    is_set ATTN_WINDOW || ATTN_WINDOW=128
    is_set FINITE_CHECK_EVERY || FINITE_CHECK_EVERY=4
    is_set DIFFICULTY_UPDATE_EVERY || DIFFICULTY_UPDATE_EVERY=8
    is_set DDP_BUCKET_CAP_MB || DDP_BUCKET_CAP_MB=100
    is_set SFT_FRAC || SFT_FRAC=0.38
    is_set SFT_RATIO || SFT_RATIO=0.85
    is_set SFT_FINAL_FRAC || SFT_FINAL_FRAC=0.15
    is_set SFT_DENSE_RATIO || SFT_DENSE_RATIO=0.90
    is_set SFT_DENSE_ABSTENTION_CAP || SFT_DENSE_ABSTENTION_CAP=0.03
    is_set ROUTER_BIAS_START_MULT || ROUTER_BIAS_START_MULT=4.0
    is_set ROUTER_BIAS_END_MULT || ROUTER_BIAS_END_MULT=1.0
    is_set EVAL_RUNTIME_TOOLS || EVAL_RUNTIME_TOOLS=1
    is_set CORPUS_WEIGHTS || CORPUS_WEIGHTS="wiki_ja=24,fineweb_ja=8,fineweb_edu=14,wiki_en=12,tinystories=1,stack_python=3,code_ja=3,oasst_ja=16,dolly_ja=12,oasst_en=5,dolly_en=5,alpaca_en=5,code_en=1,jp_qa_reasoning=16,jp_curated_chat=24,smol_smoltalk=16,gsm8k_en=6"
    echo "[v10 0.1b_v10] micro_batch=$MICRO_BATCH seq_len=$SEQ_LEN compile=$COMPILE ce_fp16=$CE_FP16 mtp_ce_every=$MTP_CE_EVERY attn_window=$ATTN_WINDOW sft_frac=$SFT_FRAC sft_ratio=$SFT_RATIO sft_final_frac=$SFT_FINAL_FRAC sft_dense_ratio=$SFT_DENSE_RATIO runtime_tools_eval=$EVAL_RUNTIME_TOOLS v10_dense=$INCLUDE_V10_DENSE(weight=$V10_DENSE_WEIGHT)"
    ;;
  0.1b)
    # v8.1 0.1b 推奨既定のプリセット化 (env 漏れ防止): router bias 4.0→1.0, SFT_FINAL_FRAC 0.04, abstention cap 0.04
    is_set ROUTER_BIAS_START_MULT || ROUTER_BIAS_START_MULT=4.0
    is_set ROUTER_BIAS_END_MULT || ROUTER_BIAS_END_MULT=1.0
    is_set SFT_DENSE_ABSTENTION_CAP || SFT_DENSE_ABSTENTION_CAP=0.04
    is_set SFT_FINAL_FRAC || SFT_FINAL_FRAC=0.04
    echo "[v8.1 0.1b] router_bias=$ROUTER_BIAS_SCHEDULE($ROUTER_BIAS_START_MULT->$ROUTER_BIAS_END_MULT) sft_final_frac=$SFT_FINAL_FRAC sft_dense_abstention_cap=$SFT_DENSE_ABSTENTION_CAP"
    ;;
  *)
    ;;
esac

# ===========================================================================
# v6: 前処理キャッシュの自動検出 (CACHE_DIR)
# ===========================================================================
CACHE_CORPUS_DIR=""
CACHE_SFT_DATA=""
CACHE_TOKENIZER=""
if [[ -z "$CACHE_DIR" && "$DRY_RUN" -eq 0 ]]; then
  shopt -s nullglob
  for cand in /kaggle/input/goun-cache /kaggle/input/goun-ai-cache /kaggle/input/datasets/*/goun-cache; do
    if [[ -d "$cand" ]]; then CACHE_DIR="$cand"; break; fi
  done
  shopt -u nullglob
fi
if [[ -n "$DATASET_CACHE_DIR" && "$DRY_RUN" -eq 0 && ! -d "$DATASET_CACHE_DIR" ]]; then
  die "--dataset-cache のフォルダが見つかりません: $DATASET_CACHE_DIR"
fi
if [[ -n "$CACHE_DIR" ]]; then
  [[ -f "$CACHE_DIR/corpus/manifest.json" ]] && CACHE_CORPUS_DIR="$CACHE_DIR/corpus"
  [[ -f "$CACHE_DIR/sft/sft.jsonl" ]] && CACHE_SFT_DATA="$CACHE_DIR/sft/sft.jsonl"
  if [[ -f "$CACHE_DIR/tokenizer.json" ]]; then CACHE_TOKENIZER="$CACHE_DIR/tokenizer.json"; fi
  # v7: --dataset-cache (読み専用キャッシュ) は数秒でリンク/コピーして前処理を丸ごとスキップ
  if [[ "$CACHE_LINK" == "1" && "$DRY_RUN" -eq 0 ]]; then
    LINK_DIR="data/v7_cache_link"
    mkdir -p "$LINK_DIR/corpus" "$LINK_DIR/sft"
    if [[ -d "$CACHE_CORPUS_DIR" ]]; then
      for _f in "$CACHE_CORPUS_DIR"/*; do
        [[ -f "$_f" ]] || continue
        ln -sfn "$_f" "$LINK_DIR/corpus/$(basename "$_f")" 2>/dev/null || cp -f "$_f" "$LINK_DIR/corpus/" 2>/dev/null || true
      done
      CACHE_CORPUS_DIR="$LINK_DIR/corpus"
    fi
    if [[ -n "$CACHE_SFT_DATA" && -f "$CACHE_SFT_DATA" ]]; then
      ln -sfn "$CACHE_SFT_DATA" "$LINK_DIR/sft/sft.jsonl" 2>/dev/null || cp -f "$CACHE_SFT_DATA" "$LINK_DIR/sft/sft.jsonl" 2>/dev/null || true
      CACHE_SFT_DATA="$LINK_DIR/sft/sft.jsonl"
    fi
    echo "[cache] --dataset-cache: リンク/コピー済み $LINK_DIR (corpus=${CACHE_CORPUS_DIR:-none} sft=${CACHE_SFT_DATA:-none})"
  fi
  if [[ -z "$EVAL_FILE" && -f "$CACHE_DIR/eval_windows.pt" ]]; then
    EVAL_FILE="$CACHE_DIR/eval_windows.pt"
    echo "[cache] 固定 eval 窓をキャッシュから使用: $EVAL_FILE"
  fi
  echo "[cache] CACHE_DIR=$CACHE_DIR  corpus=${CACHE_CORPUS_DIR:-none}  sft=${CACHE_SFT_DATA:-none}  tokenizer=${CACHE_TOKENIZER:-none}"
fi
if [[ -z "$OUT_DIR" ]]; then OUT_DIR="outputs/kouun-$PRESET"; fi
# v7: ten-min で eval 窓が未指定なら、この実行の窓を $OUT_DIR に固定保存して以後の比較に使う
if [[ "$TEN_MIN" == "1" && -z "$EVAL_FILE" && -z "$SAVE_EVAL_WINDOWS" ]]; then
  SAVE_EVAL_WINDOWS="$OUT_DIR/fixed_eval_windows.pt"
fi
# xuexi を使うか (0.0 なら不使用)
USE_XUEXI=1
case "$XUEXI_MAX_RATIO" in 0|0.0|0.00) USE_XUEXI=0 ;; esac

PY="${PYTHON:-python}"
if ! command -v "$PY" >/dev/null 2>&1; then PY=python3; fi
command -v "$PY" >/dev/null 2>&1 || die "python が見つかりません"

echo "===== 孤雲LLM Kaggle T4×2 節約 DDP 学習 ====="
echo "  profile          : $PROFILE"
echo "  preset           : $PRESET"
echo "  steps (この実行) : $STEPS $( [[ "$STEPS" -le 0 ]] && echo '(予定なし: time-limit まで毎ステップ最高品質)' || echo '' )"
echo "  time-limit       : ${TIME_LIMIT}s ($(( TIME_LIMIT / 60 )) 分) ※ 0=無制限"
echo "  final-save-dtype : $FINAL_SAVE_DTYPE"
echo "  vocab-size       : $VOCAB_SIZE"
echo "  micro-batch      : $MICRO_BATCH   grad-accum: $GRAD_ACCUM   seq-len: $SEQ_LEN (OOM fallback: $OOM_FALLBACK)"
echo "  xuexi-max-ratio  : $XUEXI_MAX_RATIO $( [[ "$USE_XUEXI" == "1" ]] && echo '(xuexi 使用)' || echo '(xuexi 不使用: Gemini 口調汚染排除)' )"
echo "  lr / schedule    : $LR  $LR_SCHEDULE ($LR_SCHEDULE_UNIT)   optimizer: $OPTIMIZER   beta2: $BETA2   z-loss: $Z_LOSS"
echo "  ema              : $EMA (decay=$EMA_DECAY, start=$EMA_START_FRAC; raw と eval 比較して採用)"
echo "  final-mix        : ${FINAL_MIX:-off}"
echo "  sft              : enable=$SFT_ENABLE data=$SFT_DATA frac=$SFT_FRAC ratio=$SFT_RATIO max_per_source=$SFT_MAX_PER_SOURCE max_synthetic_per_source=$MAX_SYNTHETIC_PER_SOURCE prompt_weight=$SFT_PROMPT_WEIGHT response_weight=$SFT_RESPONSE_WEIGHT"
echo "  v5               : boundary_mask=$BOUNDARY_MASK unlikelihood=$UNLIKELIHOOD_WEIGHT($UNLIKELIHOOD_START_FRAC) curriculum=$CURRICULUM repetition_aware=$REPETITION_AWARE save_state=$SAVE_STATE eval_suite=$EVAL_SUITE"
echo "  v6               : ten_min=$TEN_MIN warmup_frac=${WARMUP_FRAC:-off} wsd_decay=$WSD_DECAY_FRAC ema_every=${EMA_EVERY:-1} mtp_end=${MTP_WEIGHT_END:-cfg} progressive=${PROGRESSIVE_SEQLEN:-off} selective_alpha=${SELECTIVE_LOSS_ALPHA:-0} difficulty=${DIFFICULTY_SAMPLING:-off} prefetch=$DATA_PREFETCH compile=$COMPILE"
echo "  v6 sft/corpus    : sft_sources=${SFT_SOURCES:-all} practical=$INCLUDE_PRACTICAL corpus_weights=${CORPUS_WEIGHTS:-default}"
echo "  v6 cache         : cache_dir=${CACHE_DIR:-auto-detect} save_cache=${SAVE_CACHE_DIR:-off}"
echo "  v7               : dynamic_batch=$DYNAMIC_BATCH(first=$DYNAMIC_BATCH_FIRST,switch=$DYNAMIC_BATCH_SWITCH_FRAC) router_bias_schedule=$ROUTER_BIAS_SCHEDULE mtp_steps=${MTP_STEPS:-cfg} eval_file=${EVAL_FILE:-none} save_eval_windows=${SAVE_EVAL_WINDOWS:-off} v7_dense=$INCLUDE_V7_DENSE"
echo "  v8               : grad_checkpoint=$GRAD_CHECKPOINT optimizer_bits=$OPTIMIZER_BITS sft_final_frac=$SFT_FINAL_FRAC sft_dense_ratio=$SFT_DENSE_RATIO v8_dense=$INCLUDE_V8_DENSE(weight=$V8_DENSE_WEIGHT) twenty_min=$TWENTY_MIN"
echo "  v8.1             : router_bias_mult=${ROUTER_BIAS_START_MULT}->${ROUTER_BIAS_END_MULT} corpus_weights_profile=${CORPUS_WEIGHTS_PROFILE:-default} sft_dense_abstention_cap=$SFT_DENSE_ABSTENTION_CAP max_synthetic_per_source=$MAX_SYNTHETIC_PER_SOURCE oom_fallback_gc=auto"
echo "  v9               : fast_arch=$FAST_ARCH ffn_arch=${FFN_ARCH:-preset} dense_ff=${DENSE_FF:-preset} attn_window=${ATTN_WINDOW:-preset} ce_fp16=$CE_FP16 mtp_ce_every=${MTP_CE_EVERY:-1} mtp_skip_weight=${MTP_SKIP_WEIGHT:-off} finite_check_every=${FINITE_CHECK_EVERY:-1} difficulty_update_every=${DIFFICULTY_UPDATE_EVERY:-1} ddp_bucket_cap_mb=${DDP_BUCKET_CAP_MB:-100}"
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
if [[ -n "$CACHE_CORPUS_DIR" ]]; then
  CORPUS_DIR="$CACHE_CORPUS_DIR"
  CORPUS_MANIFEST="$CORPUS_DIR/manifest.json"
  echo "[OK] キャッシュのコーパスを使います (前処理スキップ): $CORPUS_DIR"
elif [[ -f "$CORPUS_MANIFEST" ]]; then
  echo "[OK] 既存のコーパスを使います: $CORPUS_DIR (manifest.json あり)"
else
  echo "[情報] $CORPUS_MANIFEST が無いので取得します (profile=$PROFILE weights_profile=${CORPUS_WEIGHTS_PROFILE:-default})${CORPUS_WEIGHTS:+ weights=$CORPUS_WEIGHTS}"
  CORPUS_EXTRA=()
  if [[ -n "$CORPUS_WEIGHTS_PROFILE" ]]; then CORPUS_EXTRA+=(--weights-profile "$CORPUS_WEIGHTS_PROFILE"); fi
  if [[ -n "$CORPUS_WEIGHTS" ]]; then CORPUS_EXTRA+=(--weights "$CORPUS_WEIGHTS"); fi
  run "$PY" scripts/prepare_corpus.py --profile "$PROFILE" --out-dir "$CORPUS_DIR" ${CORPUS_EXTRA[@]+"${CORPUS_EXTRA[@]}"}
fi

# ===========================================================================
# 2) xuexi-data-1 の自動検出 → clean_xuexi.py (XUEXI_MAX_RATIO > 0 のときだけ)
# ===========================================================================
echo ""
echo "== 2) xuexi-data-1 の自動検出と掃除 =="
XUEXI_INPUT=""
XUEXI_READY=0
if [[ "$USE_XUEXI" == "0" ]]; then
  echo "[OK] XUEXI_MAX_RATIO=$XUEXI_MAX_RATIO のため xuexi は使いません (Gemini 口調汚染を排除; 使うなら --xuexi-ratio 0.01 など)"
elif [[ -f "$XUEXI_CLEAN" ]]; then
  echo "[OK] 既存の掃除済み xuexi データを使います: $XUEXI_CLEAN"
  XUEXI_READY=1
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
    XUEXI_READY=1
  else
    echo "[情報] xuexi-data-1 が見つかりません → xuexi なしで続行します"
  fi
fi

DATA_PARTS="$CORPUS_DIR"
MIX_ARGS=()
if [[ "$USE_XUEXI" == "1" && ( "$XUEXI_READY" == "1" || -f "$XUEXI_CLEAN" ) ]]; then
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
  if [[ -n "$CACHE_SFT_DATA" ]]; then
    SFT_DATA="$CACHE_SFT_DATA"
    echo "[OK] キャッシュの SFT データを使います (前処理スキップ): $SFT_DATA"
  elif [[ -f "$SFT_DATA" ]]; then
    echo "[OK] 既存の SFT データを使います: $SFT_DATA"
  else
    echo "[情報] $SFT_DATA が無いので prepare_sft.py で生成します (sources=${SFT_SOURCES:-all} max-per-source=$SFT_MAX_PER_SOURCE max-synthetic-per-source=$MAX_SYNTHETIC_PER_SOURCE practical=$INCLUDE_PRACTICAL v7_dense=$INCLUDE_V7_DENSE v8_dense=$INCLUDE_V8_DENSE v10_dense=$INCLUDE_V10_DENSE)"
    SFT_EXTRA=(--out "$SFT_DATA" --max-per-source "$SFT_MAX_PER_SOURCE")
    if [[ "$MAX_SYNTHETIC_PER_SOURCE" != "0" && -n "$MAX_SYNTHETIC_PER_SOURCE" ]]; then SFT_EXTRA+=(--max-synthetic-per-source "$MAX_SYNTHETIC_PER_SOURCE"); fi
    if [[ -n "$SFT_SOURCES" ]]; then SFT_EXTRA+=(--sources "$SFT_SOURCES"); fi
    if [[ "$INCLUDE_PRACTICAL" == "1" ]]; then SFT_EXTRA+=(--include-practical); else SFT_EXTRA+=(--no-practical); fi
    if [[ "$INCLUDE_V7_DENSE" == "1" ]]; then SFT_EXTRA+=(--include-v7-dense); else SFT_EXTRA+=(--no-v7-dense); fi
    if [[ "$INCLUDE_V8_DENSE" == "1" ]]; then SFT_EXTRA+=(--include-v8-dense); else SFT_EXTRA+=(--no-v8-dense); fi
    if [[ "$V8_DENSE_WEIGHT" != "1.0" && "$V8_DENSE_WEIGHT" != "1" ]]; then SFT_EXTRA+=(--v8-dense-weight "$V8_DENSE_WEIGHT"); fi
    if [[ "$INCLUDE_V10_DENSE" == "1" ]]; then SFT_EXTRA+=(--include-v10-dense); else SFT_EXTRA+=(--no-v10-dense); fi
    if [[ "$V10_DENSE_WEIGHT" != "1.0" && "$V10_DENSE_WEIGHT" != "1" ]]; then SFT_EXTRA+=(--v10-dense-weight "$V10_DENSE_WEIGHT"); fi
    run "$PY" scripts/prepare_sft.py "${SFT_EXTRA[@]}"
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
if [[ -n "$CACHE_TOKENIZER" ]]; then
  TOKENIZER="$CACHE_TOKENIZER"
  echo "[OK] キャッシュのトークナイザを使います (前処理スキップ): $TOKENIZER"
elif [[ -f "$TOKENIZER" ]]; then
  echo "[OK] 既存のトークナイザを使います: $TOKENIZER"
else
  echo "[情報] トークナイザを学習します: $TOKENIZER"
  TOK_EXTRA=()
  if [[ -n "$TOKENIZER_MAX_MB" ]]; then TOK_EXTRA=(--max-mb "$TOKENIZER_MAX_MB"); fi
  run "$PY" scripts/train_tokenizer.py --data "$DATA_PARTS" --out "$TOKENIZER" --vocab-size "$VOCAB_SIZE" ${TOK_EXTRA[@]+"${TOK_EXTRA[@]}"}
fi

# v6: --save-cache が指定されたら前処理成果物をキャッシュ用ディレクトリにコピー
if [[ -n "$SAVE_CACHE_DIR" ]]; then
  echo "[cache] 前処理成果物を $SAVE_CACHE_DIR に保存します (Kaggle Dataset としてアップロード用)"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "  [dry-run] mkdir -p $SAVE_CACHE_DIR/corpus $SAVE_CACHE_DIR/sft && cp corpus/sft/tokenizer ..."
  else
    mkdir -p "$SAVE_CACHE_DIR/corpus" "$SAVE_CACHE_DIR/sft"
    if [[ -d "$CORPUS_DIR" ]]; then cp -f "$CORPUS_DIR"/*.jsonl "$CORPUS_DIR"/manifest.json "$SAVE_CACHE_DIR/corpus/" 2>/dev/null || true; fi
    if [[ -f "$SFT_DATA" ]]; then cp -f "$SFT_DATA" "$SAVE_CACHE_DIR/sft/sft.jsonl"; fi
    if [[ -f "$TOKENIZER" ]]; then cp -f "$TOKENIZER" "$SAVE_CACHE_DIR/tokenizer.json"; fi
    # v7: 固定 eval 窓もキャッシュに同梱 (次回から 100% 同一バッチで評価)
    if [[ -n "$EVAL_FILE" && -f "$EVAL_FILE" ]]; then cp -f "$EVAL_FILE" "$SAVE_CACHE_DIR/eval_windows.pt"; fi
    if [[ -n "$SAVE_EVAL_WINDOWS" && -f "$SAVE_EVAL_WINDOWS" ]]; then cp -f "$SAVE_EVAL_WINDOWS" "$SAVE_CACHE_DIR/eval_windows.pt"; fi
    echo "  [cache] 保存完了: $SAVE_CACHE_DIR (次回は --dataset-cache <アップロード先> で前処理をスキップ)"
  fi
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
  --lr "$LR"
  --lr-schedule "$LR_SCHEDULE"
  --lr-schedule-unit "$LR_SCHEDULE_UNIT"
  --optimizer "$OPTIMIZER"
  --beta2 "$BETA2"
  --z-loss "$Z_LOSS"
  --ce-mode "$CE_MODE"
  --boundary-mask "$BOUNDARY_MASK"
  --sft-prompt-weight "$SFT_PROMPT_WEIGHT"
  --sft-response-weight "$SFT_RESPONSE_WEIGHT"
  --unlikelihood-weight "$UNLIKELIHOOD_WEIGHT"
  --unlikelihood-start-frac "$UNLIKELIHOOD_START_FRAC"
  --curriculum "$CURRICULUM"
  --repetition-aware "$REPETITION_AWARE"
  --save-state "$SAVE_STATE"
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
# ---- v6 ----
if [[ -n "$WARMUP_FRAC" ]]; then EXTRA_ARGS+=(--warmup-frac "$WARMUP_FRAC"); fi
EXTRA_ARGS+=(--wsd-decay-frac "$WSD_DECAY_FRAC")
if [[ -n "$EMA_EVERY" ]]; then EXTRA_ARGS+=(--ema-every "$EMA_EVERY"); fi
if [[ -n "$MTP_WEIGHT_END" ]]; then EXTRA_ARGS+=(--mtp-weight-end "$MTP_WEIGHT_END"); fi
if [[ -n "$PROGRESSIVE_SEQLEN" && "$PROGRESSIVE_SEQLEN" != "off" ]]; then EXTRA_ARGS+=(--progressive-seqlen "$PROGRESSIVE_SEQLEN"); fi
if [[ -n "$SELECTIVE_LOSS_ALPHA" ]]; then EXTRA_ARGS+=(--selective-loss-alpha "$SELECTIVE_LOSS_ALPHA"); fi
if [[ -n "$DIFFICULTY_SAMPLING" ]]; then EXTRA_ARGS+=(--difficulty-sampling "$DIFFICULTY_SAMPLING" --difficulty-gamma "$DIFFICULTY_GAMMA"); fi
EXTRA_ARGS+=(--data-prefetch "$DATA_PREFETCH")
if [[ -n "$COMPILE" && "$COMPILE" != "off" ]]; then EXTRA_ARGS+=(--compile "$COMPILE"); fi
if [[ "$MOE_MICRO_LORA" == "1" ]]; then
  EXTRA_ARGS+=(--moe-micro-lora)
  [[ -n "$MOE_MICRO_LORA_EXPERTS" ]] && EXTRA_ARGS+=(--moe-micro-lora-experts "$MOE_MICRO_LORA_EXPERTS")
  [[ -n "$MOE_MICRO_LORA_RANK" ]] && EXTRA_ARGS+=(--moe-micro-lora-rank "$MOE_MICRO_LORA_RANK")
fi
if [[ -n "$MOE_SPLIT_HEADS" ]]; then EXTRA_ARGS+=(--moe-split-heads "$MOE_SPLIT_HEADS"); fi
if [[ "$MOE_DYNAMIC_TOPK" == "1" ]]; then EXTRA_ARGS+=(--moe-dynamic-topk); fi
if [[ -n "$MOE_SHARED_BANK_SIZE" ]]; then EXTRA_ARGS+=(--moe-shared-bank-size "$MOE_SHARED_BANK_SIZE"); fi
if [[ -n "$MOE_ROUTER_MOMENTUM" ]]; then EXTRA_ARGS+=(--moe-router-momentum "$MOE_ROUTER_MOMENTUM"); fi
# ---- v7 ----
if [[ "$DYNAMIC_BATCH" == "1" ]]; then
  EXTRA_ARGS+=(--dynamic-batch --dynamic-batch-first "$DYNAMIC_BATCH_FIRST" --dynamic-batch-switch-frac "$DYNAMIC_BATCH_SWITCH_FRAC")
fi
if [[ -n "$ROUTER_BIAS_SCHEDULE" && "$ROUTER_BIAS_SCHEDULE" != "off" ]]; then
  EXTRA_ARGS+=(--router-bias-schedule "$ROUTER_BIAS_SCHEDULE" --router-bias-start-mult "$ROUTER_BIAS_START_MULT" --router-bias-end-mult "$ROUTER_BIAS_END_MULT")
fi
if [[ -n "$MTP_STEPS" ]]; then EXTRA_ARGS+=(--mtp-steps "$MTP_STEPS"); fi
if [[ -n "$EVAL_FILE" ]]; then EXTRA_ARGS+=(--eval-file "$EVAL_FILE"); fi
if [[ -n "$SAVE_EVAL_WINDOWS" && -z "$EVAL_FILE" ]]; then EXTRA_ARGS+=(--save-eval-windows "$SAVE_EVAL_WINDOWS"); fi
# ---- v8 ----
if [[ "$GRAD_CHECKPOINT" == "1" ]]; then EXTRA_ARGS+=(--grad-checkpoint); fi
if [[ "$OPTIMIZER_BITS" != "32" ]]; then EXTRA_ARGS+=(--optimizer-bits "$OPTIMIZER_BITS"); fi
if [[ "$SFT_ENABLE" == "1" && "$SFT_FINAL_FRAC" != "0" && "$SFT_FINAL_FRAC" != "0.0" ]]; then
  EXTRA_ARGS+=(--sft-final-frac "$SFT_FINAL_FRAC" --sft-dense-ratio "$SFT_DENSE_RATIO"
               --sft-dense-abstention-cap "$SFT_DENSE_ABSTENTION_CAP")
  if [[ -n "$SFT_DENSE_DATA" ]]; then EXTRA_ARGS+=(--sft-dense-data "$SFT_DENSE_DATA"); fi
fi
# ---- v9 ----
if [[ -n "$FAST_ARCH" && "$FAST_ARCH" != "off" ]]; then EXTRA_ARGS+=(--fast-arch "$FAST_ARCH"); fi
if [[ -n "$FFN_ARCH" ]]; then EXTRA_ARGS+=(--ffn-arch "$FFN_ARCH"); fi
if [[ -n "$DENSE_FF" ]]; then EXTRA_ARGS+=(--dense-ff "$DENSE_FF"); fi
if [[ -n "$ATTN_WINDOW" ]]; then EXTRA_ARGS+=(--attn-window "$ATTN_WINDOW"); fi
if [[ "$CE_FP16" == "1" ]]; then EXTRA_ARGS+=(--ce-fp16); fi
if [[ -n "$MTP_CE_EVERY" && "$MTP_CE_EVERY" != "1" ]]; then EXTRA_ARGS+=(--mtp-ce-every "$MTP_CE_EVERY"); fi
if [[ -n "$MTP_SKIP_WEIGHT" ]]; then EXTRA_ARGS+=(--mtp-skip-weight "$MTP_SKIP_WEIGHT"); fi
if [[ -n "$FINITE_CHECK_EVERY" && "$FINITE_CHECK_EVERY" != "1" ]]; then EXTRA_ARGS+=(--finite-check-every "$FINITE_CHECK_EVERY"); fi
if [[ -n "$DIFFICULTY_UPDATE_EVERY" && "$DIFFICULTY_UPDATE_EVERY" != "1" ]]; then EXTRA_ARGS+=(--difficulty-update-every "$DIFFICULTY_UPDATE_EVERY"); fi
if [[ -n "$DDP_BUCKET_CAP_MB" ]]; then EXTRA_ARGS+=(--ddp-bucket-cap-mb "$DDP_BUCKET_CAP_MB"); fi

BASE_TRAIN_ARGS=(
  "${TORCHRUN_CMD[@]}" --standalone --nproc_per_node="$NPROC" scripts/train.py
  --data "$DATA_PARTS"
  --tokenizer "$TOKENIZER"
  --out "$OUT_DIR"
  --preset "$PRESET"
  --vocab-size auto
  --steps "$STEPS"
  --seq-len "$SEQ_LEN"
  --grad-accum "$GRAD_ACCUM"
  --save-every "$SAVE_EVERY"
  --final-save-dtype "$FINAL_SAVE_DTYPE"
  --time-limit "$TIME_LIMIT"
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
  ${MIX_ARGS[@]+"${MIX_ARGS[@]}"}
)
if [[ "$RESUME" -eq 1 ]]; then
  echo "[情報] 既存の重みを検出 → --resume $OUT_DIR で続きから学習します (training_state.pt があれば完全 Resume)"
  BASE_TRAIN_ARGS+=(--resume "$OUT_DIR")
else
  echo "[情報] 最初から学習します（既存の重みなし）"
fi

# OOM 自動フォールバック (v8.1): (micro_batch, grad_checkpoint) の組を順に試す。
#   gc=0 のまま OOM → 同じ micro_batch で grad_checkpoint=1 に切替 (再計算で VRAM を大きく下げる) →
#   それでも OOM → micro_batch を半分ずつ (2 まで) 落として gc=1 のまま再試行。
#   gc=1 で開始した場合 (0.5b / 明示指定) は micro_batch だけを半分ずつ落とす。
ATTEMPT_SPECS=("${MICRO_BATCH}:${GRAD_CHECKPOINT}")
if [[ "$OOM_FALLBACK" == "1" ]]; then
  if [[ "$GRAD_CHECKPOINT" != "1" ]]; then
    ATTEMPT_SPECS+=("${MICRO_BATCH}:1")
  fi
  _cur="$MICRO_BATCH"
  while [[ "$_cur" -gt 2 ]]; do
    _nxt=$(( _cur / 2 ))
    [[ "$_nxt" -lt 2 ]] && _nxt=2
    ATTEMPT_SPECS+=("${_nxt}:1")
    _cur="$_nxt"
  done
fi

# BASE_TRAIN_ARGS から --grad-checkpoint を除いた版 (gc=0 で実行する用)
BASE_TRAIN_ARGS_NOGC=()
for _a in "${BASE_TRAIN_ARGS[@]}"; do
  [[ "$_a" == "--grad-checkpoint" ]] && continue
  BASE_TRAIN_ARGS_NOGC+=("$_a")
done

_attempt_cmd() {
  # $1=micro_batch, $2=grad_checkpoint(0/1) に応じた学習コマンドを CMD に組み立てる
  local _mb="$1" _gc="$2"
  if [[ "$_gc" == "1" ]]; then
    if [[ "$GRAD_CHECKPOINT" == "1" ]]; then
      CMD=("${BASE_TRAIN_ARGS[@]}" --micro-batch "$_mb")
    else
      CMD=("${BASE_TRAIN_ARGS[@]}" --grad-checkpoint --micro-batch "$_mb")
    fi
  else
    CMD=("${BASE_TRAIN_ARGS_NOGC[@]}" --micro-batch "$_mb")
  fi
}

if [[ "$DRY_RUN" -eq 1 ]]; then
  _first_spec="${ATTEMPT_SPECS[0]}"; _first_mb="${_first_spec%%:*}"; _first_gc="${_first_spec##*:}"
  CMD=()
  _attempt_cmd "$_first_mb" "$_first_gc"
  printf '  [dry-run] %s\n' "${CMD[*]}"
  if [[ "${#ATTEMPT_SPECS[@]}" -gt 1 ]]; then
    _fb_desc=""
    for _spec in "${ATTEMPT_SPECS[@]:1}"; do _fb_desc+="mb=${_spec%%:*}/gc=${_spec##*:} "; done
    echo "    (CUDA OOM 時は自動降格: ${_fb_desc% })"
  fi
else
  ATTEMPT_LOG="${TMPDIR:-/tmp}/kouun_train_attempt_$$.log"
  TRAIN_RC=1
  n_cand=${#ATTEMPT_SPECS[@]}
  idx=0
  for spec in "${ATTEMPT_SPECS[@]}"; do
    idx=$((idx + 1))
    mb="${spec%%:*}"; gc="${spec##*:}"
    CMD=()
    _attempt_cmd "$mb" "$gc"
    echo "+ ${CMD[*]}"
    set +e
    "${CMD[@]}" 2>&1 | tee "$ATTEMPT_LOG"
    rc=${PIPESTATUS[0]}
    set -e
    if [[ "$rc" -eq 0 ]]; then
      TRAIN_RC=0
      break
    fi
    if [[ "$OOM_FALLBACK" == "1" && "$idx" -lt "$n_cand" ]] && grep -qiE "out of memory|OutOfMemoryError|CUDA error: out of memory" "$ATTEMPT_LOG"; then
      next_spec="${ATTEMPT_SPECS[$idx]}"
      echo "[注意] CUDA OOM を検知しました (micro-batch=$mb, grad_checkpoint=$gc)。次は micro-batch=${next_spec%%:*}, grad_checkpoint=${next_spec##*:} で再試行します"
      continue
    fi
    TRAIN_RC="$rc"
    break
  done
  rm -f "$ATTEMPT_LOG"
  if [[ "$TRAIN_RC" -ne 0 ]]; then
    die "学習が失敗しました (exit=$TRAIN_RC)"
  fi
fi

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
# 5.5) 固定評価スイート (scripts/eval_suite.py → 12〜16 問を固定条件で生成し JSON 保存)
# ===========================================================================
echo ""
echo "== 5.5) 固定評価スイート (eval/fixed_eval_suite*.json) =="
if [[ "$EVAL_SUITE" == "1" ]]; then
  if [[ -z "$EVAL_SUITE_FILE" ]]; then
    if [[ -f eval/fixed_eval_suite_v6.json ]]; then EVAL_SUITE_FILE="eval/fixed_eval_suite_v6.json"; else EVAL_SUITE_FILE="eval/fixed_eval_suite.json"; fi
  fi
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '  [dry-run] %s scripts/eval_suite.py --bundle %s --suite %s --out %s/eval_suite.json --seed 20261223\n' "$PY" "$OUT_DIR" "$EVAL_SUITE_FILE" "$OUT_DIR"
  else
    if ! "$PY" scripts/eval_suite.py --bundle "$OUT_DIR" --suite "$EVAL_SUITE_FILE" --out "$OUT_DIR/eval_suite.json" --seed 20261223; then
      echo "[注意] eval_suite.py が失敗しました（学習自体は完了しています）"
    fi
  fi
  # v8.1: ユーザー実機ログ回帰スイート (false_abstention_rate を集計)
  if [[ -f eval/regression_v8_1_userlog.json ]]; then
    if [[ "$DRY_RUN" -eq 1 ]]; then
      printf '  [dry-run] %s scripts/eval_suite.py --bundle %s --suite eval/regression_v8_1_userlog.json --out %s/eval_regression_v8_1.json --seed 20261223\n' "$PY" "$OUT_DIR" "$OUT_DIR"
    else
      if ! "$PY" scripts/eval_suite.py --bundle "$OUT_DIR" --suite eval/regression_v8_1_userlog.json --out "$OUT_DIR/eval_regression_v8_1.json" --seed 20261223; then
        echo "[注意] 回帰 eval_suite.py が失敗しました（学習自体は完了しています）"
      fi
    fi
  fi
  # v10: 推論時ツール (計算器 + 反復/HTML タグ反復カット) を適用した評価も保存する
  if [[ "$EVAL_RUNTIME_TOOLS" == "1" ]]; then
    if [[ "$DRY_RUN" == 1 ]]; then
      printf '  [dry-run] %s scripts/eval_suite.py --bundle %s --suite %s --out %s/eval_suite_tools.json --seed 20261223 --runtime-tools\n' "$PY" "$OUT_DIR" "$EVAL_SUITE_FILE" "$OUT_DIR"
    else
      if ! "$PY" scripts/eval_suite.py --bundle "$OUT_DIR" --suite "$EVAL_SUITE_FILE" --out "$OUT_DIR/eval_suite_tools.json" --seed 20261223 --runtime-tools; then
        echo "[注意] eval_suite.py (--runtime-tools) が失敗しました"
      fi
      if [[ -f eval/regression_v8_1_userlog.json ]]; then
        if ! "$PY" scripts/eval_suite.py --bundle "$OUT_DIR" --suite eval/regression_v8_1_userlog.json --out "$OUT_DIR/eval_regression_v8_1_tools.json" --seed 20261223 --runtime-tools; then
          echo "[注意] 回帰 eval_suite.py (--runtime-tools) が失敗しました"
        fi
      fi
    fi
  fi
else
  echo "[情報] EVAL_SUITE=0 のためスキップ"
fi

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
