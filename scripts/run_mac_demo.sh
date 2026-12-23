#!/usr/bin/env bash
# =============================================================================
# 孤雲LLM (Goun-AI) — Mac 即起動スクリプト（学習済み完成品をそのまま動かす）
#
#   1) outputs/latest/（または outputs/kouun-0.05b/）に完成品
#      (config.json + tokenizer.json + 重み) があれば、即 chat.py を起動！
#      ※ outputs/latest を outputs/kouun-0.05b より優先して開く（古い Mac 学習モデルの誤読防止）
#   2) 無ければ gh がサインイン済みか確認し、GitHub Release（既定 latest）が
#      あればダウンロード＆展開 → 即 chat.py を起動！
#   3) Release が未公開・オフラインのときだけ、従来のローカルミニデモ
#      （tiny model 30 step）にフォールバック
#
#   実行: ./scripts/run_mac_demo.sh
#   オプション: --fetch / --local-demo / --tag <tag> / --help
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

TAG="latest"
FORCE_FETCH=0
FORCE_LOCAL_DEMO=0
REPO=""
DEFAULT_REPO="search3958/Goun-AI"

# ローカル完成品の探索順（先に見つかった方を即起動）
# outputs/latest を優先（古い outputs/kouun-0.05b を誤って開かないようにする）
LOCAL_CANDIDATES=("outputs/latest" "outputs/kouun-0.05b")

usage() {
  cat <<'EOF'
孤雲LLM (Goun-AI) — Mac 即起動スクリプト

使い方:
  ./scripts/run_mac_demo.sh [オプション]

やること:
  1. outputs/latest/ または outputs/kouun-0.05b/ に完成品バンドル
     (config.json + tokenizer.json + model.safetensors / pytorch_model.bin) があれば
     すぐに scripts/chat.py --bundle <そのフォルダ> を起動します。
     ※ 両方あるときは outputs/latest/ を優先します。
  2. 無ければ gh がサインイン済みか確認し、Private リポジトリ search3958/Goun-AI の
     Release（既定タグ latest）から kouun-*.tar.gz / .zip をダウンロード＆展開して
     outputs/latest/（tag≠latest なら outputs/release-<tag>/）に置き、即 chat.py を起動します。
  3. Release が未公開・オフライン・gh 未設定のときだけ、従来のローカルミニデモ
     （tiny model 30 step → chat.py 動作確認）を実行します。

オプション:
  --fetch         ローカルに完成品があっても無視して、Release から取り直す
                  （取得に失敗したらローカル → ミニデモの順にフォールバック）
  --local-demo    ローカルのミニデモ（tiny model 30 step）を強制実行
  --tag <tag>     Release のタグ (既定: latest)
  --repo <owner/repo> 対象リポジトリ (既定: git remote origin / なければ search3958/Goun-AI)
  -h, --help      このヘルプ

例:
  ./scripts/run_mac_demo.sh                 # 完成品があれば即対話 / 無ければ Release → ミニデモ
  ./scripts/run_mac_demo.sh --fetch         # Release から最新の完成品を取り直して起動
  ./scripts/run_mac_demo.sh --tag v0.1      # タグを指定して取得・起動
  ./scripts/run_mac_demo.sh --local-demo    # 従来のローカルミニデモ
EOF
}

die() {
  echo "[エラー] $*" >&2
  echo "  ./scripts/run_mac_demo.sh --help で使い方を確認してください。" >&2
  exit 1
}

# ---------------------------------------------------------------------------
# 引数解析
# ---------------------------------------------------------------------------
while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --fetch) FORCE_FETCH=1 ;;
    --local-demo) FORCE_LOCAL_DEMO=1 ;;
    --tag) [[ $# -ge 2 ]] || die "--tag には値が必要です"; TAG="$2"; shift ;;
    --tag=*) TAG="${1#*=}" ;;
    --repo) [[ $# -ge 2 ]] || die "--repo には値が必要です"; REPO="$2"; shift ;;
    --repo=*) REPO="${1#*=}" ;;
    *) die "未知のオプション: $1" ;;
  esac
  shift
done

[[ -n "$TAG" ]] || die "tag が空です"

if [[ -z "$REPO" ]]; then
  REMOTE_URL="$(git config --get remote.origin.url 2>/dev/null || true)"
  case "$REMOTE_URL" in
    git@github.com:*)       REPO="${REMOTE_URL#git@github.com:}"; REPO="${REPO%.git}" ;;
    https://github.com/*)   REPO="${REMOTE_URL#https://github.com/}"; REPO="${REPO%.git}" ;;
    ssh://git@github.com/*) REPO="${REMOTE_URL#ssh://git@github.com/}"; REPO="${REPO%.git}" ;;
  esac
  if [[ -z "$REPO" ]]; then REPO="$DEFAULT_REPO"; fi
fi

# .venv があれば使う
if [[ -d .venv ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi
PY="${PYTHON:-python}"
if ! command -v "$PY" >/dev/null 2>&1; then
  PY=python3
fi
if ! command -v "$PY" >/dev/null 2>&1; then
  echo "[!] python が見つかりません。先に ./scripts/setup_mac.sh を実行してください。"
  exit 1
fi

# ---------------------------------------------------------------------------
# ヘルパー
# ---------------------------------------------------------------------------
bundle_complete() {  # $1=dir
  local d="$1"
  [[ -f "$d/config.json" && -f "$d/tokenizer.json" ]] || return 1
  [[ -f "$d/model.safetensors" || -f "$d/pytorch_model.bin" ]] || return 1
  return 0
}

release_dir_for_tag() {  # $1=tag
  if [[ "$1" == "latest" ]]; then
    echo "outputs/latest"
  else
    echo "outputs/release-$(echo "$1" | tr '/\\ ' '___')"
  fi
}

run_chat() {  # $1=bundle_dir
  local bundle="$1"
  echo ""
  echo "== 完成品バンドルで対話 CLI を起動します: $bundle =="
  echo "   (終了は /quit)"
  exec "$PY" scripts/chat.py --bundle "$bundle"
}

# ---------------------------------------------------------------------------
# Release からの取得（成功したら BUNDLE_DIR を設定して 0 を返す）
# ---------------------------------------------------------------------------
BUNDLE_DIR=""
try_fetch_release() {
  if ! command -v gh >/dev/null 2>&1; then
    echo "[情報] gh コマンドが無いので Release からの取得をスキップします。"
    return 1
  fi
  if ! (gh auth status >/dev/null 2>&1 || [[ -n "${GH_TOKEN:-}${GITHUB_TOKEN:-}" ]]); then
    echo "[情報] gh が未サインインなので Release からの取得をスキップします（gh auth login で可能）。"
    return 1
  fi
  if ! gh release view "$TAG" -R "$REPO" >/dev/null 2>&1; then
    echo "[情報] Release '$TAG' はまだありません ($REPO)。"
    return 1
  fi

  # アセットを選ぶ: kouun-<tag>.tar.gz → *.tar.gz → *.zip → 最初のアセット
  local assets asset=""
  assets="$(gh release view "$TAG" -R "$REPO" --json assets --jq '.assets[].name' 2>/dev/null || true)"
  if [[ -z "$assets" ]]; then
    echo "[情報] Release '$TAG' にアセットがありません。"
    return 1
  fi
  while IFS= read -r a; do
    [[ -n "$a" ]] || continue
    if [[ "$a" == "kouun-${TAG}.tar.gz" ]]; then asset="$a"; break; fi
  done <<< "$assets"
  if [[ -z "$asset" ]]; then
    while IFS= read -r a; do
      [[ -n "$a" ]] || continue
      case "$a" in
        *.tar.gz|*.tgz) asset="$a"; break ;;
      esac
    done <<< "$assets"
  fi
  if [[ -z "$asset" ]]; then
    while IFS= read -r a; do
      [[ -n "$a" ]] || continue
      case "$a" in
        *.zip) asset="$a"; break ;;
      esac
    done <<< "$assets"
  fi
  if [[ -z "$asset" ]]; then
    asset="$(echo "$assets" | head -n 1)"
  fi
  if [[ -z "$asset" ]]; then
    echo "[情報] ダウンロード可能なアセットが見つかりません。"
    return 1
  fi

  local dl_dir tmp_dir src dest
  dl_dir="$(mktemp -d "${TMPDIR:-/tmp}/kouun-dl.XXXXXX")"
  tmp_dir="$dl_dir/extract"
  mkdir -p "$tmp_dir"

  echo "[情報] Release '$TAG' ($REPO) から $asset をダウンロードします ..."
  if ! gh release download "$TAG" -R "$REPO" -p "$asset" -D "$dl_dir" --clobber; then
    echo "[注意] ダウンロードに失敗しました: $asset"
    rm -rf "$dl_dir"
    return 1
  fi
  local archive="$dl_dir/$asset"
  if [[ ! -f "$archive" ]]; then
    echo "[注意] ダウンロードしたファイルが見つかりません: $archive"
    rm -rf "$dl_dir"
    return 1
  fi

  # 展開（tar.gz / tgz / zip に対応）
  case "$asset" in
    *.tar.gz|*.tgz)
      if ! tar -xzf "$archive" -C "$tmp_dir"; then
        echo "[注意] tar.gz の展開に失敗しました: $asset"
        rm -rf "$dl_dir"
        return 1
      fi
      ;;
    *.zip)
      if command -v unzip >/dev/null 2>&1; then
        if ! unzip -q "$archive" -d "$tmp_dir"; then
          echo "[注意] zip の展開に失敗しました: $asset"
          rm -rf "$dl_dir"
          return 1
        fi
      elif command -v python3 >/dev/null 2>&1; then
        if ! python3 -m zipfile -e "$archive" "$tmp_dir"; then
          echo "[注意] zip の展開に失敗しました: $asset"
          rm -rf "$dl_dir"
          return 1
        fi
      else
        echo "[注意] unzip が見つからないため zip を展開できません。"
        rm -rf "$dl_dir"
        return 1
      fi
      ;;
    *)
      echo "[注意] 未対応のアーカイブ形式です: $asset"
      rm -rf "$dl_dir"
      return 1
      ;;
  esac

  # バンドルのルート（config.json のあるフォルダ）を探す
  if bundle_complete "$tmp_dir"; then
    src="$tmp_dir"
  else
    src="$(find "$tmp_dir" -maxdepth 3 -name config.json -type f 2>/dev/null | head -n 1 | xargs -I{} dirname {} 2>/dev/null || true)"
  fi
  if [[ -z "$src" ]] || ! bundle_complete "$src"; then
    echo "[注意] 展開したアーカイブに完全なバンドル (config.json / tokenizer.json / 重み) が見つかりませんでした。"
    rm -rf "$dl_dir"
    return 1
  fi

  dest="$(release_dir_for_tag "$TAG")"
  mkdir -p "$dest"
  # 既存の古い重み・ファイルを残さないよう、dest を一度空にしてからコピー
  rm -rf "${dest:?}/"*
  cp -R "$src"/. "$dest"/
  rm -rf "$dl_dir"

  if ! bundle_complete "$dest"; then
    echo "[注意] 展開後のバンドルが不完全です: $dest"
    return 1
  fi
  echo "[OK] Release '$TAG' を $dest に展開しました"
  BUNDLE_DIR="$dest"
  return 0
}

# ---------------------------------------------------------------------------
# ローカルミニデモ（従来のフォールバック）
# ---------------------------------------------------------------------------
run_local_demo() {
  echo ""
  echo "== ローカルミニデモにフォールバックします（tiny model 30 step）=="
  local OUT="outputs/demo"
  local DATA="$OUT/corpus/mini_corpus.txt"
  mkdir -p "$OUT/corpus"

  cat > "$DATA" <<'EOF'
## 指示
こんにちは。
## 回答
こんにちは！今日はいい天気ですね。

## 指示
おはようございます。
## 回答
おはようございます。今日も元気にいきましょう。

## 指示
おやすみなさい。
## 回答
おやすみなさい。いい夢を見てくださいね。

## 指示
ありがとうございます。
## 回答
どういたしまして。またいつでも聞いてください。

## 指示
日本の首都はどこですか？
## 回答
日本の首都は東京です。

## 指示
富士山の高さはどのくらいですか？
## 回答
富士山の高さは3776メートルです。

## 指示
1たす1はいくつですか？
## 回答
1たす1は2です。

## 指示
1週間は何日ですか？
## 回答
1週間は7日です。

## 指示
季節はいくつありますか？
## 回答
季節は春、夏、秋、冬の4つあります。

## 指示
あなたの名前は何ですか？
## 回答
私は孤雲LLM 0.05Bです。日本語と英語とコードを少し話せます。

## 指示
孤雲LLMとは何ですか？
## 回答
孤雲LLMは、Mamba-2とAttentionを組み合わせたハイブリッド構造の言語モデルです。3層のSSMのあとに1層のAttentionを置き、すべての層にDeepSeekMoEを配置しています。

## 指示
自己紹介してください。
## 回答
はじめまして。私は孤雲LLM 0.05Bです。日本語と英語、それにPythonとJavaScriptを少し話せます。

## 指示
京都でおすすめの場所はどこですか？
## 回答
京都なら清水寺がおすすめです。秋の紅葉がとてもきれいです。

## 指示
Pythonとは何ですか？
## 回答
Pythonは読みやすく書きやすいプログラミング言語で、AIやデータ分析、Web開発によく使われます。

## Instruction
What is the capital of Japan?
## Response
The capital of Japan is Tokyo.

## Instruction
Hello!
## Response
Hello! How can I help you today?

## Instruction
Thank you.
## Response
You are welcome! Let me know if you need anything else.

## Instruction
What is Python?
## Response
Python is a programming language that is easy to read and write. It is often used for AI, data analysis, and web development.

## Instruction
Write a Python function named `add` that adds two numbers.
## Response
```python
def add(a, b):
    return a + b
```

孤雲LLMは小さいながらも、日本語と英語とプログラミングコードを学ぶように作られた言語モデルです。4つの層のうち3つはMamba-2の状態空間モデルで、残りの1つはAttentionです。

京都には四季があります。春は桜が咲き、夏は川床が涼しく、秋は紅葉が山を染め、冬は雪化粧した寺社が見られます。

朝早く起きると、空気がすんでいて気持ちがいいです。まずコップ一杯の水を飲み、窓を開けて深呼吸をします。

Kouun LLM is a small language model that learns Japanese, English, and code. It has four layers: three Mamba-2 state space layers and one attention layer.
EOF

  echo "== 1/4 トークナイザ学習 (Byte-level BPE, vocab 上限 1024) =="
  "$PY" scripts/train_tokenizer.py --data "$DATA" --out "$OUT/tokenizer.json" --vocab-size 1024

  echo ""
  echo "== 2/4 極小学習 (tiny model: d_model=64, 30 steps, 保存先 $OUT) =="
  "$PY" scripts/train.py --data "$DATA" --tokenizer "$OUT/tokenizer.json" --out "$OUT" \
    --tiny-model --vocab-size auto \
    --steps 30 --seq-len 64 --micro-batch 2 --grad-accum 1 \
    --warmup-steps 3 --lr 5e-3 --save-every 0 --log-every 5 --seed 20261223

  echo ""
  echo "== 3/4 chat.py 動作確認 (非対話: greedy 32 tokens) =="
  "$PY" scripts/chat.py --bundle "$OUT" --mode qa_ja --prompt "こんにちは。" --max-new-tokens 32 --temperature 0

  echo ""
  echo "== 4/4 完了 =="
  echo "ミニ demo の成果物: $OUT/"
  echo "対話 CLI で話しかける:"
  echo "  source .venv/bin/activate"
  echo "  python scripts/chat.py --bundle $OUT"
  echo ""
  echo "本格学習は README.md の「本格的な学習」を参照してください。"
}

# ===========================================================================
# メイン
# ===========================================================================
if [[ "$FORCE_LOCAL_DEMO" -eq 1 ]]; then
  run_local_demo
  exit 0
fi

if [[ "$FORCE_FETCH" -eq 1 ]]; then
  echo "[--fetch] Release '$TAG' ($REPO) から完成品を取り直します ..."
  if try_fetch_release; then
    run_chat "$BUNDLE_DIR"
  fi
  echo "[情報] Release からの取得に失敗したため、ローカルの完成品を確認します ..."
  for cand in "${LOCAL_CANDIDATES[@]}"; do
    if bundle_complete "$cand"; then
      run_chat "$cand"
    fi
  done
  run_local_demo
  exit 0
fi

# 1) ローカルに完成品があれば即起動
for cand in "${LOCAL_CANDIDATES[@]}"; do
  if bundle_complete "$cand"; then
    echo "[OK] ローカルに完成品バンドルがあります: $cand"
    run_chat "$cand"
  fi
done

# 2) Release から取得 → 即起動
echo "[情報] ローカルに完成品が無いので GitHub Release '$TAG' ($REPO) を確認します ..."
if try_fetch_release; then
  run_chat "$BUNDLE_DIR"
fi

# 3) フォールバック: ローカルミニデモ
run_local_demo
