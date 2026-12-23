#!/usr/bin/env bash
# =============================================================================
# 孤雲LLM (Goun-AI) — 完成品バンドルを軽量アーカイブにして GitHub Release へ配布
#
#   使い方:
#     ./scripts/publish_release.sh [tag] [bundle_dir]
#     （既定: tag=latest, bundle_dir=outputs/kouun-0.05b）
#
#   やること:
#     1. bundle_dir の config.json / tokenizer.json / 重み (model.safetensors か
#        pytorch_model.bin) / metadata.json / training_log.json (あれば) を
#        outputs/releases/kouun-<tag>.tar.gz にまとめる
#     2. gh がサインイン済みなら、Private リポジトリ search3958/Goun-AI に
#        Release を作成 (無ければ) し、--clobber で上書きアップロードする
#     3. gh が無い / 未サインインなら、手で実行するコマンドを表示する
#
#   ※ 重み本体は絶対に git commit しません（.gitignore 済み）。
#      配布は GitHub Release のアセットとして行います。
#   ※ ファイルサイズを表示し、FP32 で大きい場合は --final-save-dtype float16
#      （0.05B なら約 69MB）のヒントを出します。
#
#   オプション:
#     --tag <tag>        リリースのタグ (既定: latest)
#     --bundle <dir>     配布するバンドルのフォルダ (既定: outputs/kouun-0.05b)
#     --repo <owner/repo> 対象リポジトリ (既定: git remote origin から自動判定)
#     --no-upload        アーカイブ作成だけしてアップロードしない
#     --dry-run          実行する gh コマンドを表示するだけ（アップロードしない）
#     -h, --help         このヘルプ
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

# ---------------------------------------------------------------------------
# 既定値
# ---------------------------------------------------------------------------
TAG="latest"
BUNDLE_DIR="outputs/kouun-0.05b"
REPO=""
NO_UPLOAD=0
DRY_RUN=0
DEFAULT_REPO="search3958/Goun-AI"
DIST_DIR="${DIST_DIR:-outputs/releases}"
WEIGHT_WARN_BYTES=$(( 100 * 1024 * 1024 ))   # 100 MiB (git のファイル上限)

usage() {
  cat <<'EOF'
孤雲LLM (Goun-AI) — GitHub Release 配布スクリプト

使い方:
  ./scripts/publish_release.sh [tag] [bundle_dir]
  ./scripts/publish_release.sh --tag <tag> --bundle <dir>
  ./scripts/publish_release.sh --help

既定値:
  tag         = latest
  bundle_dir  = outputs/kouun-0.05b

やること:
  1. bundle_dir から config.json / tokenizer.json / model.safetensors (または .bin) /
     metadata.json / training_log.json (あれば) を選び、outputs/releases/kouun-<tag>.tar.gz にまとめる
  2. gh がサインイン済みなら Release を作成 (無ければ) して --clobber でアップロード
  3. gh が無い・未サインインなら、手動で実行するコマンドを表示
  4. ファイルサイズを表示し、FP32 で大きい場合は float16 保存のヒントを出す

オプション:
  --tag <tag>          リリースのタグ (既定: latest)
  --bundle <dir>       配布するバンドルのフォルダ (既定: outputs/kouun-0.05b)
  --repo <owner/repo>  対象リポジトリ (既定: git remote origin から自動判定 / なければ search3958/Goun-AI)
  --no-upload          アーカイブ作成だけしてアップロードしない
  --dry-run            アップロード予定のコマンドを表示するだけ
  -h, --help           このヘルプ

例:
  ./scripts/publish_release.sh
  ./scripts/publish_release.sh latest outputs/kouun-0.05b
  ./scripts/publish_release.sh v0.1 outputs/kouun-0.05b --dry-run

※ 重み本体は絶対に git commit しません（.gitignore 済み）。配布は Release のアセットで行います。
EOF
}

die() {
  echo "[エラー] $*" >&2
  echo "  ./scripts/publish_release.sh --help で使い方を確認してください。" >&2
  exit 1
}

# ---------------------------------------------------------------------------
# 引数解析
# ---------------------------------------------------------------------------
POSITIONAL=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --tag)   [[ $# -ge 2 ]] || die "--tag には値が必要です"; TAG="$2"; shift ;;
    --tag=*) TAG="${1#*=}" ;;
    --bundle) [[ $# -ge 2 ]] || die "--bundle には値が必要です"; BUNDLE_DIR="$2"; shift ;;
    --bundle=*) BUNDLE_DIR="${1#*=}" ;;
    --repo)   [[ $# -ge 2 ]] || die "--repo には値が必要です"; REPO="$2"; shift ;;
    --repo=*) REPO="${1#*=}" ;;
    --no-upload) NO_UPLOAD=1 ;;
    --dry-run)   DRY_RUN=1 ;;
    -*) die "未知のオプション: $1" ;;
    *) POSITIONAL+=("$1") ;;
  esac
  shift
done

if [[ ${#POSITIONAL[@]} -ge 1 ]]; then TAG="${POSITIONAL[0]}"; fi
if [[ ${#POSITIONAL[@]} -ge 2 ]]; then BUNDLE_DIR="${POSITIONAL[1]}"; fi
if [[ ${#POSITIONAL[@]} -gt 2 ]]; then die "位置引数が多すぎます: ${POSITIONAL[*]} (使い方: publish_release.sh [tag] [bundle_dir])"; fi

[[ -n "$TAG" ]] || die "tag が空です"

# リポジトリ名: --repo > git remote origin > 既定
if [[ -z "$REPO" ]]; then
  REMOTE_URL="$(git config --get remote.origin.url 2>/dev/null || true)"
  case "$REMOTE_URL" in
    git@github.com:*)       REPO="${REMOTE_URL#git@github.com:}"; REPO="${REPO%.git}" ;;
    https://github.com/*)   REPO="${REMOTE_URL#https://github.com/}"; REPO="${REPO%.git}" ;;
    ssh://git@github.com/*) REPO="${REMOTE_URL#ssh://git@github.com/}"; REPO="${REPO%.git}" ;;
  esac
  if [[ -z "$REPO" ]]; then REPO="$DEFAULT_REPO"; fi
fi

# ---------------------------------------------------------------------------
# バンドルの検証
# ---------------------------------------------------------------------------
[[ -d "$BUNDLE_DIR" ]] || die "バンドルフォルダがありません: $BUNDLE_DIR （先に学習するか、タグ/フォルダを指定してください）"
BUNDLE_DIR="${BUNDLE_DIR%/}"

WEIGHT_FILE=""
if [[ -f "$BUNDLE_DIR/model.safetensors" ]]; then
  WEIGHT_FILE="model.safetensors"
elif [[ -f "$BUNDLE_DIR/pytorch_model.bin" ]]; then
  WEIGHT_FILE="pytorch_model.bin"
else
  die "重みがありません: $BUNDLE_DIR/model.safetensors または pytorch_model.bin"
fi

for req in config.json tokenizer.json; do
  [[ -f "$BUNDLE_DIR/$req" ]] || die "必須ファイルがありません: $BUNDLE_DIR/$req"
done

if [[ -f "$BUNDLE_DIR/metadata.json" ]]; then
  echo "[OK] metadata.json を確認しました"
else
  echo "[注意] metadata.json がありません（配布には含めずに続行します）"
fi

# 同梱するファイル一覧（あるものだけ）
INCLUDE=("config.json" "tokenizer.json" "$WEIGHT_FILE")
for opt in metadata.json training_log.json training_log_template.json; do
  if [[ -f "$BUNDLE_DIR/$opt" ]]; then INCLUDE+=("$opt"); fi
done

# ---------------------------------------------------------------------------
# サイズ表示 + FP16 ヒント
# ---------------------------------------------------------------------------
human_size() {
  local bytes="$1"
  awk -v b="$bytes" 'BEGIN {
    if (b >= 1024*1024*1024) printf "%.1f GB", b/1024/1024/1024;
    else if (b >= 1024*1024) printf "%.1f MB", b/1024/1024;
    else if (b >= 1024) printf "%.1f KB", b/1024;
    else printf "%d B", b;
  }'
}
file_bytes() {
  if stat -f%z "$1" >/dev/null 2>&1; then stat -f%z "$1"; else stat -c%s "$1"; fi
}

WEIGHT_BYTES="$(file_bytes "$BUNDLE_DIR/$WEIGHT_FILE")"
echo ""
echo "===== 配布するバンドル ====="
echo "  bundle: $BUNDLE_DIR"
echo "  tag   : $TAG"
echo "  repo  : $REPO"
for f in "${INCLUDE[@]}"; do
  b="$(file_bytes "$BUNDLE_DIR/$f")"
  printf "  %-28s %12s bytes  (%s)\n" "$f" "$b" "$(human_size "$b")"
done

# metadata.json から保存 dtype を読む（取れなくても続行）
SAVED_DTYPE=""
if [[ -f "$BUNDLE_DIR/metadata.json" ]]; then
  SAVED_DTYPE="$(python3 - "$BUNDLE_DIR/metadata.json" <<'PY' 2>/dev/null || true
import json, sys
try:
    d = json.load(open(sys.argv[1], encoding="utf-8"))
except Exception:
    sys.exit(0)
dt = (d.get("precision") or {}).get("saved_weight_dtype")
if not dt:
    wf = d.get("weight_files") or {}
    for v in wf.values():
        if isinstance(v, dict) and v.get("saved_dtype"):
            dt = v["saved_dtype"]; break
print(dt or "")
PY
)"
fi

if [[ -n "$SAVED_DTYPE" ]]; then
  echo "  保存 dtype: $SAVED_DTYPE"
fi

# ヒント: FP32 で大きい / 100MB 超のとき
NEED_HINT=0
if [[ "$WEIGHT_BYTES" -ge "$WEIGHT_WARN_BYTES" ]]; then NEED_HINT=1; fi
if [[ "$SAVED_DTYPE" == "float32" && "$WEIGHT_BYTES" -ge $(( 20 * 1024 * 1024 )) ]]; then NEED_HINT=1; fi
if [[ "$NEED_HINT" -eq 1 ]]; then
  echo ""
  echo "[ヒント] 重み ($WEIGHT_FILE) が $(human_size "$WEIGHT_BYTES") あります。"
  echo "  学習時に --final-save-dtype float16 を付けると 0.05B は約 69MB になり、"
  echo "  GitHub の 100MB ファイル制限を余裕で回避できます（例: train.py ... --final-save-dtype float16）。"
  echo "  ※ GitHub Release のアセット上限は 1 ファイル 2GB なので、URL 配布自体はそのまま可能です。"
fi

# ---------------------------------------------------------------------------
# tar.gz 作成
# ---------------------------------------------------------------------------
mkdir -p "$DIST_DIR"
ARCHIVE="$DIST_DIR/kouun-${TAG}.tar.gz"
echo ""
echo "== アーカイブ作成: $ARCHIVE =="
COPYFILE_DISABLE=1 tar -czf "$ARCHIVE" -C "$BUNDLE_DIR" "${INCLUDE[@]}"
ARCHIVE_BYTES="$(file_bytes "$ARCHIVE")"
echo "[OK] $ARCHIVE  ($ARCHIVE_BYTES bytes / $(human_size "$ARCHIVE_BYTES"))"
echo "  中身:"
tar -tzf "$ARCHIVE" | sed 's/^/    /'

# 安全確認: 重みが git の管理下に入っていないか（入っていたら警告）
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  TRACKED="$(git ls-files -- "$BUNDLE_DIR/$WEIGHT_FILE" 2>/dev/null || true)"
  if [[ -n "$TRACKED" ]]; then
    echo ""
    echo "[警告] $BUNDLE_DIR/$WEIGHT_FILE が git の管理下にあります！重みは絶対に git commit しないでください。"
    echo "        git rm --cached \"$BUNDLE_DIR/$WEIGHT_FILE\" で外し、.gitignore の outputs/ を維持してください。"
  else
    echo "[OK] 重みは git 管理外です（git commit しません / .gitignore 済み）"
  fi
fi

# ---------------------------------------------------------------------------
# GitHub Release へアップロード
# ---------------------------------------------------------------------------
print_manual_commands() {
  echo ""
  echo "手動でアップロードする場合のコマンド:"
  echo "  gh release view $TAG -R $REPO || gh release create $TAG -R $REPO --title \"孤雲LLM $TAG\" --notes \"孤雲LLM 軽量バンドル (config/tokenizer/weights/metadata)\""
  echo "  gh release upload $TAG \"$ARCHIVE\" -R $REPO --clobber"
  echo "  gh release view $TAG -R $REPO --web"
}

if [[ "$NO_UPLOAD" -eq 1 ]]; then
  echo ""
  echo "[--no-upload] アーカイブ作成のみ完了しました（アップロードしません）。"
  print_manual_commands
  exit 0
fi

GH_OK=0
if command -v gh >/dev/null 2>&1; then
  if gh auth status >/dev/null 2>&1 || [[ -n "${GH_TOKEN:-}${GITHUB_TOKEN:-}" ]]; then
    GH_OK=1
  fi
fi

if [[ "$GH_OK" -ne 1 ]]; then
  echo ""
  echo "[情報] gh が無いかサインインされていません（gh auth login でサインインできます）。"
  print_manual_commands
  exit 0
fi

RELEASE_NOTES="孤雲LLM 軽量バンドル ($(basename "$BUNDLE_DIR")): config.json / tokenizer.json / $WEIGHT_FILE / metadata.json。Mac 側は ./scripts/run_mac_demo.sh でそのまま取得・起動できます。"

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo ""
  echo "[dry-run] 次のコマンドを実行予定です（実際にはアップロードしません）:"
  echo "  gh release view $TAG -R $REPO || gh release create $TAG -R $REPO --title \"孤雲LLM $TAG\" --notes \"$RELEASE_NOTES\" --latest"
  echo "  gh release upload $TAG \"$ARCHIVE\" -R $REPO --clobber"
  exit 0
fi

echo ""
echo "== GitHub Release ($REPO $TAG) にアップロード =="
if gh release view "$TAG" -R "$REPO" >/dev/null 2>&1; then
  echo "[OK] 既存の Release '$TAG' を使います（アセットを --clobber で上書き）"
else
  echo "[情報] Release '$TAG' が無いので作成します"
  CREATE_ARGS=(gh release create "$TAG" -R "$REPO" --title "孤雲LLM $TAG" --notes "$RELEASE_NOTES")
  if [[ "$TAG" == "latest" ]]; then CREATE_ARGS+=(--latest); fi
  "${CREATE_ARGS[@]}"
fi

gh release upload "$TAG" "$ARCHIVE" -R "$REPO" --clobber
echo "[OK] アップロード完了: $ARCHIVE"

URL="$(gh release view "$TAG" -R "$REPO" --json url --jq .url 2>/dev/null || true)"
if [[ -n "$URL" ]]; then
  echo "  Release URL: $URL"
fi
echo ""
echo "Mac 側では次の 1 コマンドで取得＆起動できます:"
echo "  ./scripts/run_mac_demo.sh            # 既定 tag=latest"
if [[ "$TAG" != "latest" ]]; then
  echo "  ./scripts/run_mac_demo.sh --tag $TAG"
fi
