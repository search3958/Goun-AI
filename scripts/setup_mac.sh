#!/usr/bin/env bash
# =============================================================================
# 孤雲LLM (Goun-AI) — Mac ワンコマンドセットアップ
#   ./scripts/setup_mac.sh
#   ・Python 3.10+ の確認（無ければ Homebrew での入れ方を表示）
#   ・.venv 作成 → pip install -r requirements.txt
#   ・MPS (Apple Silicon の GPU 加速) が使えるか確認
# Apple Silicon / Intel Mac どちらでも動きます。
# =============================================================================
set -euo pipefail

cd "$(dirname "$0")/.."
ROOT="$(pwd)"
echo "== 孤雲LLM (Goun-AI) Mac セットアップ =="
echo "repo : $ROOT"
echo "OS   : $(uname -s) $(uname -r)  /  arch: $(uname -m)"
echo ""

# ---- 1) Python 3.10+ を探す ----
find_python() {
  local cand
  for cand in python3.13 python3.12 python3.11 python3.10 python3; do
    if command -v "$cand" >/dev/null 2>&1; then
      if "$cand" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
        echo "$cand"
        return 0
      fi
    fi
  done
  return 1
}

PY="$(find_python || true)"
if [[ -z "${PY:-}" ]]; then
  echo "[!] Python 3.10 以上が見つかりませんでした。"
  echo ""
  echo "    次のどちらかで Python を入れてから、もう一度 ./scripts/setup_mac.sh を実行してください:"
  echo "      A) Homebrew がある場合:   brew install python@3.12"
  echo "      B) Homebrew が無い場合:"
  echo "           /bin/bash -c \"\$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)\""
  echo "           → その後: brew install python@3.12"
  echo "      C) python.org のインストーラ: https://www.python.org/downloads/macos/"
  echo ""
  echo "    (すでに python3 がある場合は「python3 --version」で 3.10 以上か確認してください)"
  exit 1
fi
echo "[OK] Python: $("$PY" --version 2>&1)  ($PY)"
echo ""

# ---- 2) .venv 作成 ----
if [[ ! -d .venv ]]; then
  echo "== .venv を作成します =="
  "$PY" -m venv .venv
else
  echo "[OK] 既存の .venv を使います"
fi
# shellcheck disable=SC1091
source .venv/bin/activate
echo "python (venv): $(command -v python)  $("python" --version)"
echo ""

# ---- 3) pip install -r requirements.txt ----
python -m pip install --upgrade pip
echo "== 必要パッケージをインストールします (requirements.txt) =="
echo "   初回は torch などのダウンロードで数分かかることがあります ..."
if ! python -m pip install -r requirements.txt; then
  if [[ "$(uname -s)" == "Darwin" && "$(uname -m)" == "x86_64" ]]; then
    echo ""
    echo "[!] 通常インストールに失敗しました。Intel Mac 向けに torch==2.2.2 で再試行します ..."
    python -m pip install "torch==2.2.2" "numpy<2"
    python -m pip install "tokenizers>=0.15,<1.0" safetensors tqdm datasets
  else
    echo ""
    echo "[!] pip install に失敗しました。上のエラーを確認してください（ネットワーク接続など）。"
    exit 1
  fi
fi
echo ""

# ---- 4) 加速確認 ----
echo "== 動作確認 =="
python -c "import torch; print('MPS:', torch.backends.mps.is_available())"
python - <<'PY'
import sys
print("python     :", sys.version.split()[0])
for name in ("torch", "tokenizers", "safetensors", "numpy", "tqdm", "datasets"):
    try:
        m = __import__(name)
        print(f"{name:11s}:", getattr(m, "__version__", "OK"))
    except Exception as e:  # noqa: BLE001
        print(f"{name:11s}: なし ({type(e).__name__})")
PY
echo ""
if python -c "import torch, sys; sys.exit(0 if torch.backends.mps.is_available() else 1)"; then
  echo "[OK] MPS (Apple Silicon GPU / macOS の Metal) が使えます → 学習は自動で MPS を使います。"
else
  echo "[情報] MPS が使えない環境です → CPU で動きます（Linux / Intel Mac など。少し遅いですが動作します）。"
fi
echo ""
echo "セットアップ完了！次は:"
echo "  1) まず動作確認（ミニコーパスで 1 コマンド demo）:"
echo "       ./scripts/run_mac_demo.sh"
echo "  2) 対話 CLI を試す:"
echo "       source .venv/bin/activate"
echo "       python scripts/chat.py --bundle outputs/demo"
echo "  3) 本格的に学習する手順は README.md を見てください。"
