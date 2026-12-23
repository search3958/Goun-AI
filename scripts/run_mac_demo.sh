#!/usr/bin/env bash
# =============================================================================
# 孤雲LLM (Goun-AI) — Mac 上のミニ demo（1 コマンドで最後まで）
#   ミニコーパス作成 → トークナイザ学習 → 極小学習 (tiny model) → chat.py 動作確認
#   実行: ./scripts/run_mac_demo.sh
#   ※ 本格学習は README.md の手順で scripts/train.py を直接使ってください。
# =============================================================================
set -euo pipefail

cd "$(dirname "$0")/.."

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

OUT="outputs/demo"
DATA="$OUT/corpus/mini_corpus.txt"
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
