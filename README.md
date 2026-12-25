# 孤雲LLM (Goun-AI)

Mamba-2 (SSD) + GQA Attention (RoPE / QK-Norm / attention sink) + DeepSeekMoE + MTP 1段 を組み合わせた
ハイブリッド言語モデル「孤雲LLM」の学習・推論リポジトリです。
**Mac (Apple Silicon の MPS / Intel の CPU)** と **Kaggle の GPU T4×2 (DDP で 2 枚同時使用)** の両方に対応しています。

- モデル規模プリセット: `0.1b`（v5 既定: 12 層, vocab 16,384 で総 ~74M / active ~39M） / `0.05b` / `0.25b`（v8 主役: 20 層, d=768, vocab 16,384 で総 ~254M / active ~121M） / `0.5b`（v8 調整: 20 層, d=1024, ff=448, vocab 16,384 で総 ~496M / active ~221M） / `1.5b` / `3b` / `6b` / `7b`
- 学習データ: ローカルファイル (`.txt` / `.jsonl` / `.csv` / `.parquet` ...) と Hugging Face `datasets` のストリーミングに両対応
- 精度: T4 では FP16 autocast + GradScaler、BF16 対応 GPU は BF16、Mac は FP32（router / norm / sink / SSM 統計は常に FP32）
- 高速化: GPU 常駐トークンサンプラー / fused AdamW / MoE `capacity` 固定 shape dispatch (`--moe-mode capacity`) / `--compile` / `--mix` 比率上限
- 推論: Attention KV + Mamba-2 conv/SSM 状態キャッシュ (`generate_cached`, `chat.py` が自動使用。`--no-cache` で従来の全系列 forward)
- TPU: `--backend tpu` (torch_xla, `xm.xla_device()`, bf16, `xm.optimizer_step`, `--moe-mode capacity`) と `scripts/kaggle_train_tpu.sh`（※実 TPU 環境では未実走。CPU 検証済み）

---

## 0. 理想ワークフロー: Kaggle で学習＆テスト → GitHub Release → Mac は一発起動

変更を加えるたびの 1 周は、この 3 コマンドで完結します。

```bash
# ① Kaggle (GPU T4 x2) — コーパス取得 → トークナイザ → DDP 学習 → 推論スモークテスト → tar.gz 作成
./scripts/kaggle_train_t4x2.sh

# ② GitHub Release (Private: search3958/Goun-AI) — 完成品を軽量 tar.gz にしてアップロード／上書き
./scripts/publish_release.sh latest outputs/kouun-0.05b

# ③ Mac — ローカルに完成品があれば即 chat.py / 無ければ Release から取得＆展開して即 chat.py
./scripts/run_mac_demo.sh
```

```
Kaggle (T4×2)
  ./scripts/kaggle_train_t4x2.sh   →  outputs/kouun-0.05b/ (config.json / tokenizer.json / model.safetensors / metadata.json / training_log.json)
        │
        ▼
GitHub Release (Private: search3958/Goun-AI)
  ./scripts/publish_release.sh     →  outputs/releases/kouun-latest.tar.gz を作成し gh release upload --clobber
        │
        ▼
Mac
  ./scripts/run_mac_demo.sh        →  完成品をそのまま chat.py で起動（--fetch / --local-demo / --tag <tag> 対応）
```

- **重み本体は絶対に git commit しません**（`.gitignore` の `outputs/` / `*.safetensors` / `*.bin` で除外）。完成品は GitHub Release のアセットとして配布します。
- **FP16 保存（0.05B 約 69MB）と GitHub 100MB 制限回避**: 学習中は FP32 で計算し、保存時だけ `--final-save-dtype float16` に落とすと、語彙 32768 の 0.05B は約 69MB になります（FP32 だと約 138MB あり、git の 1 ファイル 100MB 制限に引っかかるサイズ）。git には一切入れず Release アセット（上限 2GB/ファイル）にするので、100MB 制限を気にせず配れます。
- Kaggle の無料枠を節約するため、`kaggle_train_t4x2.sh` は既定で `PROFILE=starter` / `STEPS=6000` / `TIME_LIMIT=1200`（20 分で安全停止＆チェックポイント保存）/ `FINAL_SAVE_DTYPE=float16` / `VOCAB_SIZE=16384` / `MICRO_BATCH=24` / `GRAD_ACCUM=1` / `XUEXI_MAX_RATIO=0.05`（xuexi-data-1 の比率上限）/ `LR_SCHEDULE=wsd` / `OPTIMIZER=adamw` / `BETA2=0.95` / `Z_LOSS=1e-4` / `EMA=1` / `FINAL_MIX=oasst_ja,wiki_ja` に区切ります。もう一度実行すると既存の重みから `--resume` で続きを学習します。
- `publish_release.sh` は `gh` がサインイン済みなら Private リポジトリに Release を作成／上書きアップロードします（`gh` が無い・未サインインなら手で実行するコマンドを表示）。ファイルサイズを表示し、FP32 で大きいときは `--final-save-dtype float16` のヒントも出します。

---

## 1. Mac での最短手順（コピペ用）

### 一発起動（`./start.sh`）— セットアップ〜本格学習〜対話 CLI まで 1 コマンド

```bash
git pull && chmod +x start.sh && ./start.sh
```

`./start.sh` は下の 5 ステップを順に自動実行し、学習が終わったらそのまま対話 CLI（`scripts/chat.py`）を開きます。

1. **環境セットアップ** — `.venv/` が無ければ `./scripts/setup_mac.sh` を実行 → `.venv` を有効化 → MPS 検出を表示
2. **学習データ準備** — `data/corpus/manifest.json` が無ければ `prepare_corpus.py --profile starter`（約150MB・8ソース）で取得。`~/Downloads/xuexi-data-1`（または `./xuexi-data-1`・`./data/xuexi-data-1`）があり `data/xuexi_clean.jsonl` が無ければ `clean_xuexi.py` で掃除して学習データに追加（無ければスキップして正常続行）
3. **トークナイザ学習** — `outputs/kouun-0.05b/tokenizer.json` が無ければ `train_tokenizer.py --vocab-size 32768`
4. **本格学習** — `train.py ... --preset 0.05b --vocab-size auto --steps 1000 --seq-len 256 --micro-batch 4 --save-every 200`（Mac の 8〜16GB メモリ向け既定値）
   - 完了済み（`status=completed`）ならスキップして対話 CLI へ / 途中チェックポイントだけなら `--resume` で残りの step 数を再開 / `--retrain` で最初から / `--chat-only` で即チャット
5. **対話 CLI** — `exec python scripts/chat.py --bundle outputs/kouun-0.05b`

よく使うオプション:

```bash
./start.sh --profile standard --steps 2000   # データ多め (~750MB)・学習長め
./start.sh --chat-only                       # 学習済みモデルで対話だけ開く
./start.sh --retrain                         # 学習を最初からやり直す
./start.sh --dry-run                         # 実行予定のコマンドを確認するだけ（何も変更しない）
./start.sh --help                            # 全オプション・環境変数の一覧
```

環境変数でも指定可（コマンドライン引数が優先）: `PROFILE`, `PRESET`（既定 `0.05b`）, `STEPS`, `VOCAB_SIZE`, `SEQ_LEN`, `MICRO_BATCH`, `SAVE_EVERY`, `OUT_DIR`（既定 `outputs/kouun-<preset>`）。

### 手動で 1 ステップずつ実行する場合

```bash
git clone https://github.com/search3958/Goun-AI.git
cd Goun-AI
./scripts/setup_mac.sh          # ツールのインストール（.venv 作成・pip install・MPS 確認）
./scripts/run_mac_demo.sh       # 完成品があれば即 chat.py / 無ければ Release 取得 → ミニ demo フォールバック
source .venv/bin/activate
python scripts/chat.py --bundle outputs/demo   # 対話 CLI で話しかける
```

### `scripts/setup_mac.sh` がやること

1. Python 3.10 以上を確認（無ければ Homebrew での入れ方を表示：`brew install python@3.12`）
2. `.venv` を作成して有効化
3. `pip install --upgrade pip && pip install -r requirements.txt`
   （`torch` / `tokenizers` / `safetensors` / `numpy` / `tqdm` / `datasets`）
4. `python -c "import torch; print('MPS:', torch.backends.mps.is_available())"` で加速確認

> Intel Mac で最新 torch のインストールに失敗した場合は、スクリプトが自動で `torch==2.2.2` にフォールバックします。
> 手動で入れる場合は同じコマンドを自分で実行しても OK です。

### 即起動 (`scripts/run_mac_demo.sh`) がやること

`./scripts/run_mac_demo.sh` は次の順に動きます。

1. **ローカルに完成品があれば即起動** — `outputs/kouun-0.05b/`（または `outputs/latest/`）に `config.json` + `tokenizer.json` + 重み (`model.safetensors` / `pytorch_model.bin`) が揃っていれば、すぐ `scripts/chat.py --bundle <そのフォルダ>` を起動します。
2. **無ければ Release から取得して即起動** — `gh` がサインイン済みで Private リポジトリ `search3958/Goun-AI` に Release（既定タグ `latest`）があれば、`kouun-latest.tar.gz`（無ければ `.tar.gz` / `.zip`）をダウンロード＆展開して `outputs/latest/` に置き、そのまま `chat.py` を起動します（`--tag <tag>` なら `outputs/release-<tag>/`）。
3. **Release が未公開・オフライン・`gh` 未設定のときだけ**、従来のローカルミニデモ（`outputs/demo/` に極小モデル `d_model=64` を 30 step 学習 → `chat.py` で動作確認）にフォールバックします。

```bash
./scripts/run_mac_demo.sh                 # 完成品があれば即対話 / 無ければ Release → ミニデモ
./scripts/run_mac_demo.sh --fetch         # ローカルにあっても Release から取り直す
./scripts/run_mac_demo.sh --tag v0.1      # タグを指定して取得・起動
./scripts/run_mac_demo.sh --local-demo    # 従来のローカルミニデモを強制
./scripts/run_mac_demo.sh --help
```

### ローカルミニデモについて

`--local-demo`（または Release 未公開時のフォールバック）では、`outputs/demo/` に小さな日本語・英語・コードのコーパスを作り、トークナイザ学習 → 極小モデル (`d_model=64`) で 30 step 学習 → `chat.py` で答えを生成、まで一気に確認します（数十秒〜）。

### Mac 実機 (Apple Silicon / MPS) での確認結果（2026-12-23）

MacBook Pro（Apple Silicon・`device=mps`・`dtype=torch.float32`）で
`scripts/run_mac_demo.sh`（vocab=600 の極小トークナイザ＋ tiny model 30 step）→
`chat.py --bundle outputs/demo` まで一気通貫で動作しました。

```
孤雲LLM 読込完了: bundle=outputs/demo config=0.05b weights=safetensors device=mps dtype=torch.float32 vocab=600/600 max_seq_len=4096
モード=qa_ja  temp=0.6  top_p=0.9  top_k=40  rep=1.15  ...
あなた> ひ
[128 tokens, stop=max_new_tokens, 5.1s]     ← MPS で 128 tokens が約 4〜5 秒
```

- 30 step でも日本語・英語・コードが混ざった応答が返り、MPS での推論が実用的に動くことを確認。
- 一方 `vocab=600` の Byte-level BPE では次の 3 つが目立ったため、この版で対策しました:
  1. 末尾の `�`（不完全 UTF-8・置換文字）→ 停止時に末尾の孤立 U+FFFD だけを軽く整理（`kouun/generate.py`）
  2. 記号連打・同じ文の繰り返し → `repetition_penalty`（既定 1.15）＋ `top_k`（既定 40）＋ `temperature`（既定 0.6）
  3. `## 指示` / `## Instruction` の混線 → `stop_strings` で別ヘッダに差し掛かったらそこで停止
- 文字化け・混線を根本から減らすには **語彙 16384〜65536 でトークナイザを再学習**（2-2 節）＋多ソースの学習データ（2-1b 節）が効きます。

---

## 2. 本格的な学習

### 2-1. 学習データの置き方

`--data` にファイルまたはフォルダ（カンマ区切りで複数可、フォルダは再帰的に読む）を渡します。

| 拡張子 | 読み方 |
|---|---|
| `.txt` / `.md` | 1 ファイル = 1 文書として読む |
| `.jsonl` / `.ndjson` | 1 行 = 1 JSON。下の自動抽出で本文を取り出す |
| `.json` | 配列、または `{"data": [...]}` などのラッパーにも対応 |
| `.csv` / `.tsv` | ヘッダー付きの表。列から本文を取り出す |
| `.parquet` | pyarrow（無ければ pandas）で読む |

dict からのテキスト自動抽出（優先順）:

- 本文キー: `text` / `content` / `document` / `passage` / `sentence` / `article` / `body` など
- 指示→回答ペア: `instruction` + `output`（`response`/`answer` 可）、`prompt` + `completion`、`question` + `answer`、`input` + `output` など
  → 学習時と同じ `## 指示 … ## 回答` / `## Instruction … ## Response` 形式に自動整形
- 会話: `messages` (OpenAI 形式) / `conversations` (ShareGPT 形式)

任意のキーを使いたいときは `--text-field 列名` を指定します。

**Hugging Face datasets から直接ストリーミング** する場合（`datasets` が必要・インターネット接続あり）:

```bash
python scripts/train_tokenizer.py --hf-dataset wikitext --hf-config wikitext-2-raw-v1 \
    --out outputs/kouun-0.05b/tokenizer.json
python scripts/train.py --hf-dataset wikitext --hf-config wikitext-2-raw-v1 \
    --out outputs/kouun-0.05b --steps 600
```

例: 英語の物語なら `--hf-dataset roneneldan/TinyStories`、日本語なら日本語コーパス系のデータセット名を指定。

### 2-1b. Wikipedia 以外も含む多ソース学習データを集める（`scripts/prepare_corpus.py`）

Hugging Face `datasets` のストリーミングで、**非 gated の 8 ソース**から日本語・英語・コード・対話を
バランス良く集めて `data/corpus/` にソース別 `.jsonl` と `manifest.json` を作ります。
（`data/` は `.gitignore` 済み。ダウンロードしたデータはコミットされません）

```bash
# 0) まず計画だけ確認（ネットワーク不要・ライセンス/予算/manifest を確認）
python scripts/prepare_corpus.py --profile starter --dry-run

# 1) Mac / 短時間 T4×2 向け: ~150MB（日本語会話・Web 主役の新比率: fineweb_ja 45 / wiki_ja 35 / oasst_ja 20 / fineweb_edu 20 / wiki_en 12 / tinystories 8 / code_ja 5 / stack_python 5 MiB）
python scripts/prepare_corpus.py --profile starter --out-dir data/corpus

# 2) 本格 0.05B〜0.1B 向け: ~750MB（目安 500MB〜1GB）
python scripts/prepare_corpus.py --profile standard --out-dir data/corpus

# 3) Kaggle 長時間向け: ~2.2GB+
python scripts/prepare_corpus.py --profile large --out-dir data/corpus

# ソースを選んで・量を抑えて取得（例: Wikipedia なしの 7 ソース、半分の量、各 2 万件まで）
python scripts/prepare_corpus.py --profile starter \
  --sources wiki_ja,fineweb_ja,fineweb_edu,tinystories,stack_python,code_ja,oasst_ja \
  --scale 0.5 --max-docs 20000 --out-dir data/corpus

# 比率（重み）を変えたいときは --weights、ソース別上限は --max-docs name=N 形式
python scripts/prepare_corpus.py --profile starter --weights "wiki_ja=30,fineweb_ja=40" \
  --max-docs "wiki_ja=5000,code_ja=1000" --out-dir data/corpus
```

収録ソース（すべて非 gated / ライセンス明記）。比率は「日本語会話・Web 主役」にリバランス済み（`## 指示` を入れると全部 Python コードになる偏り対策）:

| ソース名 (`--sources`) | HF データセット (config) | ライセンス | 内容・役割 | starter 比率 (MiB) |
|---|---|---|---|---|
| `fineweb_ja` | `HuggingFaceFW/fineweb-2` (`jpn_Jpan`) | ODC-By 1.0 | 高品質な日本語 Web | **45** |
| `wiki_ja` | `wikimedia/wikipedia` (`20231101.ja`) | CC-BY-SA-3.0 | 日本語百科事典 | **35** |
| `oasst_ja` | `llm-jp/oasst2-33k-ja` | Apache-2.0 | 日本語の対話（SFT・`## 指示 … ## 回答` に整形） | **20** |
| `fineweb_edu` | `HuggingFaceFW/fineweb-edu` (`sample-10BT`) | ODC-By 1.0 | 教育品質の英語 Web | **20** |
| `wiki_en` | `wikimedia/wikipedia` (`20231101.en`) | CC-BY-SA-3.0 | 英語百科事典 | **12** |
| `tinystories` | `roneneldan/TinyStories` | CDLA-Sharing-1.0 | 英語の短い物語・基礎会話 | **8** |
| `code_ja` | `ronantakizawa/python-code-instructions-japanese` | MIT | 日本語のコード指示→回答（`## 指示 … ## 回答` に整形） | **5** |
| `stack_python` | `ml6team/the-stack-smol-python` | permissive (The Stack) | Python の実コード | **5** |

- 合計は starter でちょうど **150 MiB**（`standard` は同じ比率で 5 倍の 750 MiB、`large` は約 2.2 GiB に比例スケール）。比率は `--weights` で上書きできます。
- `oasst_ja` は旧 2 → 20 MiB に大幅増量（日本語対話）、`code_ja` / `stack_python` は 5 MiB ずつに抑制しています。

- 出力: `data/corpus/{source}.jsonl`（1 行 1 JSON `{"text": ..., "source": "<source>"}`）＋ `data/corpus/manifest.json`（各ソースの件数・バイト数・ライセンス・出典 URL・状態）
- **1 ソースが回線や設定ミスで失敗しても、エラーを `manifest.json` の `errors` に記録して残りは続行**します（`status`: `target_reached` / `exhausted` / `max_docs` / `error` / `partial_error`）。読込失敗は `--retries`（既定 1 回）再試行。
- そのまま次のトークナイザ・学習の `--data` に渡せます（フォルダなら再帰的に読む）:
  ```bash
  python scripts/train_tokenizer.py --data data/corpus --out outputs/kouun-0.05b/tokenizer.json --vocab-size 32768
  ```

### 2-1c. `xuexi-data-1` を掃除して使う（`scripts/clean_xuexi.py`）

Kaggle の `zaicianri/xuexi-data-1` 等（Gemini アプリのエクスポート `Gemini.txt`＋自作ドキュメント群）を
学習用 JSONL にします。**個人情報を含むので出力は `data/`（gitignore 済み）に置き、絶対にコミットしないこと。**

```bash
# Kaggle
python scripts/clean_xuexi.py \
  --input /kaggle/input/datasets/zaicianri/xuexi-data-1 \
  --output data/xuexi_clean.jsonl

# ローカル（~/Downloads/xuexi-data-1 など）
python scripts/clean_xuexi.py --input ~/Downloads/xuexi-data-1 --output data/xuexi_clean.jsonl
```

やること:

- `Gemini.txt` 以外の `.md` / `.txt`（`mosaicboard.md` 等 13 ファイル）→ そのまま UTF-8 文書として収録
  （`{"text": ..., "source": "xuexi_docs:<filename>"}`）。文書内のメール/電話もマスク。
- `Gemini.txt`（Google「Gemini アプリ アクティビティ」形式）→
  - 「このアクティビティが記録されている理由…」以降のフッター定型文と `サービス:...詳細: https://gemini.google.com/app/...` を削除
  - HTML エンティティ（`&lt;`, `&gt;`, `&amp;`, `&emsp;`, `&quot;` 等）を `html.unescape` で復元
  - **個人情報マスキング**: 電話番号 (`090-1234-5678` / `+81 …` / 11 桁携帯 / 10〜11 桁) → `[PHONE]`、メール → `[EMAIL]`
  - 送信メッセージ（質問＋回答）は学習フォーマット `## 指示 … ## 回答 …` に整形（`source: xuexi_gemini:message`）
  - Canvas 作成履歴のコード等は `xuexi_gemini:canvas`、分岐は `xuexi_gemini:branch` として収録
  - 短すぎる・日付が壊れた・空のレコードは除外
- 統計 JSON（件数・採用数・マスク数など）を `<output>.stats.json` に出力し、標準出力にも表示（`--stats-json` で変更可）。
- 実行例（実データ 2026-12-23）: ドキュメント 13/13 採用、Gemini 7309 件 → 7126 件採用（message 7085 / canvas 39 / branch 1 / other 1）、合計 7,139 件・約 63MB、マスク 353 レコード（phone 359 / email 447）。
- `--drop-apology`: 回答/本文の先頭が「大変失礼いたしました」「申し訳ございません」「ご指摘の通り」等の謝罪・定型応答で始まるレコードを除外するフィルタ。実データでは 7,126 件 → 6,389 件（737 件除外、62.99MB → 56.28MB）。ハロートークで謝罪文が再生される問題の対策に有効（`kaggle_train_t4x2.sh` / `kaggle_train_tpu.sh` では既定で有効）。
- 出力をそのまま学習データに（`--data` はファイル/フォルダのカンマ区切り可）:
  ```bash
  python scripts/train_tokenizer.py --data data/xuexi_clean.jsonl --out outputs/kouun-0.05b/tokenizer.json --vocab-size 32768
  python scripts/train.py --data data/xuexi_clean.jsonl --tokenizer outputs/kouun-0.05b/tokenizer.json \
    --out outputs/kouun-0.05b --preset 0.05b --vocab-size auto --steps 600
  ```

### 2-2. トークナイザ学習（Byte-level BPE）

```bash
python scripts/train_tokenizer.py --data data/ --out outputs/kouun-0.05b/tokenizer.json --vocab-size 65536
```

- 特殊トークン: `<|bos|>=0, <|eos|>=1, <|pad|>=2, <|unk|>=3`
- `--vocab-size` は上限（既定 65536）。データが小さければ実際の語彙はもっと小さくなります
- 埋め込みテーブルの語彙数はモデル側の `vocab_size`（既定 65536）と一致し、`--vocab-size auto` でトークナイザ実測に自動で合わせられます

#### 語彙 16384〜65536 での再学習（推奨）

`vocab=600` の demo 用トークナイザは 1 文字が何バイトにも割れるため文字化けが出ます。
多ソースコーパス（2-1b）や `xuexi_clean.jsonl`（2-1c）でトークナイザを作り直しましょう。

| 用途・データ量 | 推奨 `--vocab-size` |
|---|---|
| demo / 極小確認 | 600〜1024（ローカルミニデモ `--local-demo` / `outputs/demo`） |
| 多ソース starter (~150MB) × 0.05B | **16384〜32768** |
| standard / large（500MB〜2GB+）× 0.05B〜1B | **32768〜65536** |

```bash
# 16384（軽量・高速、語彙が少なめ）
python scripts/train_tokenizer.py --data data/corpus,data/xuexi_clean.jsonl \
  --out outputs/kouun-0.05b/tokenizer.json --vocab-size 16384

# 32768（starter〜standard のバランス型・おすすめ）
python scripts/train_tokenizer.py --data data/corpus,data/xuexi_clean.jsonl \
  --out outputs/kouun-0.05b/tokenizer.json --vocab-size 32768

# 65536（large・本格学習、既定値）
python scripts/train_tokenizer.py --data data/corpus,data/xuexi_clean.jsonl \
  --out outputs/kouun-0.05b/tokenizer.json --vocab-size 65536
```

- 学習時は `--vocab-size auto` を付けると、埋め込み語彙数がトークナイザの実測値に自動で合います（save 後の `chat.py` もそのまま動く）。
- **語彙を変えたら重みは作り直し**（旧 `--resume` は語彙サイズ不一致で使えません）。`outputs/kouun-0.05b` は別フォルダ（例: `outputs/kouun-0.05b-v2`）にすると古い成果物と混ざりません。
- `data/` の中の古いトークン列キャッシュ（`outputs/.../.cache_tokens_*.npy`）はトークナイザ/データから自動で別名になるので、わざわざ消さなくて大丈夫です。

### 2-3. 学習（Mac: MPS / CPU）

```bash
# 0.05B (既定) をローカルデータで学習
python scripts/train.py \
  --data data/ \
  --tokenizer outputs/kouun-0.05b/tokenizer.json \
  --out outputs/kouun-0.05b \
  --preset 0.05b \
  --steps 600 --seq-len 256 --micro-batch 8 --grad-accum 1 \
  --save-every 200
```

- デバイスは自動選択（CUDA → MPS → CPU）。明示するなら `--device mps` / `--device cpu`
- M2 8GB などメモリが少ないときは `--seq-len 128 --micro-batch 2 --grad-accum 4` や `--checkpoint` を使う
- 学習ログは `outputs/kouun-0.05b/training_log.json` に 1 step 1 行で追記、`--save-every 200` で `outputs/kouun-0.05b/` にチェックポイントを保存（rank 0 のみ）
- `--resume outputs/kouun-0.05b` で保存済みの重みから再開

### 2-4. 対話 / 生成

```bash
# 対話モード
python scripts/chat.py --bundle outputs/kouun-0.05b

# 1 回だけ聞く（非対話）
python scripts/chat.py --bundle outputs/kouun-0.05b --mode qa_ja --prompt "日本の首都はどこですか？"
python scripts/chat.py --bundle outputs/kouun-0.05b --mode qa_en --prompt "What is Python?"
python scripts/chat.py --bundle outputs/kouun-0.05b --mode raw --prompt "孤雲LLMは"
```

主なオプション: `--temperature`（0 で greedy、既定 **0.6**）, `--top-p`（既定 0.9）, `--top-k`（既定 **40**、0 で無効）, `--repetition-penalty`（既定 **1.15**、1.0 で無効）, `--max-new-tokens`（既定 128）, `--device`, `--seed`。
起動時に `生成設定: temp=… top_p=… top_k=… rep=… stop=on/off` のバナーが出ます。

```bash
# 繰り返し・記号連打を抑え、別ヘッダへの混線で止める（既定のまま）
python scripts/chat.py --bundle outputs/demo

# 設定を変える例: greedy・ペナルティなし・停止文字列なし（従来の挙動）
python scripts/chat.py --bundle outputs/demo --temperature 0 --repetition-penalty 1.0 --top-k 0 --no-stop

# 非対話 1 回（qa_ja では停止文字列が自動で効く）
python scripts/chat.py --bundle outputs/demo --mode qa_ja --prompt "日本の首都はどこですか？"
```

- `repetition_penalty` は HuggingFace 準拠（プロンプト＋生成済みのトークンの logit を、正なら割り・負なら掛ける）。
- `top_k > 0` なら上位 k トークン以外を `-inf` に。
- `stop_strings` は `qa_ja` / `qa_en` / `qa_code` で `["\n## 指示", "\n## Instruction", "\n## 回答", "\n## Response"]` を自動適用し、生成テキスト内に現れたらその手前で切り捨てて `stop_reason="stop_string"` で停止（`--no-stop` で無効）。
- 生成が止まったとき、末尾に残った不完全 UTF-8 の孤立 U+FFFD (`�`) だけを軽く整理します（途中の文字は消しません）。
- 対話中は `/mode qa_ja|qa_en|raw`, `/temp 0.6`, `/top_p 0.9`, `/topk 40`, `/rep 1.15`, `/stop on|off`, `/max 256`, `/seed 1234`, `/help`, `/quit` が使えます。
- 推論は既定で**状態キャッシュ経路**（Attention KV キャッシュ + Mamba-2 conv/SSM 状態キャッシュ、1 トークンあたり O(1)）を使います。起動バナーに `cache=on (KV+Mamba state)` と出ます（`--no-cache` で従来の全系列 forward）。greedy では従来経路と同一のトークン列・停止理由を返します（CPU 実測: 0.05b で 35.7→16.1 ms/tok、実学習済み demo で 11.0→3.4 ms/tok）。

---

## 3. Kaggle の GPU T4×2 で DDP 学習（2 枚とも使う）

### 3-a. 節約ワンコマンド（`scripts/kaggle_train_t4x2.sh`）

Kaggle Notebook の **Accelerator: GPU T4 x2** で、リポジトリを clone して 1 コマンド実行するだけです。

```bash
git clone https://github.com/search3958/Goun-AI.git && cd Goun-AI
./scripts/kaggle_train_t4x2.sh
```

- 既定値: `PROFILE=starter` / `STEPS=6000` / `TIME_LIMIT=1200`（20 分で安全停止＆チェックポイント保存）/ `FINAL_SAVE_DTYPE=float16`（0.05B で約 69MB）/ `VOCAB_SIZE=32768` / `MICRO_BATCH=24` / `GRAD_ACCUM=1` / `XUEXI_MAX_RATIO=0.12`
- 実行内容: ① `prepare_corpus.py`（未取得時のみ）→ ② `xuexi-data-1` 自動検出時は `clean_xuexi.py --drop-apology` → ③ `train_tokenizer.py`（未作成時のみ）→ ④ `torchrun --standalone --nproc_per_node=2 scripts/train.py ... --mix "xuexi=$XUEXI_MAX_RATIO" --final-save-dtype "$FINAL_SAVE_DTYPE" --time-limit "$TIME_LIMIT"`（既存の重みがあれば `--resume` 自動判定）→ ⑤ `chat.py --prompt` で日本語・英語・コードの 3 問スモークテスト → ⑥ tar.gz 作成コマンド／ダウンロード案内
- 既定の高速化: `MICRO_BATCH=24`（15GB VRAM の余裕を活かし 1 step あたりのトークン数を増やす。OOM 時は `--micro-batch 16` などに下げる）、GPU 常駐トークンサンプラー（auto: VRAM に余裕があれば `flat` int32 を GPU に常駐し `torch.randint` + 2D gather で CPU→GPU 転送ゼロ）、CUDA での `AdamW(fused=True)` 自動有効化、`xuexi_clean.jsonl` は `--mix "xuexi=0.12"` で全体の 12% 以下にブロック間引き。
- `--dry-run` で実行予定のコマンドだけ確認できます。`--profile standard --steps 3000 --time-limit 1800` や `--xuexi-ratio 0.2` のように上書きも可能です。

### 3-b. 手動で 1 ステップずつ実行する場合

```bash
# 0) 依存（Kaggle は torch / tokenizers 等はプリインストール。datasets など不足分だけ入れる）
pip install -q safetensors tqdm datasets

# 1) xuexi-data-1 を掃除（個人情報マスク済み。出力は data/ = .gitignore 済み、絶対にコミットしない）
python scripts/clean_xuexi.py \
  --input /kaggle/input/datasets/zaicianri/xuexi-data-1 \
  --output data/xuexi_clean.jsonl

# 2) Wikipedia 以外も含む多ソースコーパスを取得（starter ~150MB / standard ~750MB / large ~2.2GB+）
#    Kaggle の長時間 run なら --profile large、様子見なら standard がおすすめ
python scripts/prepare_corpus.py --profile standard --out-dir data/corpus

# 3) トークナイザ学習（語彙 16384〜65536 で再学習。まずは 32768 がおすすめ）
python scripts/train_tokenizer.py \
  --data data/corpus,data/xuexi_clean.jsonl \
  --out outputs/kouun-0.05b/tokenizer.json --vocab-size 32768

# 4) T4×2 で DDP 学習（--vocab-size auto でトークナイザ実測の語彙に合わせる）
torchrun --standalone --nproc_per_node=2 scripts/train.py \
  --data data/corpus,data/xuexi_clean.jsonl \
  --tokenizer outputs/kouun-0.05b/tokenizer.json \
  --out outputs/kouun-0.05b \
  --preset 0.05b --vocab-size auto \
  --steps 600 --seq-len 256 --micro-batch 8 --grad-accum 1 \
  --time-limit 0 --save-every 200

# 5) 対話・生成（学習したバンドルをそのまま読む。既定で top_k=40 / rep=1.15 / temp=0.6 / stop=on）
python scripts/chat.py --bundle outputs/kouun-0.05b --prompt "日本の首都はどこですか？"
```

- Kaggle Dataset を直接使うだけ（掃除なし）なら `--data /kaggle/input/datasets/zaicianri/xuexi-data-1` のままでも動きます。ただし `Gemini.txt` のフッター定型文が大量に入るため、4〜5 の手順のように `clean_xuexi.py` を挟むのがおすすめ。
- Kaggle の作業ディレクトリは肥大化すると保存時間に響くので、`data/corpus` は必要な profile だけ取得（`--sources` で絞る、`--scale` で減らす）しても OK。
- トークナイザを 16384 / 65536 に変えたいときは 3 の `--vocab-size` だけ差し替え（4 は `auto` のまま）。

DDP のポイント:

- `RANK` / `LOCAL_RANK` / `WORLD_SIZE` が環境変数にあれば自動で `init_process_group("nccl")` + `DistributedDataParallel` になります（CPU の 2 プロセス検証では `gloo` を自動選択）
- **実効バッチ = `--micro-batch` × `--grad-accum` × GPU 枚数 (2)**。`tokens/step` はログに表示されます
- **router の aux-loss-free bias**: 各 rank の expert 負荷 (トークン数) を `all_reduce(SUM)` で合算してから、全 rank で同じ bias 更新をします
- MoE は expert によってルーティングされない（パラメータが未使用になる）ことがあるため `find_unused_parameters=True` を使っています
- T4 (compute capability 7.5) は **FP16 autocast + GradScaler**（重み・router・RMSNorm・sink・SSM 統計は FP32 のまま）
- チェックポイント・`training_log.json` の保存は **rank 0 のみ**。時間上限 `--time-limit` は全 rank 同じ判断で止まります
- トークン列は rank 0 が作って `outputs/kouun-0.05b/.cache_tokens_*.npy` にキャッシュし、他 rank はそれを読みます（`--no-cache` で無効化）
- `--standalone` が使えない環境では `--master_addr 127.0.0.1 --master_port 29500 --rdzv_backend static --rdzv_endpoint 127.0.0.1:29500` で代用できます

### 3-c. Kaggle TPU (`scripts/kaggle_train_tpu.sh`, `--backend tpu`)

⚠️ 開発環境に TPU がないため、**TPU 実走は未検証**です（CPU 上の capacity モード等価性テスト・`--dry-run` 検証のみ実施済み）。

```bash
./scripts/kaggle_train_tpu.sh --dry-run   # 実行計画を確認（変更なし）
./scripts/kaggle_train_tpu.sh             # TPU VM 上で 1 コマンド実行
```

- `scripts/train.py --backend tpu` が `torch_xla.core.xla_model.xla_device()` を使い、`bf16` autocast（router/norm/SSM 統計は FP32 固定）、`xm.optimizer_step(optimizer)`、`--moe-mode capacity`（固定 shape padded dispatch）で学習します。
- 現在は単一プロセス (1 TPU device) 実行で、torchrun/DDP は使いません。`PJRT_DEVICE=TPU` を設定して走らせます。
- `torch_xla` が無い環境では `train.py --backend tpu` は明確なエラーで停止します。Kaggle の Notebook 設定で Accelerator を TPU VM にしてください。

### 3-d. 学習最適化オプションと実測（CPU）

- **GPU 常駐トークンサンプラー** (`CorpusSampler`, `--gpu-sampler auto|on|off`): CUDA で `flat` int32 コーパスが VRAM に余裕をもって収まる（free ≥ flat + 2GiB）なら GPU に常駐し、`torch.randint` (GPU generator) + 2D gather でバッチを切り出す（CPU→GPU 転送ゼロ）。大きい・CPU/MPS のときは CPU 切出し + CUDA では `pin_memory=True` / `non_blocking=True` に自動フォールバック。
- **Optimizer**: 全パラメータが CUDA 上にあるとき `torch.optim.AdamW(..., fused=True)` を自動有効化（非対応なら通常 AdamW にフォールバック）。
- **MoE dispatch**: 既定 `sparse` は expert ごとの `nonzero` ループを廃止し、1 回の sort + bincount で振り分け（旧実装と同一結果・同一勾配、CPU で 1.08〜1.35x 高速）。`--moe-mode capacity` は全 expert を固定 shape `[capacity, D]` の padded dispatch で実行（train/eval 共通で `ceil(capacity_factor × N × top_k / n_routed)`、超過分は重み上位から保持）。ルーティング・`load_ratio`・aux-loss-free bias 更新は sparse と完全に同一。CPU では capacity が速いとは限らないが、TPU/XLA・`torch.compile` 向けに shape を静的にする目的。
- **`--compile off|auto|on`** (既定 off): CUDA + `--moe-mode capacity` + 単一GPU のときだけ `torch.compile(model, dynamic=False)` を有効化（DDP 時や sparse 動的 shape ではスキップして警告）。
- **`--mix`**: 例 `--mix "xuexi=0.12"` は `--data` の各パスを個別にトークン化し、パスに `xuexi` を含むデータを全体の 12% 以下にブロック単位でサブサンプリングしてから連結する（Wikipedia / fineweb_ja / oasst_ja が主役になる）。
- **推論キャッシュ** (`generate_cached`): Attention KV + Mamba-2 conv/SSM 状態。CPU 実測 logits max|Δ| = 2.4e-7 (tiny) 〜 2.0e-6 (0.05b)、greedy 出力トークン完全一致。速度は 0.05b CPU で 35.7→16.1 ms/tok (2.21x)、実学習 demo で 11.0→3.4 ms/tok (3.28x)。
- ベンチ再現: `python scripts/bench_optimizations.py`（CPU で実行、`--json` 保存可）。

```bash
# 手動で T4×2 + 最適化フルセット
./scripts/kaggle_train_t4x2.sh --dry-run

# 手動: capacity モード + compile (単一 CUDA GPU)
python scripts/train.py --data data/corpus,data/xuexi_clean.jsonl \
  --tokenizer outputs/kouun-0.05b/tokenizer.json --out outputs/kouun-0.05b \
  --preset 0.05b --vocab-size auto --moe-mode capacity --compile auto \
  --mix xuexi=0.12 --gpu-sampler auto --steps 600 --seq-len 256 --micro-batch 24 --grad-accum 1
```

---

### 3-e. v2/v3 パックのスイッチ一覧（すべて既定 off / 後方互換）

**v2 パック（学習の loss 低減・高速化）**

| フラグ | 既定 | 内容 |
|---|---|---|
| `--lr-schedule wsd\|cosine` | `cosine`（t4x2 既定 `wsd`） | warmup-stable-decay。`--time-limit` では残り 20% で時間ベースに lr を `min_lr` まで cos decay（途中打ち切りでも谷底へ） |
| `--ema --ema-decay 0.995 --ema-start-frac 0.85` | off | 終盤の重み平均（EMA/SWA）を保持し最終チェックポイントに保存 |
| `--final-mix oasst_ja,wiki_ja --final-mix-frac 0.15 --final-mix-ratio 0.5` | off | ラスト 15% で対話・知識系サンプルの比重を上げる |
| `--optimizer adamw\|muon`（`--muon-lr --muon-momentum --muon-ns-steps`） | `adamw` | Muon: 2D 隠れ層重みに Newton-Schulz 5 段直交化、他は AdamW（CUDA は fused）。CPU tiny 50 step で AdamW lm 1.643 → Muon 1.063 |
| `--beta1 --beta2` | 0.9 / 0.95 | AdamW のモーメンタム。weight decay は 2D 隠れ層のみ（embedding/norm/bias/1D/router は 0） |
| `--z-loss 1e-4` | `1e-4` | `z_loss * mean(logsumexp(logits)^2)` を full/chunked CE 両方に加算（logits 暴走・loss スパイク抑制） |
| `--ce-mode auto\|chunked\|full --ce-chunk-size 1024` | `auto`（CUDA で chunked） | `linear -> CE` をチャンク化。full と loss/勾配が一致（検証済み） |
| `--head-mode full\|adaptive`（`--adaptive-core-size 2048 --adaptive-cluster-size 256`） | `full` | 2 段 clustered softmax LM head（core + tail clusters、階層 NLL 学習・密 logits デコード） |
| `--moe-mode sparse\|capacity\|lora`（`--n-lora-experts 64 --lora-rank 8`） | `sparse` | LoRA-MoE: 共通ベース FFN 1 本 + 低ランクアダプタ n 個を top-k 合成（MoE パラメータ 2.56M→0.95M/層） |
| `--moe-router softmax\|relu` | `softmax` | ReMoE: ReLU ゲートで 0〜複数個の専門家を動的選択（ゼロはスキップ） |
| `logits_to_keep=1`（API） | — | 推論 prefill/uncached 生成で最後の 1 トークンだけ lm_head 投影（0.05B CPU prefill 0.060s→0.040s, 1.50x） |
| `scripts/chat.py --dtype auto\|float16\|float32 --speculative` | `auto` | Mac MPS / CUDA は既定 float16（失敗時 float32 フォールバック）。`--speculative` は MTP 自己投機（greedy 完全一致、`backbone_forwards/mtp_forwards/accepted_tokens/effective_tok_per_s/greedy_match` を返す） |
| `scripts/quantize_4bit.py --bundle DIR --verify` | — | グループ単位 INT4 PTQ（embedding/norm/router は FP16 保持）。0.05B FP16 52.5MB → 31.5MB（量子化重み部分 0.258x） |
| `clean_xuexi.py --drop-code-heavy`（t4x2/tpu/start 既定有効） | off | コードブロック・import/def/<!DOCTYPE 等が支配的なターンを除外（Python 偏り解消）。既定 `--xuexi-ratio 0.05`、`prepare_corpus` 比率も fineweb_ja 48 / wiki_ja 40 / oasst_ja 32 / fineweb_edu 14 / wiki_en 8 / tinystories 2 / code_ja 3 / stack_python 3 |
| `train_tokenizer.py --max-mb 128` | off | トークナイザ学習に使うテキスト上限 MiB（CPU 待ち短縮） |
| 語彙ガード（`kouun/vocab.py`） | 常時 | tokenizer 最大 ID / config.vocab_size / 重み行数の不一致を明確な「語彙不一致」エラーで停止（load_bundle・chat・train 共通） |

**v3 研究プロトタイプ（独立モジュール・フラグ切替）**

| フラグ | 内容 |
|---|---|
| `--engram`（`--engram-buckets 8192 --engram-dim 128`） | Engram-Lite: 2/3/4-gram 決定的ハッシュ表 Embedding + Projection + Sigmoid Gate を初期層に融合。collision 率・gate 平均を `engram.last_stats` に記録 |
| `--adaptive-mix`（`--adaptive-mix-every 50`） | Adaptive Dataset Mixer: ファイル別 val loss の改善量・loss の高さ・学習 epoch 数からサンプリング比率を動的更新（単一プロセス時） |
| `--ssm-mode mamba2\|mamba3\|kda` | `mamba3`: 台形則離散化の SISO 版（Mamba-2 と同パラメータ構成）。`kda`: チャネル単位忘却ゲート付き Delta 則再帰アテンション（pure torch, T4/MPS 可、キャッシュは自動で uncached フォールバック） |
| `--residual-mode std\|mhc2` | 2-stream 残差 + Sinkhorn 二重確率 mixing 行列（初期化で通常残差にほぼ一致） |
| `--compute-controller` | Adaptive Compute Controller: hidden state から難易度を推定し Easy=Top-1 / Normal=Top-k / Hard=Top-k+1 に MoE 予算を動的調整（Mamba 状態更新はスキップしない） |
| `--titans-lite`（`--titans-dim 64`） | Titans-Lite: 独立した長期記憶ステート（surprise/novelty 書込・忘却係数・読出ゲート）。重み自体は推論時に書き換えない |

> FLARE（Hybrid AR + Diffusion）は PolyForm Noncommercial ライセンスと学習二重化の重さがあるため本流には入れない。v3 研究ブランチ候補としてのみ言及。

**CPU 実測（`python scripts/bench_v2.py`）**: Muon lm 1.063 vs AdamW 1.643（tiny 50 step）/ `logits_to_keep=1` 1.50x / vocab 32768→16384 でパラメータ 34.6M→26.2M・forward 1.75x / LoRA-MoE 層 2.56M→0.95M パラメータ / 4bit 量子化重み 0.258x / 投機: trained tiny 24 トークンで backbone forward 25→13・受理 12・greedy 一致。

### 3-f. v3 大型ボトルネック解体パック（既定で有効・後方互換）

学習・生成のホットパスを作り直した高速化パックです（重み・state_dict のキーは従来と同一なので既存チェックポイントをそのまま読めます）。

| 項目 | 変更内容 | 主な効果（CPU 実測 / 構造指標） |
|---|---|---|
| MoE dispatch（学習・生成） | 学習 / capacity: expert 昇順・重み降順に並べた割り当てを `[E, cap, D]` のパッド済みバッファへ scatter し、重みを `[E, D, 2F]` / `[E, F, D]` に pack して **batched bmm 1 回**で全 expert を実行（GPU パス）。CPU は重みコピー不要な正確 grouped ループ（容量ドロップ同義）。eval は padded＋溢れ分だけフォールバック（落としなし）。生成 `N*k<=8` は top_k 個の重みだけ gather する専用パス（CPU は expert 直呼び） | アクセラレータパスの aten op 数: 学習 fwd+bwd 744→327 / eval dispatch 230→72（カーネル起動・同期を削減）。decode N=1: 0.51→0.45ms（1.1x）。CPU の 12-expert sparse は同等（±数%） |
| LoRA-MoE | Python の expert ループを廃止。学習は `[E, cap, D]` padded bmm、eval は padded＋溢れだけ expert ループ（少数トークンは assignment gather） | eval N512 7.96→4.01ms（**1.98x**）/ 学習 fwd+bwd 23.8→10.5ms（**2.1〜2.6x**）/ op 数 819→136・2446→198 |
| MoE 負荷統計・bias | `bincount` の CPU 転送を廃止しデバイス上で集計。`KouunLLM.update_router_bias` は全層の負荷を 1 本の `[L, E]` にまとめ all_reduce を **1 回**に（旧: 層ごと） | 学習ループのホスト読み出し（同期の代理）は 13〜15 回/step → **1 回/step**（grad_norm と loss 有限性の確認のみ）。MoE fwd+bwd のホスト読み出しは GPU パスで 0 |
| 同期削減・演算統合 | `compute_kouun_loss_tensors` / `linear_ce_tensor` / `z_loss_term` はデバイステンソルのみ返す（ログ出力 step でだけ `.item()`）。`TrainingLogger` は row にテンソルを溜め flush 時に数値化。AdamW は `foreach=True`（CUDA は fused）、`clip_grad_norm_(foreach=True)`。Muon の Newton–Schulz は `addmm`/`baddbmm` 化＋3D バッチ対応 | AdamW step 63.9 vs 68.7ms（CPU, foreach）。RMSNorm/SwiGLU 周辺の中間テンソル削減 |
| DDP（T4×2） | batched padded MoE は未使用 expert も 0 勾配テンソルを受け取るので `find_unused_parameters=False` が安全。`--ddp-find-unused auto\|on\|off`（既定 auto: softmax router の sparse/capacity/lora で off）、`--ddp-static-graph auto\|on\|off`（既定 auto: 条件を満たせば on）、`gradient_as_bucket_view=True`、`--ddp-bucket-cap-mb 25` | CPU 2 プロセス gloo テストで `find_unused=False + static_graph=True` がクラッシュなし・単一プロセス平均勾配参照と更新後重み一致（max|Δ|<1e-5） |
| Mamba-2 SSD | `ssd_chunked` に `return_state=True` を追加し cached prefill の cum/decay/状態再計算を廃止。C·B はグループ単位で 1 回計算（G=1 で旧の H 倍計算を削減）、マスクはキャッシュ、broadcast matmul の巨大コピーを回避、`ngroups>1` の reshape も修正 | cached prefill T256: 18.6→16.0ms（**1.15〜1.35x**）/ eval 1.0〜1.2x / 数値は逐次参照と max|Δ|≤1e-4 |
| Attention（GQA+RoPE+QK-Norm+sink） | RoPE の cos/sin を (device, dtype) ごとに表キャッシュ（毎 forward 再計算ゼロ）。SDPA 入力は contiguous 化し、autocast の FP16/BF16 はそのまま渡す（FP32 への往復コピー廃止、GPU の flash/mem-efficient 向け）。`enable_gqa=True` 対応時は GQA の K/V を repeat_interleave しない。sink マスクは FP32 CPU で従来と同一値 | cached step 0.56→0.52ms（1.08x）。CPU eval は同等、GPU はカーネル dtype / K・V コピー削減が本体（CUDA 実測は未計測） |
| LM head / 生成 | top_k サンプリングは top_k 個の logits だけで softmax/top_p（語彙全体 V の CPU 転送・ソート廃止）。greedy は top_k 先頭を直接返す。`repetition_penalty=1.0` のとき seen_ids を作らない。投機デコードの `KouunCache.snapshot()` は参照コピー O(1)（旧: KV/SSM 状態を毎 draft で clone） | generate_cached 16 tokens: 98→104 tok/s（1.05〜1.10x, CPU は lm_head 重み 33MB/token の読み出し律速）。decode のホスト読み出しは GPU パスで item 1/token のみ（旧: 層ごと tolist + `.to("cpu")`） |
| Adaptive head | `mean_nll` の `.item()`/`nonzero`/クラスタ別 Python ループを廃止し、tail 重み gather＋小ブロック bmm に。decode `forward` のループ内 arange 再生成なども整理 | 数値は愚直参照と一致（max|Δ|<1e-4）、ホスト同期ゼロ |

- ベンチ再現: `python scripts/bench_v3.py`（モジュール別 ms / generate tok/s / 学習 step / aten op 数 / ホスト読み出し回数）、`python3 -m unittest discover -s tests -t .`（90 テスト: 既存 70 + v3 パック 20、DDP gloo 2 プロセス検証を含む）
- 注意: ホスト読み出し回数は CPU 計測では実同期ではありません（GPU では同期になります）。CPU の小さな演算はこの共有環境で ±10〜20% ぶれるため、上表は同一プロセス内で旧/新を交互計測した paired 値の代表を載せています。


## 4. 構成

```
Goun-AI/
├── start.sh                # Mac 一発起動 (setup → データ → トークナイザ → 本格学習 → 対話 CLI)
├── kouun/                  # Python パッケージ
│   ├── __init__.py
│   ├── config.py           # KouunConfig と 0.05b〜7b のプリセット
│   ├── components.py       # RMSNorm, RoPE, SwiGLU, GQA Attention (sink), Mamba-2 SSD fallback + デコードキャッシュ
│   ├── moe.py              # DeepSeekMoE (group-limited routing, aux-loss-free bias, sparse / capacity / LoRA-MoE, ReMoE relu, ComputeController)
│   ├── model.py            # KouunLLM (KouunForCausalLM) + MTP 1 段 + KouunCache + パラメータ集計
│   ├── head.py             # AdaptiveLMHead (2 段 clustered softmax)
│   ├── losses.py           # chunked linear CE / z-loss / adaptive head NLL
│   ├── optim.py            # Muon (Newton-Schulz 直交化) + AdamW ハイブリッド
│   ├── engram.py           # Engram-Lite (N-gram ハッシュ表知識メモリ)
│   ├── mhc.py              # mHC 2-stream 残差 (Sinkhorn 二重確率)
│   ├── ssm_variants.py     # Mamba-3 SISO 簡略版 / KDA (torch 汎用)
│   ├── titans.py           # Titans-Lite (独立長期記憶ステート)
│   ├── mixer.py            # Adaptive Dataset Mixer + v5 ① Curriculum (ステージ進行 + val loss 適応)
│   ├── dedup.py            # v5 データ純化: 正規化完全重複 + Shingle MinHash 近重複 + 壊れ文フィルタ
│   ├── vocab.py            # 語彙サイズ一元ガード
│   ├── io_utils.py         # detect_device / resolve_compute_dtype / save_bundle / load_bundle (MPS/CUDA/XLA)
│   ├── data.py             # データローダー + CorpusSampler (GPU 常駐, v5 ⑧ repetition-aware) + --mix 比率キャップ + ソース分離 + EOS 境界整列
│   └── generate.py         # 自己回帰生成 (generate / generate_cached / generate_speculative: KV + Mamba-2 状態キャッシュ)
├── scripts/
│   ├── setup_mac.sh        # Mac ワンコマンドセットアップ
│   ├── train_tokenizer.py  # Byte-level BPE トークナイザ学習
│   ├── train.py            # 学習 (単一デバイス / torchrun DDP)
│   ├── chat.py             # ターミナル対話 CLI (--prompt で非対話も可, top_k/rep/stop 対応)
│   ├── clean_xuexi.py      # xuexi-data-1 クリーニング (Gemini.txt 解析・PII マスク → data/xuexi_clean.jsonl)
│   ├── prepare_corpus.py   # 多ソース学習データ取得 (HF 非 gated 8 ソース, manifest.json 付き)
│   ├── publish_release.sh  # 完成品を outputs/releases/kouun-<tag>.tar.gz にまとめ GitHub Release へ配布
│   ├── kaggle_train_t4x2.sh # Kaggle T4×2 節約 DDP 学習 (20 分で安全停止・FP16 保存・スモークテスト付き)
│   ├── kaggle_train_tpu.sh # Kaggle TPU (torch_xla) 学習 (--backend tpu --moe-mode capacity, --dry-run 対応)
│   ├── bench_optimizations.py # 最適化ベンチ (cached vs full 生成 / MoE sparse vs capacity)
│   ├── bench_v2.py         # v2/v3 ベンチ (Muon vs AdamW / logits_to_keep / vocab / LoRA-MoE / 4bit / 投機 / 各モジュール)
│   ├── bench_v3.py         # v3 ボトルネック解体ベンチ (モジュール別 ms / 生成 tok/s / 学習 step / aten op 数 / ホスト読み出し回数)
│   ├── bench_v4.py         # v4 ベンチ (packed MoE / CE モード / SFT テンプレート整合)
│   ├── bench_v5.py         # v5 ベンチ (Boundary Mask / Response Weight / Unlikelihood の CPU オーバーヘッド実測)
│   ├── eval_suite.py       # v5 ⑩ 固定評価スイート (eval/fixed_eval_suite.json の 16 問を固定シードで生成 → JSON)
│   ├── quantize_4bit.py    # グループ単位 INT4 PTQ (pure PyTorch)
├── eval/fixed_eval_suite.json  # v5 固定評価 16 問 (日本語/英語の挨拶・知識・解説・コード・要約・反復耐性)
├── tests/                  # ユニットテスト (python3 -m unittest discover -s tests -v; test_v5_features.py を含む全 134) 
└── ...
│   └── run_mac_demo.sh     # Mac 即起動 (ローカル完成品 → Release 取得 → ミニ demo フォールバック)
├── requirements.txt
├── .gitignore              # outputs/ data/ .venv/ *.safetensors *.bin __pycache__ などを除外（個人情報を含む生データはコミットしない）
└── README.md
```

学習・保存されるバンドル (`outputs/kouun-0.05b/`) の中身:

| ファイル | 内容 |
|---|---|
| `config.json` | KouunConfig |
| `model.safetensors`（safetensors が無ければ `pytorch_model.bin`） | 重み（tied な lm_head は省略して保存） |
| `tokenizer.json` | Byte-level BPE トークナイザ |
| `training_log.json` | 1 step 1 行の学習ログ + summary |
| `metadata.json` | パラメータ数・実装・精度・学習結果の要約 |
| `training_log_template.json` | 学習ログのスキーマ |

---

## 5. モデル規模プリセット

全規模共通: 層周期 `[SSM×3 → Attention×1]` / shared expert 1 / expert groups 4・top_k_groups 2 / MTP 1 段 / GQA + RoPE + QK-Norm + attention sink 1 token / weight tying。
語彙は `0.05b`・`0.1b` が 65,536、v8 の `0.25b`・`0.5b` は 16,384（tied、`--vocab-size auto` でトークナイザ実測に合わせる）。

| preset | 層数 | d_model | Q/KV heads | routed experts | top_k | expert_ff | max_seq_len | vocab | 総パラメータ | active |
|---|---|---|---|---|---|---|---|---|---|---|
| `0.05b` (既定) | 4 | 512 | 8/2 | 12 | 2 | 128 | 4,096 | 65,536 | 51.4M | 43.5M |
| `0.1b` | 12 | 512 | 8/2 | 12 | 2 | 192 | 4,096 | 65,536 | 99.2M | 63.8M |
| **`0.25b` (v8 主役)** | 20 | 768 | 12/3 | 12 | 2 | 288 | 4,096 | 16,384 | 253.8M | 121.1M |
| `0.5b` (v8 調整) | 20 | 1024 | 16/4 | 12 | 2 | 448 | 8,192 | 16,384 | 495.9M | 220.6M |
| `1.5b` | 28 | 1536 | 24/6 | 24 | 4 | 384 | 32,768 | 65,536 | 1,708.7M | 717.8M |
| `3b` | 32 | 2048 | 32/8 | 24 | 4 | 512 | 32,768 | 65,536 | 3,391.3M | 1,378.1M |
| `6b` | 36 | 2560 | 40/10 | 48 | 6 | 384 | 131,072 | 65,536 | 6,658.0M | 2,198.9M |
| `7b` | 40 | 2560 | 40/10 | 64 | 6 | 320 | 131,072 | 65,536 | 7,981.3M | 2,279.6M |

- 学習時は capacity factor 1.25 で expert 容量を制限（超過分はドロップ）、推論時はトークンドロップなし
- 推論生成ではトークナイザ語彙外の ID と `<|bos|>` / `<|pad|>` / `<|unk|>` を `-inf` マスク、`<|eos|>` で停止
- 任意カーネル (`mamba_ssm` / `flash_attn`) は未導入でも、純粋 PyTorch の等価 fallback で動きます

---

## 6. よくあるつまずき

- **`MPS: False` になる** → Apple Silicon でも古い環境や、Python が Rosetta 版だと MPS が無効になります。`python -c "import platform; print(platform.machine())"` が `arm64` か確認し、arm64 の Python 3.10+ で `.venv` を作り直してください（CPU でもそのまま動きますが遅いです）。
- **メモリ不足** → `--seq-len` と `--micro-batch` を小さくし、`--grad-accum` を増やす / `--checkpoint` を付ける。
- **`torchrun` が無い** → `python -m torch.distributed.run --standalone --nproc_per_node=2 scripts/train.py ...` と同じです。
- **データが変わったのに前にのトークン列が使われる** → キャッシュはデータ・トークナイザの指定から自動で別ファイル名になります。`--no-cache` でも無効化できます。
- **`safetensors` が無い** → 自動で `pytorch_model.bin` に保存・読込します（`pip install safetensors` 推奨）。
- **`prepare_corpus.py` で 1 ソースがエラーになる / 取得が遅い** → そのソースだけ `manifest.json` に `error` / `partial_error` として記録し、残りは続行します。`--retries 3` で読込再試行を増やす、`--sources` でそのソースを外して再実行する、のどちらかで続けられます（Kanji ではなく `wiki_ja` などのソース名を確認）。
- **`chat.py` で `�` や同じ文の繰り返しが出る** → `--repetition-penalty 1.15`（既定）・`--top-k 40`（既定）・`--temperature 0.6`（既定）が効いているか起動バナーを確認。demo の `vocab=600` では限界があるので、語彙 16384〜65536 で再学習（2-2 節）してください。
- **DDP で `find_unused_parameters=False` にしたい** → 既定 `--ddp-find-unused auto` が softmax router の sparse/capacity/lora で自動的に off（batched padded MoE は全 expert に 0 勾配が返る）にします。ReMoE（`--moe-router relu`）や `--compute-controller` では従来どおり on に戻ります。`--ddp-static-graph auto` は find_unused=False かつ `--checkpoint` なして on。
- **LoRA-MoE 学習時の capacity ドロップ** → v3 から `LoRAMoE` も学習時は capacity factor（既定 1.25）で expert ごとに上位 capacity 件だけを処理します（sparse expert と同じ容量意味論。aux-loss-free bias の負荷分散で通常はほぼドロップしません）。

**CPU 実測（`python scripts/bench_v3.py`、0.05B / vocab 16384 / 4 threads）**: 詳細は 3-f 節。LoRA-MoE eval 1.98x・学習 fwd+bwd 2.1〜2.6x、Mamba-2 cached prefill 1.15〜1.35x、generate_cached 16 tokens 105〜109 tok/s（1.05〜1.10x）、MoE の aten op 数は GPU パスで学習 744→327 / eval 230→72、学習ループのホスト読み出しは 13〜15→1 回/step。

---

## 7. v4 アップデート（Packed MoE・QA 形式整合・英語対話＆ SFT 仕上げ）

v3 実測で見つかった **速度ボトルネック (MoE 重み pack コピー / CE 投影)** と、
**品質問題 (`What is Python?` → `import numpy as np` 等)** をまとめて直したアップデートです。

### 7-1. Packed MoE パラメータ化 (`kouun/moe.py: PackedSwiGLUExperts`)

- v3 までは routed experts を `nn.ModuleList([SwiGLU ...])` で持ち、**毎 forward に `torch.cat` + `torch.stack` で**
  `[E, D, 2F]` / `[E, F, D]` へ pack し直して bmm していました（GPU の padded 経路）。
- v4 では最初から **packed パラメータ** `gate_up: [E, D, 2F]` / `down: [E, F, D]` を直接保持し、
  bmm がそのままパラメータを読むので pack コピーがゼロになります。
- **既存チェックポイント互換**: `state_dict()` は従来の `experts.{i}.gate_proj.weight` /
  `up_proj.weight` / `down_proj.weight` 形式で保存し、読み込み時は pre-hook で packed テンソルへ自動変換します
  （v2/v3 の `29733a0` の重みもそのまま `load_bundle` / `--resume` 可）。
- `moe.experts[e](x)` / `.gate_proj.weight` / `.grad` の旧インターフェースもビューとして残しています。
- `LoRAMoE` の autocast 時の重みキャストコピーも削減、`--optimizer muon` は packed 3D expert 重みを
  バッチ Newton-Schulz で引き続き直交化します (`is_muon_parameter`)。
- **Mamba-2 SSD backward の軽量化 (`kouun/components.py: ssd_chunked`)**: `dA_cs` は単調非増加なので
  下三角の `clamp(max=0)` を廃止し、上三角は `masked_fill(-inf)` → `exp=0` に変更。clamp が backward 用に
  保存していた `[B,H,C,Q,Q]` の中間テンソル (diff / cdiff) が残らなくなり、保存はキャッシュ済みの bool mask だけになります。
  forward・全入力の勾配が逐次参照と一致することを `tests/test_v4_features.py` で検証しています。

**CPU 実測 (`python scripts/bench_v4.py`, torch 2.16 CPU 4 threads, D=512 / F=128 / E=12 / top_k=2 / 512 tokens / cap=107 / 4 層)**

| 経路 | v3 (pack 方式) | v4 (packed) | 倍率 |
|---|---:|---:|---:|
| 1 層あたり pack コスト (`cat`+`stack`) | 1.73 ms | 0.00 ms | — |
| 4 層 forward | 24.7 ms | 6.9 ms | **3.58x** |
| 4 層 fwd+bwd | 56.8 ms | 23.7 ms | **2.40x** |

（eval 出力の最大絶対差 0.000e+00。CUDA の padded 経路では「pack コピー + メモリ」がそのまま消えるため、
T4×2 の学習 step でも同方向の短縮が見込まれます。）

### 7-2. QA が崩れる根本原因（調査結果）

`chat.py` のプロンプト形式 (`kouun/generate.py: format_prompt`) は:

- `qa_ja` → `## 指示\n<質問>\n## 回答\n`
- `qa_en` / `qa_code` → `## Instruction\n<質問>\n## Response\n`

v3 の `prepare_corpus.py` の **旧 8 ソース** が実際に出すテンプレートを HF の先頭行で確認すると:

| ソース | 出力テンプレート |
|---|---|
| wiki_ja / wiki_en / fineweb_ja / fineweb_edu / tinystories / stack_python | 生テキストのみ（テンプレート無し） |
| oasst_ja (llm-jp/oasst2-33k-ja) | `## 指示 … ## 回答 …`（日本語のみ） |
| code_ja (python-code-instructions-japanese) | `## 指示 … ## 回答 …`（**日本語の指示** + Python コード回答） |

→ **英語の `## Instruction … ## Response` は事実上学習データに存在しません**（xuexi_clean の Gemini 会話も
`--mix xuexi=0.05` の 5% 上限 + `--drop-code-heavy` でほぼ消える）。さらに英語側の回答らしい連続パターンは
`stack_python` の生コードと `code_ja` の Python 回答（例: `output` に `sklearn` を含む行が 745 件確認）なので、
見たことのない `## Response` の後は最頻の英語コードパターン `import numpy as np` / `from sklearn ...` に流れます。
`qa_ja` で質問文そのものが反復されるのも、対話形式が旧 8 ソース中 2 ソース（約 21%）しかなく、
0.05B・37.5M tokens では指示追従が未学習のまま「続きの自然な文」として質問の繰り返しが高確率になるためです。

**v4 の修正 (汎用の多言語 SFT。テスト問の答えを書くようなカンニングは一切しません):**

1. `scripts/prepare_corpus.py` に **非 gated の英語対話・指示ソース** を追加（HF datasets-server で実在確認済み）:

   | ソース | データセット | 重み | テンプレート |
   |---|---|---:|---|
   | dolly_ja | kunishou/databricks-dolly-15k-ja | 10 | `## 指示/## 回答` |
   | oasst_en | OpenAssistant/oasst1 (lang=en) | 14 | `## Instruction/## Response` |
   | dolly_en | databricks/databricks-dolly-15k | 6 | `## Instruction/## Response` |
   | alpaca_en | yahma/alpaca-cleaned | 8 | `## Instruction/## Response` |
   | code_en | sahil2801/CodeAlpaca-20k | 2 | `## Instruction/## Response` |

   旧 8 ソースの重みは不変（`--sources` で旧 8 だけ選んだときの配分も従来どおり）。全 13 ソース時の合計重みは 190。
   `oasst1` は 1 行 1 メッセージの木構造を `build_oasst1_conversations()` で会話に再構成します。
2. **`scripts/prepare_sft.py`（新規）**: 日本語 + 英語のクリーン SFT データセットを
   `{"text": ..., "source": ...}` の JSONL で生成（7 ソース: oasst_ja / dolly_ja / code_ja / oasst_en / dolly_en / alpaca_en / code_en）。
   出力は `## 指示/## 回答` と `## Instruction/## Response` の 2 形式に統一され、`sft_manifest.json` に
   ソース別件数・テンプレート別件数を記録します。
3. **`train.py --sft-data / --sft-dir / --sft-frac 0.15 / --sft-ratio 0.7`**:
   学習のラスト `--sft-frac`（既定 15%）で SFT データのサンプラーへ切り替え、バッチの `--sft-ratio`（既定 70%）を
   クリーンな指示→回答データにします（`--sft-dir data/sft` のようにディレクトリ指定も可。manifest は無視）。
   DDP (`torchrun`) でも各 rank が同じ SFT データからサンプルします。学習ログには `sft_phase` 列と
   `hyperparameters.sft_info`、`summary.sft_used/sft_steps` が入ります。
4. `chat.py --mode auto`: 入力に日本語 (かな/漢字)・韓国語が含まれれば `qa_ja`、英語なら `qa_en` を自動選択。
5. 既存 `--final-mix` は残しています（SFT 無効時や `--no-sft` のときの従来ブースト）。

### 7-3. CE モードの整理 (`--ce-mode auto|chunked|full`)

- `auto`: **CUDA は chunked（ピーク VRAM 削減）・CPU は full（1 回の大きい GEMM が速い）** のまま。
- chunked は `[N, V]` logits を作らずチャンクごとに linear+CE するので、CPU でも時間はほぼ同じで
  logits メモリを 1/8 に削減（下の実測）。`--head-mode adaptive` は 2 段ソフトマックスで tail を cluster ごとに計算。

**CPU 実測 (`scripts/bench_v4.py`, 2048 tokens / D=512 / V=16384)**

| モード | fwd+bwd (ms) | logits 目安 MB |
|---|---:|---:|
| full | 311.1 | 134.2 |
| chunked(256) | 313.0 | 16.8 |
| chunked(512) | 335.2 | 33.6 |
| chunked(1024) | 323.3 | 67.1 |
| adaptive (core=2048, cluster=256) | 316.9 | 17.2 |

### 7-4. Kaggle v4 実行コマンド

`kaggle_train_t4x2.sh` はステップ 2.5 で `prepare_sft.py` を自動実行し、学習に
`--sft-data data/sft/sft.jsonl --sft-frac 0.15 --sft-ratio 0.7` を渡します（`--no-sft` で無効化）。

```bash
# 一発 (corpus → xuexi clean → SFT データ → tokenizer → DDP 学習 → スモークテスト)
./scripts/kaggle_train_t4x2.sh

# 中身を明示する場合
python scripts/prepare_corpus.py --profile starter --out-dir data/corpus
python scripts/clean_xuexi.py --input /kaggle/input/datasets/zaicianri/xuexi-data-1 \
    --output data/xuexi_clean.jsonl --drop-apology --drop-code-heavy
python scripts/prepare_sft.py --out data/sft/sft.jsonl --max-per-source 12000
python scripts/train_tokenizer.py --data data/corpus,data/xuexi_clean.jsonl \
    --out outputs/kouun-0.05b/tokenizer.json --vocab-size 16384 --max-mb 128
torchrun --standalone --nproc_per_node=2 scripts/train.py \
    --data data/corpus,data/xuexi_clean.jsonl \
    --tokenizer outputs/kouun-0.05b/tokenizer.json --out outputs/kouun-0.05b \
    --preset 0.05b --vocab-size auto --steps 6000 --seq-len 256 \
    --micro-batch 24 --grad-accum 1 --save-every 200 --final-save-dtype float16 \
    --time-limit 1200 --lr-schedule wsd --optimizer adamw --beta2 0.95 --z-loss 1e-4 \
    --ce-mode auto --ema --ema-decay 0.995 --ema-start-frac 0.85 \
    --mix xuexi=0.05 \
    --sft-data data/sft/sft.jsonl --sft-frac 0.15 --sft-ratio 0.7
```

- 旧 v3 チェックポイントも `--resume` で読めます（legacy state_dict 自動変換）。ただしコーパス比率と
  SFT データが変わるため、品質比較は新規学習で行うのがおすすめです。
- ベンチ: `python scripts/bench_v4.py`、追加テスト: `tests/test_v4_features.py`（全 106 テスト）。

---

## 8. v5 アップデート（0.1B 既定・Boundary Mask・Token LR/完全 Resume・固定 Eval）

全 10 項目を実装し、既存 110 テスト + 新規 `tests/test_v5_features.py`（24 テスト）= **全 134 テスト合格**です。

### 8-1. 一覧

| # | 項目 | 実装 | 既定 |
|---|---|---|---|
| 1 | **0.1B 既定化** | `config.py` の `0.1b` プリセット (12 層: SSM 9 / Attn 3, d=512, Q/KV 8/2, 12+1 experts top-2, ff=192, vocab 16,384 → 総 ~74M / active ~39M)。`train.py --preset` 既定・`kaggle_train_t4x2.sh`・`kaggle_train_tpu.sh`・`start.sh` を 0.1b に。`0.05b` は完全維持 | `0.1b` |
| 2 | **GPU T4×2 フル活用 + OOM 自動フォールバック** | `MICRO_BATCH=32`、CUDA OOM を検知すると `24 → 16` へ自動降格してリトライ (`--no-oom-fallback` で無効)。`TIME_LIMIT=2400` (40 分)、`LR=8e-4`、DDP `static_graph=True` 維持 | MB=32 / TL=2400 / LR=8e-4 |
| 3 | **データ純化 + ⑧ Repetition-Aware Sampling** | `XUEXI_MAX_RATIO=0.0` (xuexi 不使用で Gemini 口調汚染を排除、opt-in で 0.01 など)。`prepare_corpus.py` / `prepare_sft.py` に `--dedup` (**既定 on**): `kouun/dedup.py` の正規化テキスト完全重複 + Shingle n-gram MinHash LSH 近重複 + 短文・記号過多・同文字連続の壊れ文フィルタ。`CorpusSampler(repetition_aware=True)` でエポックごとにブロックをシャッフルし均等抽出 (`--repetition-aware on`) | dedup on / xuexi 0.0 / RA on |
| 4 | **① Adaptive Data Curriculum** | `AdaptiveMixer(curriculum=True)`: 初期 (progress<0.35) general 80% → 中盤 (0.35〜0.70) general 50% / dialogue 50% → 後半 (≥0.70) dialogue (SFT) 80%。ロール内配分はソース別 val loss の適応比率で自動調整。**DDP 全 rank で動作**（rank 0 の重みを broadcast 同期） | `--curriculum auto` |
| 5 | **⑥ Sequence Packing + Boundary Masking** | `doc_ids_from_tokens(ids, bos_id)` の文書境界 ID を渡すと、Attention は **ブロック対角 causal + sink 維持** の SDPA マスク (`_sink_doc_mask`)、Mamba-2 SSD は **文書境界で状態リセット** (`ssd_chunked(..., doc_ids=)` は chunk をまたぐ境界も逐次再帰と数値一致)、Mamba-3/KDA も境界リセット。別文書トークンの漏れ 0 をテストで検証 | `--boundary-mask auto` (=on) |
| 6 | **③ Response-Weighted Loss** | `build_sft_token_weights`: `## 回答\n` / `## Response\n` 直前までのプロンプトトークンを `--sft-prompt-weight 0.2`、回答部分を `--sft-response-weight 1.0`。通常の事前学習文書は常に 1.0 (影響なし)。chunked/full CE 両対応 | prompt=0.2 / resp=1.0 |
| 7 | **⑤ Unlikelihood / Repetition Control** | 直近 `--unlikelihood-window 32` 内の既出トークン (同一文書のみ) を目標とする位置で `-log(1 - p(y))` を加算 (`--unlikelihood-weight 0.05`, `--unlikelihood-start-frac 0.6` で後半から係数を追加)。グラフ形状は毎 step 一定 (DDP static_graph 対応) | w=0.05 / start=0.6 |
| 8 | **⑨ Token-Based LR + 完全 Resume** | `--lr-schedule-unit tokens` (既定)。`lr_at_tokens(tokens_seen, total_tokens, tokens_per_step, ...)` で累計トークンから LR を引く。`training_state.pt` に optimizer (MuonAdamW は `_adamw_state` も含め `state_dict`/`load_state_dict` 対応)・scaler・EMA・`tokens_seen`・`step`・sampler RNG を保存し、`--resume` で **LR が初値に戻らず正しく続きから再開**。旧 v2/v3/v4 の重みのみディレクトリも「重みのみ読み込み」とログして再開可 | `--save-state on` |
| 9 | **⑦ EMA 最終比較採用** | 学習終了時に raw と EMA を同じ固定 eval で比較し `lm_loss` が低い方を `model.safetensors` に採用。`training_log.json` の summary と `metadata.json` の `training` に `raw_eval_lm` / `ema_eval_lm` / `selected_weights` を記録 | 常時 (--ema 時) |
| 10 | **⑩ Fixed Evaluation Suite + `chat.py --mode auto` 既定** | `eval/fixed_eval_suite.json` (16 問: 日英挨拶・事実知識・解説・コード・要約・反復耐性)、`scripts/eval_suite.py` (固定シード 20261223・固定条件・終了理由/反復率 (文字 4-gram)/文字数/トークン数/JSON 保存)。`chat.py --mode` の既定を **`auto`** に (日本語・韓国語→qa_ja / 英語→qa_en) | mode=auto |

### 8-2. CPU 速度影響の実測 (`python scripts/bench_v5.py --threads 4 --vocab-size 16384 --repeats 5`)

4 層 / d_model=256 / vocab=16384 / B=4 / T=128 / chunk=512 / z-loss=1e-4 の CPU 中央値。

| 構成 | step 全体 ms | overhead |
|---|---:|---:|
| baseline | 231.8 | - |
| Boundary Mask (⑥) | 236.1 | +1.9% |
| Response Weight (③) | 229.2 | -1.1% (誤差範囲) |
| Unlikelihood (⑤) | 229.2 | -1.1% (誤差範囲) |
| 全部 (⑥+③+⑤) | 240.2 | +3.6% |

- 損失 CE 部分だけ (full logits 経路) では Response Weight が +21.3%、Unlikelihood が +21.7% (logsumexp を CE/z-loss/Unlikelihood で共有するため、z-loss 既定 on の学習全体では誤差範囲〜数 % に収まる)。
- Unlikelihood の対象マスクは初回から計算し係数だけスケジュールするので、`--unlikelihood-start-frac` を跨いでも DDP static_graph のグラフ形状は不変。

### 8-3. Kaggle v5 一発実行コマンド

```bash
# 既定で v5 フルセット (0.1b / MB=32→OOM 24→16 / TIME_LIMIT=2400 / LR=8e-4 / xuexi=0.0 /
# boundary-mask / response-weight / unlikelihood / curriculum / repeat-aware / save-state / eval_suite)
./scripts/kaggle_train_t4x2.sh

# 明示する場合
./scripts/kaggle_train_t4x2.sh --preset 0.1b --micro-batch 32 --time-limit 2400 --lr 8e-4 \
    --xuexi-ratio 0.0 --curriculum auto --boundary-mask auto --sft-prompt-weight 0.2 \
    --unlikelihood-weight 0.05 --repetition-aware on --save-state on

# 固定評価スイートだけ手動で走らせる
python scripts/eval_suite.py --bundle outputs/kouun-0.1b --out outputs/kouun-0.1b/eval_suite.json

# 途中再開 (training_state.pt があれば optimizer/EMA/tokens_seen も完全復元)
./scripts/kaggle_train_t4x2.sh   # 同じ OUT_DIR で再実行するだけ

# ベンチ・テスト
python scripts/bench_v5.py
python3 -m unittest discover -s tests -t .   # 全 134 テスト
```

### 8-4. v5 関連の主な新フラグ (`scripts/train.py`)

- `--preset 0.1b` / `--lr 8e-4` (既定)
- `--boundary-mask auto|on|off`, `--sft-prompt-weight 0.2`, `--sft-response-weight 1.0`
- `--unlikelihood-weight 0.05`, `--unlikelihood-start-frac 0.6`, `--unlikelihood-window 32`
- `--lr-schedule-unit tokens|steps`, `--total-tokens 0`, `--save-state on|auto|off`, `--state-max-mb 4096`
- `--curriculum auto|off`, `--repetition-aware auto|on|off`
- `prepare_corpus.py` / `prepare_sft.py`: `--dedup` (`--no-dedup` で無効), `--near-dup` (`--no-near-dup`)


---

## 9. v6 アップデート（10分前提の学習システム・実用SFT・5種MoE・MLX/INT4/MTP推論）

v5 の互換を維持したまま、3 本柱を実装しました（新機能はすべてフラグ/プリセットで切替可能、既定は v5 互換）。

### 9-1. Pillar A: 10分前提（前処理別）の学習システム＆計算効率

#### 10分プリセット (`kaggle_train_t4x2.sh --ten-min`)

前処理（コーパス/SFT/トークナイザ）は別枠で、**学習ループだけを `TIME_LIMIT=600` 秒**に収めます。

```bash
./scripts/kaggle_train_t4x2.sh --ten-min --dry-run        # 設定確認
./scripts/kaggle_train_t4x2.sh --ten-min                  # 本番
```

`--ten-min` が入れる既定値（明示指定した項目は上書きしない）:

| 項目 | 値 | 意味 |
|---|---|---|
| `TIME_LIMIT` | `600` | 学習ループ 10 分で安全停止（前処理は別枠） |
| `LR` | `1.0e-3` | 10 分プリセット既定 Peak LR |
| `WARMUP_FRAC` / `WSD_DECAY_FRAC` | `0.03` / `0.35` | 短い warmup (3%) + 終盤 cooldown (WSD) |
| `EMA_DECAY` / `EMA_EVERY` | `0.985` / `4` | 軽量 EMA（4 step に 1 回更新、終盤 raw vs EMA を固定 eval 比較採用） |
| `MTP_WEIGHT_END` | `0.05` | MTP 重みを早期減衰し後半の勾配を本体 lm_loss へ |
| `PROGRESSIVE_SEQLEN` | `64,128,256` | 序盤は短文で step 数を稼ぎ後半に伸ばす（boundary mask と両立） |
| `SELECTIVE_LOSS_ALPHA` | `0.2` | 簡単すぎる低損失トークンの重みを `1 - α·exp(-ce)` に下げる |
| `DIFFICULTY_SAMPLING` | `auto` | per-block loss EMA に基づくオンライン難度サンプリング（DDP 全 rank 同期） |
| `DATA_PREFETCH` | `auto` | 非同期先読み（pinned memory / `non_blocking`） |
| `SFT_SOURCES` | `jp_curated_chat,jp_qa_reasoning,smol_smoltalk,dolly_ja,oasst_ja,code_ja,gsm8k_en` | 知識解説・自然日本語対話・実用コード説明寄り |
| `CORPUS_WEIGHTS` | `wiki_ja=36,fineweb_ja=28,oasst_ja=18,jp_qa_reasoning=12,jp_curated_chat=10,...` | 同上（知識解説・自然日本語対話・実用コード説明へ再配分） |
| `VOCAB_SIZE` | `16384` 維持 | `scripts/check_vocab_fertility.py` の実測根拠（下記） |

#### 前処理キャッシュ (`--cache-dir` / `--save-cache`)

前処理結果を Kaggle Dataset に置くと **corpus / SFT / tokenizer を自動検出してスキップ** します。

```
<cache>/corpus/manifest.json    # prepare_corpus.py の出力ディレクトリ
<cache>/sft/sft.jsonl           # prepare_sft.py の出力
<cache>/tokenizer.json
```

```bash
# 1) キャッシュ作成（1 回だけ）: /kaggle/working にコピーされる
./scripts/kaggle_train_t4x2.sh --ten-min --save-cache /kaggle/working/goun-cache

# 2) Kaggle の「New Dataset」で goun-cache をアップロード（Public/Private 任意）

# 3) 次回から再利用: --cache-dir で指定（または /kaggle/input/goun-cache に置けば自動検出）
./scripts/kaggle_train_t4x2.sh --ten-min --cache-dir /kaggle/input/goun-cache
```

自動検出パス: `/kaggle/input/goun-cache`, `/kaggle/input/goun-ai-cache`, `/kaggle/input/datasets/*/goun-cache`。
`--help` にも同じ手順を記載しています。

#### 語彙 8k vs 16k の実測 (`scripts/check_vocab_fertility.py`)

HF datasets-server から日英サンプル 11.60 MiB（wiki_ja 5.44 / wiki_en 1.81 / smol-smoltalk 2.42 / jp_qa_reasoning 1.20 / jp_curated_chat 0.72）を取得して 8192 と 16384 の BPE を学習・比較（結果は `eval/vocab_fertility.json`）:

| sample | 8192 tok (chars/tok) | 16384 tok (chars/tok) |
|---|---|---|
| Hello | 3 (1.67) `['H','ell','o']` | 2 (2.50) `['H','ello']` |
| Python | 2 (3.00) `['P','ython']` | 1 (6.00) `['Python']` |
| 日本語の首都は東京です | 5 (2.20) | 5 (2.20) |
| HTMLとは？ | 5 (1.40) | 4 (1.75) |
| Pythonとは？ | 4 (2.25) | 3 (3.00) |
| Hello を日本語で？ | 8 (1.50) | 6 (2.00) |
| 英語でこんにちはは？ | 9 (1.11) | 7 (1.43) |
| 全 14 サンプル合計 chars/token | **2.1415** | **2.4149** |

**判定: 16k 既定を維持**（8k は 14 サンプル中 9 件でトークン数が悪化、`Hello`→`H+ell+o` / `Python`→`P+ython`）。8k で軽量化したい場合は `--vocab-size 8192` を指定できます。

#### 計算効率

- `--compile auto|on`: 失敗時は eager に自動フォールバック（初期化失敗・実行時例外の両方）。`auto` は CUDA + `--moe-mode capacity` + 単一 GPU で有効。
- fused AdamW: CUDA で `fused=True` を試し、非対応時は `foreach=True` / 通常 AdamW に自動フォールバック（v5 から維持・テスト追加）。
- データ非同期先読み (`--data-prefetch auto|on|off`): CUDA かつ mixer 無しなら `PrefetchSampler`（バックグラウンドスレッド + pinned memory + `non_blocking`）。
- DDP: `gradient_as_bucket_view=True`（既定）+ `bucket_cap_mb=25`（既定）。
- デコード: greedy は **デバイス上だけで生成し host 同期を最後の 1 回に集約**（`decode_syncs=1`）。`chat.py` は多ターンで KV/SSM キャッシュを再利用（`ChatSession`、prefix 一致時のみ差分 feed、不一致は自動リセットで完全一致を保証）。

### 9-2. Pillar B: 実用データ品質・会話能力の根本改善

#### ノイズ除去強化 (`kouun/dedup.py` / `prepare_corpus.py` / `prepare_sft.py`)

- 対話ボイラープレート: 「オープンアシスタントです」「OpenAssistant」「As an AI language model」等の他 AI 自己紹介、「申し訳ありませんが…」「I'm sorry, but I don't have…」等の過剰謝罪、冒頭の「確かに！」「Absolutely!」相槌を `dialogue_noise_reason()` で判定し `NearDuplicateFilter` が noise として除外。
- コードノイズ: `#!/usr/bin/env`・`# -*- coding:`・`# Copyright`・`# Licensed under`・SPDX 等の行を `clean_code_text()` が除去。django の `migrations`（`django.db import migrations` / `class Migration(` 等）はファイルごと除外。`stack_python` / `code_ja` / `code_en` に適用。

#### 高品質・実用合成 SFT (`scripts/build_practical_sft.py`, 348 件)

`prepare_sft.py --include-practical`（既定 on）で自動統合。単体実行は `python scripts/build_practical_sft.py --out data/sft/practical_sft.jsonl`。

- **自己認識**: 「あなたは誰？」「Who are you?」→ 孤雲LLM として短く自然に名乗る
- **聞き返し**: 「首都はどこ？」→「どこの国の首都ですか？日本なら東京です。」「それは何？」「macOS」など
- **わからない**: 文脈不足の質問に「情報が足りずわかりません」/ "I don't know"
- **説明 vs コード**: 「Pythonとは？」「HTMLとは？」→ 説明文のみ（コードなし）／「コードを書いて」の時だけコード
- **基礎タスク**: 四則演算（`1+1を計算して`→`1 + 1 = 2 です。` 等 100+ 問）、日英翻訳（`Hello を日本語で？`→`こんにちは`、`英語でこんにちはは？`→`Hello` 等 100+ 問）、短い事実 Q&A（日本の首都は東京です 等）

#### 外部の高品質 JA/EN データセット追加（4 ソース、2026-12-24 に HF API + datasets-server で実在確認）

すべて `gated=false` / `private=false` を `https://huggingface.co/api/datasets/<repo>`、カラムと実 row を `https://datasets-server.huggingface.co/{splits,first-rows,rows,size}` で確認:

| 名前 | repo | ライセンス | 確認できた内容 |
|---|---|---|---|
| `jp_qa_reasoning` | `hotchpotch/japanese-qa-reasoning-100k` | ODC-By 1.0 | 106,101 rows / 257 MB。columns: `question`, `answer`, `reasoning` 等。日本語 QA 実 row 確認（例: 「生体認証の認知度が最も高い認証方法は何か？」→「指紋が最も高く…」） |
| `jp_curated_chat` | `Takenoko12345678/Japanese-SFT-Tengentoppa-Curated-12K` | CC-BY-4.0 | config default: 12,200 rows / 11.8 MB。`messages` (role/content)、`kind` (short/long)。自然な日本語チャット実 row 確認 |
| `smol_smoltalk` | `HuggingFaceTB/smol-smoltalk` | Apache-2.0 | 484,570 rows / 971 MB。`messages` + `source`（smol-magpie-ultra-short 270k, openhermes-50k 47k, self-oss-instruct 48k 等） |
| `gsm8k_en` | `openai/gsm8k` (config `main`, split `train`) | MIT | config main: 8,792 rows (train+test) / 2.7 MB。`question` + `answer`（`<<...>>` 注釈は読みやすい式に整形、`####` は "The answer is" に置換） |

`prepare_corpus.py` と `prepare_sft.py` の両方に追加（extractor: `qa` / `messages_pairs` / `gsm8k`）。ノイズ除去フィルタも新ソースに適用されます。

### 9-3. Pillar C: 5 種 MoE 拡張 ＋ 推論高速化パック

#### 5 種 MoE（すべて既定 off・単体フラグ切替、`KouunConfig` 検証付き）

| # | 機能 | train.py フラグ | config | 要点 |
|---|---|---|---|---|
| ① | Shared-Trunk + Micro-LoRA Experts | `--moe-micro-lora [--moe-micro-lora-experts 64] [--moe-micro-lora-rank 4]` | `moe_micro_lora`, `moe_micro_lora_experts`, `moe_micro_lora_rank` | 共通 SwiGLU 幹 (`base_ffn`) + 超軽量 LoRA Expert 64〜128 個（rank 4 既定）。`MicroLoRAMoE` が packed padded bmm 学習 / gather eval を継承 |
| ② | Split-Dim / Multi-Head MoE | `--moe-split-heads 2` | `moe_split_heads` | 隠れ次元 D を H 分割し、各サブベクトルが独立に group-limited top-k routing。担当 expert は `[D/H, F]` 行列なので **FLOPs・パラメータ数は通常 MoE と同等**（E^H の組み合わせ）。`SplitDimMoE` |
| ③ | Token-Difficulty Dynamic Top-K | `--moe-dynamic-topk [--moe-dynamic-topk-easy-thr 0.85] [--moe-dynamic-topk-hard-thr 0.62]` | `moe_dynamic_topk` 等 | 簡単トークン（top-1 重み ≥ easy）は **0 expert**（shared のみ）、通常 top-1、難トークン（≤ hard）は top-2。しきい値ゲートは sigmoid で微分可能 |
| ④ | Cross-Layer Shared Expert Bank | `--moe-shared-bank-size 2` | `moe_shared_bank_size` | 隣接 N 層で同一 Expert プール（`PackedSwiGLUExperts` / SplitDim heads / Micro-LoRA アダプタ）を共有。パラメータ数削減・L2 キャッシュ効率化 |
| ⑤ | Momentum Router | `--moe-router-momentum 0.5` | `moe_router_momentum` | 直前トークンの routing スコア（detach）を混合 `(1-m)·s_t + m·s_{t-1}`（文書境界でリセット）。T=1 decode は通常経路 |

#### Mixed INT4 量子化 (`scripts/quantize_4bit.py --mixed-fp16`)

- 2D 線形重み（attention/SSM/MoE/MTP）を **group_size=64** で INT4 対称量子化、**embedding / router / RMSNorm は FP16 維持**（router の `e_score_correction_bias` は FP32）。
- 重みサイズ・圧縮率・再展開誤差 (`max_abs_error`, `mean_abs_rel_error`) を出力。

```bash
python scripts/quantize_4bit.py --bundle outputs/kouun-0.1b --mixed-fp16 --verify
# → model-4bit-mixed-fp16.safetensors（embedding は fp16 のまま、線形層のみ INT4）
```

#### MTP 自己投機デコード

`generate_speculative` + `chat.py --speculative`（v3 から継続、v6 で greedy 完全一致をテストで固定）。CPU ベンチ (学習済み相当の小モデル) では **backbone forward 24 → 19**（23 tokens, accepted 10 / rejected 4, greedy 一致）。

#### MLX / Metal バックエンド（Apple Silicon 向け基盤）

```bash
pip install mlx   # macOS (Apple Silicon) のみ
python scripts/export_mlx.py --bundle outputs/kouun-0.1b --out outputs/kouun-0.1b-mlx --quantize int4
python scripts/chat_mlx.py --bundle outputs/kouun-0.1b-mlx --prompt "日本の首都は？"
```

- `scripts/export_mlx.py`: safetensors → MLX バンドル変換（MLX 無しでも量子化なし変換＋`--verify` は動作。`--quantize int4` は `mx.quantize` を使用し、MLX 未導入なら `pip install mlx` の案内を出して exit 2）。
- `scripts/chat_mlx.py`: MLX 利用可なら `kouun/mlx_model.py` で推論、未インストールなら明快な導入手順を表示して exit 2。
- **未検証（正直な注記）**: Linux sandbox では MLX が動かないため、`kouun/mlx_model.py` の実機 M2 Pro での数値一致・tok/s（目標 3,000+ tok/s）は **未計測** です。構文・変換ロジック・ガードは検証済み。実装は正しさ優先の参照実装（SSM は 1 トークンずつのキャッシュ再帰）で、高速化は次段階（チャンク SSD / `mx.compile` / Metal カーネル）の想定です。

### 9-4. CPU 実測ベンチ (`scripts/bench_v6.py`, 4 threads / micro_batch=2 / repeats=3)

`python scripts/bench_v6.py --repeats 3 --json eval/bench_v6_cpu.json` の実測:

#### 1) v5 既定 vs v6 10分設定（training step = forward + chunked CE + backward + optimizer）

| config | step ms | tok/step | tok/s | EMA cost/step ms |
|---|---|---|---|---|
| v5 default (16k, seq256, EMA every1) | 276.2 | 512 | 1853.7 | 4.26 |
| v6 10min (16k, seq128, EMA/4, selective .2) | 135.3 | 256 | 1892.7 | 0.47 |
| v6 10min (16k, seq256, EMA/4, selective .2) | 236.6 | 512 | 2163.7 | 0.52 |
| v6 10min (8k, seq256, EMA/4, selective .2) | 154.9 | 512 | 3304.7 | 0.41 |

- 16k 維持でも seq256 の 1 トークンあたり速度は 1854 → 2164 tok/s (+16.7%)、EMA 更新コストは 4.26 → 0.52 ms/step（1/8）。
- 8k は 3305 tok/s と速いが、上記 fertility 実測の通り分割品質が落ちるため 16k 既定。

#### 2) 5 種 MoE（d_model=256 / 4 層 / expert_ff=64 / vocab=4096, B=2 T=64, forward のみ）

| variant | total params | active params | fwd ms | tok/s |
|---|---|---|---|---|
| baseline (DeepSeekMoE) | 5,687,888 | 3,721,856 | 12.4 | 10326.4 |
| ①Micro-LoRA (64 experts r4) | 4,102,736 | 3,595,088 | 10.8 | 11876.1 |
| ②Split-Dim (heads=2) | 5,687,888 | 3,721,904 | 11.6 | 11019.8 |
| ③Dynamic Top-K | 5,687,888 | 3,721,856 | 11.2 | 11421.2 |
| ④Shared Bank (size=2) | 4,508,240 | 3,721,856 | 14.6 | 8765.4 |
| ⑤Momentum Router (0.5) | 5,687,888 | 3,721,856 | 15.2 | 8417.0 |

- ① はパラメータ -28%。② は通常 MoE と完全に同パラメータ数。④ はパラメータ -20.7%。
- ③ は未学習 random router では top-1 重みが 0.5 付近に集中し全トークン hard (2 expert) になるため active 削減は出ない（学習で router が尖ると easy/normal が増える。動作は `tests/test_v6_features.py::test_03_dynamic_topk_easy_zero_normal_one_hard_two` の作った router で easy=0 / normal=1 / hard=2 expert・active 平均 1.0 を検証）。

#### 3) MTP 自己投機デコード

| decode | backbone forwards | 生成 tokens | elapsed s | tok/s |
|---|---|---|---|---|
| 通常キャッシュ (greedy) | 24 | 23 | 0.047 | 488.2 |
| 自己投機 (MTP) | **19** | 23 | 0.096 | 240.7 |

- greedy 出力は完全一致（`greedy_match=True`）、backbone forward は 24 → 19（accepted 10 / rejected 4）。
- 極小モデル・CPU では MTP ブロックと Python オーバーヘッドが支配的なため wall-clock は遅い（forward 回数削減の効果はモデルが大きい実機で出る想定）。

### 9-5. v6 評価スイート (`eval/fixed_eval_suite_v6.json`)

v5 の 16 問に **ユーザー実ログ代表 7 問** を追加した 23 問（version 2）。同じ条件で走らせれば v5→v6 の改善を定量（反復率・文字数・停止理由）と定性（`reference` 列との比較）で比較できます:

`首都はどこ？` / `HTMLとは` / `Pythonとは` / `1+1を計算して` / `Hello を日本語で？` / `英語でこんにちはは？` / `あなたは誰？`

```bash
python scripts/eval_suite.py --bundle outputs/kouun-0.1b \
    --suite eval/fixed_eval_suite_v6.json --out outputs/kouun-0.1b/eval_suite_v6.json
```

`kaggle_train_t4x2.sh` の 5.5) は `eval/fixed_eval_suite_v6.json` があれば自動でそれを使います。

### 9-6. v6 新フラグ一覧 (`scripts/train.py`)

- `--warmup-frac 0.03`, `--wsd-decay-frac 0.35`, `--ema-every 4`, `--mtp-weight-end 0.05`
- `--progressive-seqlen 64,128,256`, `--selective-loss-alpha 0.2`
- `--difficulty-sampling auto|off`, `--difficulty-gamma 0.5`, `--difficulty-ema 0.9`
- `--data-prefetch auto|on|off`, `--compile off|auto|on`（実行時 fallback 追加）
- `--moe-micro-lora`, `--moe-micro-lora-experts`, `--moe-micro-lora-rank`, `--moe-split-heads`,
  `--moe-dynamic-topk`, `--moe-dynamic-topk-easy-thr`, `--moe-dynamic-topk-hard-thr`,
  `--moe-shared-bank-size`, `--moe-router-momentum`
- `kaggle_train_t4x2.sh`: `--ten-min`, `--cache-dir`, `--save-cache`, `--corpus-weights`,
  `--sft-sources`, `--no-practical` ほか上記に対応する環境変数

### 9-7. テスト・検証と未検証事項

- **テスト**: `python3 -m unittest discover -s tests -t .` → 既存 134 + 新規 `tests/test_v6_features.py` 31 = **165 テスト全合格**（CPU sandbox, 2 分弱）。
- `py_compile` 全対象・`bash -n scripts/kaggle_train_t4x2.sh`・`kaggle_train_t4x2.sh --ten-min --dry-run`・`prepare_corpus.py --dry-run`・`prepare_sft.py --dry-run` 合格。
- **未検証（環境制限）**:
  - Apple Silicon 実機 MLX (`kouun/mlx_model.py` / `chat_mlx.py` / `export_mlx.py --quantize int4`) の数値一致・M2 Pro tok/s（目標 3,000+ tok/s）は **未計測**（Linux sandbox に MLX なし）。
  - Kaggle T4×2 実走（10分プリセット・DDP・fused AdamW・torch.compile 実行時 fallback・CUDA での difficulty sampling / prefetch）は **未実施**（ローカル CPU 検証のみ）。
  - 外部 HF データセット 4 ソースは API と実 row で実在・ライセンス・非 gated を確認済みだが、大規模ダウンロードしての学習は未実施。

---

## 10. v7 アップデート（高密度データ・動的バッチ・MoE改善・純アルゴリズム高速化）

すべてハードウェア依存ゼロ・`--ten-min` 10 分厳守設計。既定はすべて従来と互換（既存チェックポイントそのまま）。

### 10-1. データ: 徹底掃除 + 超高密度 SFT + 固定 eval 窓

- **徹底掃除** (`kouun/dedup.py` `v7_clean_document`, `scripts/prepare_corpus.py --v7-clean` 既定 on):
  超長文カット（既定 12000 字）/ 記号羅列・装飾線の除去 / 文字化け文書の破棄 / 反復行の除去（同一行 2 回まで・反復だらけの文書は破棄）/ 硬すぎる文語比率の抑制。
- **超高密度 SFT** (`scripts/build_v7_dense_sft.py`, `prepare_sft.py --include-v7-dense` 既定 on で自動統合):
  3,618 件 = 基礎知識 QA 1,008（国・首都・都道府県・化学式・元素・科学/歴史/文化・用語定義・言い回しバリエーション）
  + 数学過程 1,762（四則・括弧・分数・小数・割合・一次方程式・数列・文章題をルールベースで正確生成）
  + 挨拶/雑談 258 + Abstention 156 + 形式タスク 84（要約/箇条書き/言い換え/タグ）+ 対訳 350（日英 340・韓中 10）。
- **固定 eval 窓** (`kouun/eval_windows.py`): `--save-eval-windows eval/fixed_eval_windows.pt` で評価用トークン窓を固定保存し、
  以後 `--eval-file eval/fixed_eval_windows.pt` で **100% 同一バッチ比較**（コーパスが変わっても同じ窓）。`training_log.json` の
  `hyperparameters.eval_windows.sha` に指紋を記録。

### 10-2. 学習ボトルネック解消

- **動的バッチ** (`--dynamic-batch`, `--dynamic-batch-first 16`, `--dynamic-batch-switch-frac 0.55`):
  `progress = elapsed/time_limit` の前半は micro_batch=16 で optimizer step 数を稼ぎ、55% 以降は 32 で安定収束。
  DDP は all_reduce で全 rank 一致。OOM 降格（24→16）でも `first=min(16, micro_batch)` で安全。`--ten-min` で既定 on。
- **aux-free router bias スケジュール** (`--router-bias-schedule linear`, `--router-bias-start-mult 2.5`, `--router-bias-end-mult 0.35`):
  更新率を序盤強め→終盤減衰させ、短ランでも一部 Expert が遊ばないよう追従を改善。`--ten-min` で既定 on。
- **永続データセットキャッシュ** (`--dataset-cache <dir>` / `--export-cache-dir <dir>`):
  読み専用キャッシュから corpus / sft / tokenizer / eval_windows.pt を数秒でリンク/コピーし前処理を丸ごとスキップ。

### 10-3. 純アルゴリズム高速化（推論・すべて既定 off のフラグ切替）

| 機能 | 場所 | 使い方 |
|---|---|---|
| Prompt Lookup Decoding | `kouun/generate.py` (`generate_cached(..., prompt_lookup=True)`) | プロンプト＋生成済みの n-gram 一致から 2〜4 トークン下書き → 1 forward で検証・確定。greedy と完全一致 |
| 多段 MTP | `config.mtp_steps=1..4`, `kouun/model.py`, `generate_speculative`, `--mtp-steps` | 段 d が token_{t+2+d} を予測。既定 1 段は従来 key (`mtp.*`) 互換、2 段以上は `mtp.{d}.*` |
| Adaptive Early Exit | `SpeedOptions(early_exit_margin=...)` (`kouun/accel.py` + `forward_with_cache`) | top1-top2 マージン高 → 残り層を飛躍。深い層ほど大胆。KV/SSM は state-only 更新で整合 |
| Margin-Driven MoD | `SpeedOptions(mod_threshold=...)` | 前層の残差変化量（\|\|Δ\|\|/\|\|x\|\|）が小さいトークンは中間層の Attention/Expert をスキップ |
| 2 段階層 lm_head | `TwoStageLMHead` / `attach_two_stage_head` / `SpeedOptions(two_stage_lm_head=True)` | 球面 k-means で代表 256 クラスタ → 上位クラスタ内だけ本計算。`scripts/export_two_stage_head.py` で保存可 |
| Cross-Layer Router Reuse | `SpeedOptions(router_reuse_cos=...)` | 前層 routing 入力とのコサイン類似度が高いトークンは前層 routing を再利用 |
| Dynamic Top-K (k=0/1/2) | `SpeedOptions(infer_dynamic_k=True, k0_conf_thr=0.85, k1_conf_thr=0.62)` | 確信度の高いトークンは routed expert を k=0（shared のみ）/ k=1 に間引き |

`SpeedOptions` は `generate_cached(..., speed=SpeedOptions(...))` か `model.set_speed_options(...)` で有効化。統計は `model.last_speed_stats`。

### 10-4. v7 ベンチ (`scripts/bench_v7.py` → `eval/bench_v7_cpu.json`)

```bash
python scripts/bench_v7.py --out eval/bench_v7_cpu.json
```

`--ten-min` の既定: `--dynamic-batch`（16→32）+ `--router-bias-schedule linear` + `--save-eval-windows outputs/kouun-0.1b/fixed_eval_windows.pt`
（キャッシュに `eval_windows.pt` があれば `--eval-file` で読み込み）+ `--include-v7-dense`。

### 10-5. v7 テスト

`tests/test_v7_features.py`（30 テスト）: 高密度データ・掃除・固定 eval 窓・動的バッチ・bias スケジュール・Prompt Lookup 一致・
2 段 lm_head 精度/速度・Early Exit/MoD・Router Reuse・k=0/1/2・多段 MTP・kaggle スクリプトの v7 フラグ。

---

## 11. v8 アップデート（0.25B 主役・学習データ強化・grad-checkpoint・省メモリ optimizer・30GB ストリーミング）

### 11-1. 0.25b プリセット（v8 の主役）と 0.5b の調整

| preset | 層数 | d_model | Q/KV | experts | ff | vocab | 総パラメータ | active |
|---|---|---|---|---|---|---|---|---|
| **`0.25b`（新規・主役）** | 20 (SSM 15 / Attn 5) | 768 | 12/3 | 12+1 top2 | 288 | 16,384 (tied) | 253.8M | 121.1M |
| `0.5b`（v8 調整） | 20 (SSM 15 / Attn 5) | 1024 | 16/4 | 12+1 top2 | 448 | 16,384 (tied) | 495.9M | 220.6M |

既存 `0.05b` / `0.1b` / `1.5b`〜`7b` はそのまま維持（後方互換）。

### 11-2. 0.25B 向け T4×2 理論 VRAM 試算と推奨設定

`python scripts/vram_estimate.py`（実測ではなく設計値。重み FP32・勾配 FP32・optimizer 状態・
活性キャッシュ・workspace の合算。T4 15.36 GiB/枚、安全域 90% = 13.8 GiB 以下を推奨）:

| preset | mb | seq | grad-checkpoint | optimizer-bits | 重み | 勾配 | optim | 活性 | 合計 | T4 収容 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.25b | 8 | 256 | off | 8 | 0.95 | 0.95 | 0.48 | 5.62 | **8.41 GiB** | YES |
| 0.25b | 16 | 256 | off | 8 | 0.95 | 0.95 | 0.48 | 11.25 | 14.03 GiB | hard (余裕なし) |
| 0.25b | 16 | 512 | **on** | **8** | 0.95 | 0.95 | 0.48 | 1.59 | **4.38 GiB** | YES（推奨） |
| 0.25b | 24 | 256 | on | 8 | 0.95 | 0.95 | 0.48 | 1.20 | 3.98 GiB | YES |
| 0.5b | 8 | 512 | **on** | **8** | 1.85 | 1.85 | 0.94 | 1.06 | **6.11 GiB** | YES（推奨） |
| 0.5b | 4 | 256 | off | 8 | 1.85 | 1.85 | 0.94 | 3.75 | 8.79 GiB | YES |

- **0.25b 推奨**: `micro_batch=16`, `seq_len=512`, `--grad-checkpoint`（ブロック単位、
  `torch.utils.checkpoint(..., use_reentrant=False)`）, `--optimizer-bits 8`, `LR=8e-4`,
  `--dynamic-batch`（前半 8 → 後半 16、切替 `0.25`）, `--router-bias-schedule linear`。
  勾配チェックポイントなしなら `mb=8, seq=256` が安全上限（`mb=16, seq=256` は 14.0 GiB で余裕なし）。
- **0.5b 推奨**: `micro_batch=8`, `seq_len=512`, `--grad-checkpoint`, `--optimizer-bits 8`, `LR=6e-4`,
  動的バッチ 前半 4 → 後半 8（切替 `0.25`）, OOM 時 8→4→2。参考までに `0.5b` の理論 VRAM は上表の 1 行。
- **省メモリ optimizer** (`--optimizer-bits 8|16`、`kouun/optim.py LowMemoryAdamW`): AdamW の
  optimizer states を 16=BF16 (4 B/param) / 8=ブロック int8 量子化 + FP32 scale (≈2.05 B/param) で保持。
  0.25B では状態 2.03GB → 約 0.52GB（1.5GB 節約）。int8 は exp_avg_sq を sqrt (RMS) 保存にして
  小さい値の量子化誤差による発散を防ぐ。
- `torch.compile` / fused AdamW / packed MoE は 0.25B の大きい行列演算で効きやすい（DDP 時は
  compile スキップ）。`kaggle_train_t4x2.sh` は DDP 前提で fused AdamW 自動・sparse 既定・`--optimizer-bits 8` 推奨。

### 11-3. 学習データ v8（`scripts/build_v8_dense_sft.py`）

`prepare_sft.py --include-v8-dense`（既定 on）で自動統合。`--v8-dense-weight` で priority 例を
オーバーサンプリング（2.0 で priority が 2 倍）。合計 6,536 件（unique）:

| category | 件数 | 内容 |
|---|---|---|
| knowledge_qa | 1,622 | 国・首都（逆引き/地域含む）・都道府県/地方・化学式・元素・物理/生物/地学・日本史/世界史・IT 用語 |
| math_step | 3,032 | **短い式 `1+2=` `3*4=`** 1,252 件 + **文章 `15 + 27 はいくつですか？`** 789 件 + 括弧/分数/小数/割合/一次方程式/数列/文章題 |
| logic_puzzle | 492 | 曜日計算・大小比較・条件推論・正誤判定 |
| dialogue | 250 | 1〜2 文の雑談・相槌・聞き返し・自己認識 |
| abstention | 786 | 存在しない概念（`猫の品種ギンガムキャット` 等）・未来予測（`2027年ノーベル賞` 等）・個人/リアルタイム情報 |
| explain_vs_code | 178 | **説明 105（コードを含まない簡潔な日本語）** + **コード 71（```...``` で返す）** の対比ペア（Python/HTML/CSS/JavaScript/SQL/JSON/API/Git 等） |
| format/translation | 176 | 要約・言い換え・日英対訳の追加 |

priority=True の 5,588 件は 2 段仕上げ SFT の最終フェーズ (`--sft-final-frac` / `--sft-dense-ratio`)
で優先的に繰り返され、10〜20 分ランでも `日本の首都は東京です` / `1+2=3` / `分かりません` が定着しやすくなる。

### 11-4. 2 段仕上げ SFT と動的バッチ

- `--sft-frac 0.22 --sft-final-frac 0.08 --sft-dense-ratio 0.8`:
  終盤 SFT フェーズのさらに最後 8% で、バッチの 80% を高密度コア（priority または
  `knowledge_qa/math_step/abstention/explain_vs_code/logic_puzzle`）から供給する。
  `--sft-dense-data` で専用ファイル指定も可。
- `--dynamic-batch-switch-frac` の v8 既定を `0.55` → **`0.25`** に前倒し（前半の小バッチ区間を短くし、
  大バッチ収束区間を長く取る）。関数 `dynamic_micro_batch_at` の既定 0.55 は既存テスト互換のため維持。

### 11-5. 30GB 級 `scale30g` とストリーミング / ローリングシャード

`prepare_corpus.py --profile scale30g`（30 GiB 目標、V8 品質バランス `V8_QUALITY_WEIGHTS`:
wiki_ja=30, jp_qa_reasoning=14, jp_curated_chat=14, smol_smoltalk=12, fineweb_ja=12, ... で
ノイズの多い Web を抑え QA・厳選対話・数学を厚く）。ただし小さい HF データセットは上限に達すると
枯渇するため、実 30GiB は主に wiki_ja / wiki_en / fineweb 系が埋める点に注意。

**ディスクに 30GB 全部置かない**ために `scripts/stream_shards.py` を使う:

```bash
# 計画だけ確認
python scripts/stream_shards.py --profile scale30g --max-disk-gb 4 --shard-mb 512 --dry-run

# 実取り込み: シャードごとに 取得 → トークン化 → 生テキスト即削除 → 学習 → 古い .npy 削除
python scripts/stream_shards.py --profile scale30g --max-disk-gb 4 --shard-mb 512 \
  --tokenizer outputs/kouun-0.25b/tokenizer.json \
  --train-cmd "python scripts/train.py --data {shard} --tokenizer outputs/kouun-0.25b/tokenizer.json --preset 0.25b --out outputs/kouun-0.25b --resume outputs/kouun-0.25b"
```

- シャードは `tokens/shard_000001.npy`（int32）。`train.py --data` に `.npy` を直接渡せる
  （`kouun.data.token_shards_from_paths`）。
- 状態は `<out-dir>/state.json` に保存し、`--resume`（既定で自動）・`docs_done` スキップで継続可能。
- `--simulate-consume` で学習なしにローリング削除を確認できる。テストは `tests/test_v8_05b.py`。

### 11-6. 30GB（≈7〜10B トークン）を T4×2 で 1 周する現実的な所要時間試算（正直な幅）

前提: 30 GB × 10^9 / 3.2 B/token ≈ **9.4B トークン**。tok/s は 0.1b 実測（AdamW 約 31k tok/s）からの概算で、
0.25b は active 2.8×・総容量 3.4×、0.5b はさらに大きいため実測は下振れし得る。

| preset | 想定 tok/s | 30GB 1 周の時間 | 日数 | Kaggle 9h セッション数 | 無料枠 30h/週 での期間 |
|---|---|---|---|---|---|
| **0.25b** | 11k–15k | **174–237 時間** | **7.2–9.9 日** | 19–26 回 | 5.8–7.9 週間 |
| `0.5b` | 6k–8k | 326–434 時間 | 13.6–18.1 日 | 36–48 回 | 10.9–14.5 週間 |

- つまり 30GB を 1 周するのは T4×2 の連続計算で **1〜2 週間規模**、Kaggle の 30h/週枠では
  **1〜3 か月規模**の長期プロジェクト。まず 10〜20 分ランで賢さを確認し、`--resume` でシャードを
  足していく運用を推奨。数字は `python scripts/vram_estimate.py --gb 30` で再計算できる（すべて概算・未実走）。

### 11-7. Kaggle スクリプト v8 の使い方

```bash
# 0.25b 主役（推奨既定が自動適用: mb16, seq512, grad-checkpoint, optimizer-bits 8,
#                dynamic-batch 8→16 switch=0.25, router-bias linear, 2 段 SFT, v8 dense）
MODEL_SIZE=0.25b ./scripts/kaggle_train_t4x2.sh --ten-min      # または --twenty-min

# 0.5b（mb8, seq512, grad-checkpoint, bits8, dynamic 4→8, LR 6e-4, OOM 8→4→2）
MODEL_SIZE=0.5b ./scripts/kaggle_train_t4x2.sh --ten-min

# 既定の 0.05b / 0.1b / 既存 dry-run は従来どおり（--preset 0.1b / mb32 / LR 8e-4）
./scripts/kaggle_train_t4x2.sh --dry-run
```

### 11-8. v8 テスト

`tests/test_v8_05b.py`（20 テスト）: 0.25b config/params、理論 VRAM 推定、eval 窓互換、
grad-checkpoint の forward/backward/loss 一致、省メモリ optimizer の精度・メモリ、2 段 SFT + grad-checkpoint +
optimizer-bits 8 の tiny train、v8 データ件数・`1+2=`・対比ペア・Abstention、オーバーサンプリング、
scale30g 品質重み、ローリングシャード削除・resume のモック、kaggle スクリプト 0.25b/0.5b/20分/互換 dry-run。
合計 **240 テスト全合格**（既存 220 + 新規 20）。

### 11-9. 未検証

- Kaggle T4×2 実走（0.25b / 0.5b の実 tok/s、実 VRAM ピーク、8-bit optimizer の loss 安定性、
  30GB ストリーミングの実 HF ダウンロード）は未実施（本環境は CPU のみ）。理論値・CPU 検証のみ。

---

## 12. v8.1 アップデート（「分かりません。」過剰根治・知識増厚・0.25B 高速化・バグ修正）

v8（`11211dd`、0.25b / TIME_LIMIT=900）の実機ログで `こんにちは`・`あなたは誰`・`日本の首都は`・`え？`・
`私は誰`・`Python` がみな `分かりません。` と返る誤爆が判明（23 問 eval: `avg_rep=0.0373`、`341 steps /
4.57M tokens / ~5,023 tok/s`、VRAM ピーク 5.65 GB allocated・nvidia-smi 6,049 MiB / 15,360 MiB、
`load_ratio median 3.50`）。v8.1 は次の 4 本柱で対処する。

### 12-1. 高密度 SFT v8.1（`scripts/build_v8_dense_sft.py`）

| category | v8 | v8.1 | 変更点 |
|---|---:|---:|---|
| knowledge_qa | 1,622 | **2,462** | 首都 7 種言い回し (疑問符なし含む)・逆引き・単位 56・一般常識 188・IT 用語 70 語 (300) |
| math_step | 3,032 | 1,630 | 「1+2=」「3*4=」「15 + 27」等の正例は維持し、比率 46% → 27% に調整 |
| logic_puzzle | 492 | 507 | 現状維持 |
| dialogue | 250 | **318** | 「こんにちは」「おはよう」「hi」「え？」「あなたは誰」「私は誰」等の裸形を追加 |
| **abstention** | **786 (12.0%)** | **121 (2.0%)** | ギンガムキャット・2027 年ノーベル賞・個人情報/リアルタイムだけに限定 |
| explain_vs_code | 178 | **496** | 全 IT 用語に説明のみ (コードなし)。単語単体「Python」「Rustとは」も |
| translation | 170 | **470** | 185 語 × 両方向 (日→英 / 英→日) |
| format_task | 6 | 6 | 現状維持 |
| **合計** | 6,536 | **6,010** | priority 4,655 件 |

- 普通の質問・挨拶・説明の回答には「分かりません」を一切入れない（誤爆の元を断つ）。
- 回帰チェック 9 問（`こんにちは` / `あなたは誰` / `日本の首都は` / `え？` / `私は誰` / `Python` /
  `Pythonとは` / `1+2=` / `ギンガムキャット`）を全て収録。
- **最終 2 段仕上げ SFT の abstention 上限キャップ**: `train.py --sft-dense-abstention-cap 0.04`（既定 4%）。
  `cap_abstention_ratio()` が高密度コア中の abstention を決定的に間引き、非 abstention は全件残す。
  v8.1 データ + v7 dense + practical の高密度コアは 8,190 件中 abstention 297 件 (3.63%)、weight=2.0 で
  上限超過する分を自動で間引く。

### 12-2. 合成 SFT 打ち切りバグ修正（`scripts/prepare_sft.py`）

- 従来は `--max-per-source 4000`（ten-min 既定）が `practical` / `v7_dense` / `v8_dense` にも掛かり、
  v8_dense (6,536 件) が 4,000 件で打ち切られていた。
- v8.1: `--max-per-source` は HF ソースだけに適用。合成 SFT は新設の `--max-synthetic-per-source`
  （既定 0 = 無制限）で別枠に制御する。manifest に `max_synthetic_per_source` を記録。

### 12-3. コーパス weights-profile v8_1（`scripts/prepare_corpus.py`）

- `--weights-profile v8_1`（`scale30g` の既定）を追加。既存 17 ソースのみ（gated 追加なし）。
- 知識/QA/教育系 = 132/167 (79.0%)、コード系 = 7/167 (4.2%)、Web 雑多 = 8/167 (4.8%)。
  - 例: `wiki_ja 30→40`, `wiki_en 10→16`, `fineweb_edu 12→18`, `jp_qa_reasoning 14→18`,
    `jp_curated_chat 14→16`, `gsm8k_en 4→6` / `fineweb_ja 12→8`, `code_ja 5→3`, `code_en 2→1`,
    `stack_python 4→3`, `oasst_ja 14→10`。
- 従来の `--weights-profile v8` は後方互換のため残す。Kaggle ten-min の `CORPUS_WEIGHTS` も v8.1 に更新。

### 12-4. 0.25b 学習速度・Load Balance（`scripts/kaggle_train_t4x2.sh`）

| 項目 | v8 | **v8.1** | 理由 |
|---|---:|---:|---|
| grad_checkpoint (0.25b 既定) | ON | **OFF** | 再計算をやめ 1.3〜1.8× の tok/s 向上を狙う |
| seq_len | 512 | **256** | 同じ VRAM でバッチを増やせる・注意計算も減る |
| micro_batch | 16 (dynamic 8→16) | **12 (dynamic 8→12)** | 理論 VRAM 11.22 GiB（実測誤差込みでも 15.36 GiB に収まる） |
| 理論 VRAM | 4.38 GiB | **11.22 GiB** | v8 実測 6.0 GB / 15.4 GB の遊びを活用 |
| router bias mult | 2.5→0.35 | **4.0→1.0** | `load_ratio median 3.50` 対策: 減衰を緩やかにし終盤も 1.0x |
| OOM フォールバック | mb 8→4→2 | **mb12/gc0 → mb12/gc1 → mb6/gc1 → mb3/gc1 → mb2/gc1** | OOM 時のみ grad_checkpoint を自動 ON |

- 0.25b: `micro_batch=12 / seq_len=256 / grad_checkpoint=0 / optimizer_bits=8 / LR=8e-4 /
  dynamic_batch 8→12 (switch=0.25) / router-bias linear 4.0→1.0 / SFT_FINAL_FRAC=0.08 /
  SFT_DENSE_ABSTENTION_CAP=0.04 / corpus weights_profile=v8_1`。
- 0.5b は従来どおり `grad_checkpoint=1 / mb8 / seq512`（router bias 4.0→1.0・v8_1 重み・abstention cap は共通）。
- 新オプション: `--router-bias-start-mult` / `--router-bias-end-mult` / `--corpus-weights-profile` /
  `--max-synthetic-per-source` / `--sft-dense-abstention-cap`。

### 12-5. 回帰指標 `false_abstention_rate`（`scripts/eval_suite.py`）

- 新規 `eval/regression_v8_1_userlog.json`（9 問）と、`eval_suite.py` の集計:
  - `false_abstention_rate`: 本来答えられる 8 問のうち「分かりません」系を返した割合（低いほど良い）。
  - `abstention_recall_gingham`: `ギンガムキャット` に正しく abstention できたか。
- レポート JSON に `regression` ブロックと `summary.false_abstention_rate` を追加。既存の
  `eval/fixed_eval_suite_v6.json`（23 問）はそのまま。Kaggle スクリプトは v6 評価の後に回帰スイートも実行する。

### 12-6. テスト

`tests/test_v8_1_features.py`（21 テスト）+ `tests/test_v8_05b.py` 更新。合計 **261 テスト全合格**。

---

## 13. v9 アップデート（極限高速化パック: SSD撤去 turbo / compile / FP16 CE / 同期撤去）

T4×2 の実測プロファイル (`mb=32, seq=256, FP16 AMP, DDP=796.5 ms/step = 20,570 tok/s, MFU 4.5%`) で確定した
ボトルネックを潰す **opt-in 高速化パック**。既存プリセット・既定挙動は完全互換のまま。

| 実測ボトルネック | 実測 | v9 の対策 |
|---|---:|---|
| SSM (Mamba-2 SSD) 9 層 | fwd 145ms / 帰属 395.7ms (52.5%) | **`0.1b_turbo`**: 全 12 層 GQA Attention (3 層の実測 11.9ms 基準) + Dense SwiGLU ff576 |
| eager 実行 | compile default 単体で 1.62× | `--compile default` 既定化 (DDP でも有効)、`bincount` / boolean-mask index の graph break を全廃 (fullgraph 検証済み)、`reduce-overhead` は `cudagraph_mark_step_begin()` 対応 |
| FP32 logits の実体化 (lm_head+CE+MTP) | fwd 43.7ms + bwd ~100ms | `--ce-fp16` (FP16/BF16 logits のまま log_softmax、`[chunk,16384]` FP32 copy 廃止)、`--mtp-ce-every 2` (MTP CE 半周期)、`--mtp-skip-weight 0.02` (終盤 MTP CE 省略、パラメータはゼロ寄与でグラフ接続) |
| MoE dispatch `index_add` / bmm | fwd 62.7ms (16%) | `turbo` は `--ffn-arch dense --dense-ff 576` で Dense SwiGLU に置換 (`--ffn-arch moe` で従来 MoE も選択可) |
| 同期・小 H2D | finite check 139.6ms (wall)、difficulty .cpu().tolist 37.5ms、cudaMemcpyAsync 204回/step | `--finite-check-every N` (GradScaler まわりは scale 減少で skip 検知)、`--difficulty-update-every N` (デバイス保持＋まとめ flush、numpy ループ廃止)、mask スカラー / SFT pattern テンソルを起動時キャッシュ |
| DDP | allreduce +42.4ms | `--ddp-bucket-cap-mb` 既定 25→**100**、難度 allreduce も flush 時のみ |
| 会話品質 (過学習) | train lm 1.59 vs eval 4.74 | 0.1b / 0.1b_turbo のスクリプト既定に `SFT_FINAL_FRAC=0.04` (穏やか)・`router_bias 4.0→1.0`・`sft_dense_abstention_cap 0.04` をプリセット化、turbo は対話比率を厚め (`jp_curated_chat=24, oasst_ja=16, dolly_ja=12, smol_smoltalk=16`) |

### 13-1. 新プリセット `0.1b_turbo`

| preset | 層構成 | FFN | 総パラメータ | active |
|---|---|---|---:|---:|
| `0.1b` (既存互換) | SSM 9 + Attn 3 | MoE 12+1 top2 ff192 | 73,991,520 (vocab 16384) | 38,602,080 |
| **`0.1b_turbo`** | **Attn 12 (SSM 0)** | **Dense SwiGLU ff576** | **28,951,272 (vocab 16384)** | **28,951,272** |

※ `0.1b_turbo` の `dense_ff=576` は MoE active 3 expert 分 (3×512×192) と同容量。`--attn-window W` で sliding window も選択可。

### 13-2. 新フラグ (`scripts/train.py`)

```
--preset 0.1b_turbo | --fast-arch turbo | --ffn-arch moe|dense | --dense-ff N | --attn-window W
--compile off|auto|on|default|reduce-overhead   (CUDAGraphs は cudagraph_mark_step_begin 済み)
--ce-fp16                                         FP16/BF16 logits のまま log_softmax + CE
--mtp-ce-every N / --mtp-skip-weight W            MTP CE の半周期化 / 終盤省略
--finite-check-every N                            loss/grad 有限性 .item() を N step に 1 回
--difficulty-update-every N                       DifficultyBlockSampler の更新を N step にまとめ
--ddp-bucket-cap-mb MB                            既定 100 (旧 25)
```

### 13-3. Kaggle T4×2・2 分判定コマンド

```bash
# 既存のキャッシュ (corpus/sft/tokenizer) がある Kaggle 環境で:
./scripts/kaggle_train_t4x2.sh --preset 0.1b_turbo --ten-min --time-limit 120 --steps 0 \
  --save-every 0 --no-eval-suite --cache-dir /kaggle/input/goun-cache
# (--cache-dir 省略でも /kaggle/input/goun-cache 等を自動検出)

# 直接 torchrun で回す場合 (data/ と tokenizer が既にある前提):
torchrun --standalone --nproc_per_node=2 scripts/train.py \
  --data data/corpus --tokenizer outputs/kouun-0.1b_turbo/tokenizer.json --out outputs/kouun-0.1b_turbo \
  --preset 0.1b_turbo --vocab-size auto --steps 0 --time-limit 120 --seq-len 256 --micro-batch 32 \
  --compile default --ce-fp16 --mtp-ce-every 2 --mtp-skip-weight 0.02 \
  --finite-check-every 4 --difficulty-update-every 8 --ddp-bucket-cap-mb 100 \
  --difficulty-sampling auto --selective-loss-alpha 0.2 --z-loss 1e-4 --mtp-weight-end 0.02 \
  --ema --ema-every 4 --ema-decay 0.985 --log-every 5 --save-every 0
```

判定はログの `tokens ... | <elapsed>s`（または `training_log.json` の `tokens_seen` / `elapsed_sec`）から
`tok/s = tokens_seen / elapsed_sec` を算出（global = 2 GPU 合計、8192 tok/step/rank × 2）。
基準: baseline 20,570 tok/s → **≥ 68k tok/s (`step ≤ ~235ms`) で 4×**。

### 13-4. CPU ベンチ (`scripts/bench_v9.py`)

`python scripts/bench_v9.py --device cpu --size tiny --variants baseline,turbo,turbo_ce16` で CPU でも比較可能
(tiny 構成: n_layers 4, d_model 128, vocab 1024)。

### 13-5. テスト

`tests/test_v9_speed.py` (33 テスト) を追加。既存 261 + 新規 33 = **294 テスト全合格**、`py_compile` / `bash -n` 合格。
