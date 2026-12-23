# 孤雲LLM (Goun-AI)

Mamba-2 (SSD) + GQA Attention (RoPE / QK-Norm / attention sink) + DeepSeekMoE + MTP 1段 を組み合わせた
ハイブリッド言語モデル「孤雲LLM」の学習・推論リポジトリです。
**Mac (Apple Silicon の MPS / Intel の CPU)** と **Kaggle の GPU T4×2 (DDP で 2 枚同時使用)** の両方に対応しています。

- モデル規模プリセット: `0.05b`（既定） / `0.1b` / `0.5b` / `1.5b` / `3b` / `6b` / `7b`
- 学習データ: ローカルファイル (`.txt` / `.jsonl` / `.csv` / `.parquet` ...) と Hugging Face `datasets` のストリーミングに両対応
- 精度: T4 では FP16 autocast + GradScaler、BF16 対応 GPU は BF16、Mac は FP32（router / norm / sink / SSM 統計は常に FP32）

---

## 1. Mac での最短手順（コピペ用）

```bash
git clone https://github.com/search3958/Goun-AI.git
cd Goun-AI
./scripts/setup_mac.sh          # ツールのインストール（.venv 作成・pip install・MPS 確認）
./scripts/run_mac_demo.sh       # ミニコーパス → トークナイザ → 極小学習 → chat.py まで 1 コマンド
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

### ミニ demo (`scripts/run_mac_demo.sh`) がやること

`outputs/demo/` に小さな日本語・英語・コードのコーパスを作り、
トークナイザ学習 → 極小モデル (`d_model=64`) で 30 step 学習 → `chat.py` で答えを生成、まで一気に確認します（数十秒〜）。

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

### 2-2. トークナイザ学習（Byte-level BPE）

```bash
python scripts/train_tokenizer.py --data data/ --out outputs/kouun-0.05b/tokenizer.json --vocab-size 65536
```

- 特殊トークン: `<|bos|>=0, <|eos|>=1, <|pad|>=2, <|unk|>=3`
- `--vocab-size` は上限（既定 65536）。データが小さければ実際の語彙はもっと小さくなります
- 埋め込みテーブルの語彙数はモデル側の `vocab_size`（既定 65536）と一致し、`--vocab-size auto` でトークナイザ実測に自動で合わせられます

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

主なオプション: `--temperature`（0 で greedy、既定 0.8）, `--top-p`（既定 0.9）, `--max-new-tokens`（既定 128）, `--device`, `--seed`。
対話中は `/mode qa_ja|qa_en|raw`, `/temp 0.5`, `/top_p 0.9`, `/max 256`, `/seed 1234`, `/help`, `/quit` が使えます。

---

## 3. Kaggle の GPU T4×2 で DDP 学習（2 枚とも使う）

Kaggle Notebook の **Accelerator: GPU T4 x2** で、`Goun-AI` を clone（またはコードを配置）して次の 3 ステップ。
`torchrun --nproc_per_node=2` で 2 枚の T4 を分散データ並列 (DDP / NCCL) で使います。

```bash
# 0) 依存（Kaggle は torch / tokenizers 等はプリインストール。datasets など不足分だけ入れる）
pip install -q safetensors tqdm datasets

# 1) トークナイザ学習（データは Kaggle Dataset のパス）
#    例: /kaggle/input/xuexi-data-1 や /kaggle/input/datasets/zaicianri/xuexi-data-1
python scripts/train_tokenizer.py \
  --data /kaggle/input/datasets/zaicianri/xuexi-data-1 \
  --out outputs/kouun-0.05b/tokenizer.json

# 2) T4×2 で DDP 学習
torchrun --standalone --nproc_per_node=2 scripts/train.py \
  --data /kaggle/input/datasets/zaicianri/xuexi-data-1 \
  --tokenizer outputs/kouun-0.05b/tokenizer.json \
  --out outputs/kouun-0.05b \
  --preset 0.05b \
  --steps 600 --seq-len 256 --micro-batch 8 --grad-accum 1 \
  --time-limit 0 --save-every 200

# 3) 対話・生成（学習したバンドルをそのまま読む）
python scripts/chat.py --bundle outputs/kouun-0.05b --prompt "日本の首都はどこですか？"
```

DDP のポイント:

- `RANK` / `LOCAL_RANK` / `WORLD_SIZE` が環境変数にあれば自動で `init_process_group("nccl")` + `DistributedDataParallel` になります（CPU の 2 プロセス検証では `gloo` を自動選択）
- **実効バッチ = `--micro-batch` × `--grad-accum` × GPU 枚数 (2)**。`tokens/step` はログに表示されます
- **router の aux-loss-free bias**: 各 rank の expert 負荷 (トークン数) を `all_reduce(SUM)` で合算してから、全 rank で同じ bias 更新をします
- MoE は expert によってルーティングされない（パラメータが未使用になる）ことがあるため `find_unused_parameters=True` を使っています
- T4 (compute capability 7.5) は **FP16 autocast + GradScaler**（重み・router・RMSNorm・sink・SSM 統計は FP32 のまま）
- チェックポイント・`training_log.json` の保存は **rank 0 のみ**。時間上限 `--time-limit` は全 rank 同じ判断で止まります
- トークン列は rank 0 が作って `outputs/kouun-0.05b/.cache_tokens_*.npy` にキャッシュし、他 rank はそれを読みます（`--no-cache` で無効化）
- `--standalone` が使えない環境では `--master_addr 127.0.0.1 --master_port 29500 --rdzv_backend static --rdzv_endpoint 127.0.0.1:29500` で代用できます

---

## 4. 構成

```
Goun-AI/
├── kouun/                  # Python パッケージ
│   ├── __init__.py
│   ├── config.py           # KouunConfig と 0.05b〜7b のプリセット
│   ├── components.py       # RMSNorm, RoPE, SwiGLU, GQA Attention (sink), Mamba-2 SSD fallback
│   ├── moe.py              # DeepSeekMoE (group-limited routing, aux-loss-free bias, capacity factor)
│   ├── model.py            # KouunLLM (KouunForCausalLM) + MTP 1 段 + パラメータ集計
│   ├── io_utils.py         # detect_device / resolve_compute_dtype / save_bundle / load_bundle
│   ├── data.py             # 柔軟なデータローダー (.txt/.jsonl/.json/.csv/.parquet, HF datasets)
│   └── generate.py         # 自己回帰生成 (greedy / temperature + top_p, 語彙外・特殊トークンマスク)
├── scripts/
│   ├── setup_mac.sh        # Mac ワンコマンドセットアップ
│   ├── train_tokenizer.py  # Byte-level BPE トークナイザ学習
│   ├── train.py            # 学習 (単一デバイス / torchrun DDP)
│   ├── chat.py             # ターミナル対話 CLI (--prompt で非対話も可)
│   └── run_mac_demo.sh     # Mac ミニ demo
├── requirements.txt
├── .gitignore              # outputs/ .venv/ *.safetensors *.bin __pycache__ などを除外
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

全規模共通: `vocab=65,536`（weight tying）/ 層周期 `[SSM×3 → Attention×1]` / shared expert 1 / expert groups 4・top_k_groups 2 / MTP 1 段 / GQA + RoPE + QK-Norm + attention sink 1 token。

| preset | 層数 | d_model | Q/KV heads | routed experts | top_k | expert_ff | max_seq_len | 総パラメータ | active |
|---|---|---|---|---|---|---|---|---|---|
| `0.05b` (既定) | 4 | 512 | 8/2 | 12 | 2 | 128 | 4,096 | 51.4M | 43.5M |
| `0.1b` | 12 | 512 | 8/2 | 12 | 2 | 192 | 4,096 | 99.2M | 63.8M |
| `0.5b` | 24 | 1024 | 16/4 | 12 | 2 | 384 | 8,192 | 578.3M | 295.2M |
| `1.5b` | 28 | 1536 | 24/6 | 24 | 4 | 384 | 32,768 | 1,708.7M | 717.8M |
| `3b` | 32 | 2048 | 32/8 | 24 | 4 | 512 | 32,768 | 3,391.3M | 1,378.1M |
| `6b` | 36 | 2560 | 40/10 | 48 | 6 | 384 | 131,072 | 6,658.0M | 2,198.9M |
| `7b` | 40 | 2560 | 40/10 | 64 | 6 | 320 | 131,072 | 7,981.3M | 2,279.6M |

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
