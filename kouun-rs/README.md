# kouun-rs — 孤雲LLM v7 純 Rust ポータブル推論ランタイム

GPU メーカー固有 API (CUDA / Metal / cuBLAS) に一切頼らない、**純 Rust・GC ゼロ・単一静的バイナリ・`mmap` 起動**の孤雲LLM (Kouun LLM) 推論ランタイムです。
4 層周期 `[Mamba-2 SSD ×3 → GQA Attention ×1]` + 全層 DeepSeekMoE + weight-tied `lm_head` を
`mmap` した 1 個の `.goun` ファイルから直接推論します。

> v8 メモ: `0.25b` (20 層 d=768 Q12/KV3 vocab 16,384) と調整後の `0.5b` (20 層 d=1024 ff448 vocab 16,384) は
> すべて config.json の一般パラメータで表現できるため、kouun-rs 側の変更は無くそのまま互換です。

- 依存クレートは **`memmap2` と `serde_json` の 2 つだけ** (どちらも tiny)。BLAS / ndarray / tokio 等は無し。
- トークナイザ (Byte-level BPE) も依存クレートなしの自前実装 (`tokenizer.json` を `.goun` に埋め込み)。
- x86_64 では実行時 CPU 機能検出で AVX2/FMA/F16C カーネルへ自動ディスパッチ (非対応 CPU はポータブルなスカラーループにフォールバック)。
- ビルド済みバイナリ: `target/x86_64-unknown-linux-musl/release/kouun-rs` (~854 KB, 完全静的リンク / musl)
  - 通常の Linux/macOS/Windows 開発機では `cargo build --release` でもそのままビルド可能。

---

## 1. クイックスタート

```bash
# 1) ビルド (static musl バイナリを作る場合)
cargo build --release --target x86_64-unknown-linux-musl
#    → target/x86_64-unknown-linux-musl/release/kouun-rs

# 2) モデル変換 (Goun-AI バンドル: config.json + model.safetensors + tokenizer.json)
python3 tools/export_goun.py --bundle /workspace/repos/Goun-AI/outputs/demo \
    --out demo_q4_0.goun --quant q4_0

# 3) 推論 (1 回だけ。既定は qa_ja 形式 + 停止文字列 + トークン逐次表示)
./target/x86_64-unknown-linux-musl/release/kouun-rs --model demo_q4_0.goun \
    --prompt "こんにちは。" --max-new 64

# 対話 REPL (--prompt 無し)
./target/x86_64-unknown-linux-musl/release/kouun-rs --model demo_q4_0.goun

# 情報表示 / ベンチ
./target/x86_64-unknown-linux-musl/release/kouun-rs --model demo_q4_0.goun --info
./target/x86_64-unknown-linux-musl/release/kouun-rs --model demo_q4_0.goun \
    --bench --bench-new 64 --bench-repeats 3 --bench-json bench.json
```

### ビルド環境について (このサンドボックスでの注意)
このサンドボックスにはシステムの C リンカ (`cc`) と glibc 開発ファイルが無いため、
- Rust は `rustup` (minimal, stable 1.100.1) を `~/.cargo` に導入、
- host 用ビルドスクリプトのリンクには `zig cc` (`/workspace/.local/zig/cc`) を `PATH` 先頭に置いて `cc` として使用 (PATH に `~/.cargo/bin` と `/workspace/.local/zig` を通す)、
- 実行ファイル本体は `x86_64-unknown-linux-musl` ターゲットで `rust-lld` を使い **完全静的リンク** (crt 同梱のため host リンカ不要)。

通常の開発機 (cc がある) なら `cargo build --release` だけで動きます (この環境でも zig cc を cc として同様に成功)。
`Cargo.toml` は target 固有設定を含みません。

---

## 2. ファイル構成

```
kouun-rs/
├── Cargo.toml / Cargo.lock
├── README.md / BENCH.md                 ← 本ドキュメント / 実測比較表
├── src/
│   ├── lib.rs        モジュール公開
│   ├── format.rs     `.goun` パーサー + mmap 読込 + 行列ビュー (Mat: f32/f16/q8_0/q4_0 行内積・matvec/matmul)
│   ├── quant.rs      f16 変換 / q8_0・q4_0 ブロック量子化ドット積 / AVX2・FMA・F16C カーネルと実行時ディスパッチ
│   ├── ops.rs        RMSNorm / RoPE (cos・sin 事前キャッシュ) / SiLU / Softplus / Softmax / サンプリング / PRNG / SeenSet
│   ├── tokenizer.rs  tokenizer.json (Byte-level BPE) パーサー + エンコーダ/デコーダ/逐次デコード/停止文字列 Emitter
│   ├── model.rs      KouunConfig・重みロード・Cache (KV/SSM)・forward (SSM / Attention / MoE)・lm_head 枝刈り・early exit
│   ├── engine.rs     生成ループ (greedy/sampling)・Prompt Lookup Drafting・ストリーミング・統計
│   └── main.rs       CLI (--prompt / REPL / --info / --bench / --dump-logits / --encode 等)
├── examples/micro.rs  forward_tokens の T=1 vs T=N マイクロベンチ
├── tools/
│   ├── export_goun.py       Goun-AI バンドル → .goun (スタンドアロン: Goun-AI を import しない)
│   ├── make_synth_model.py  テスト/ベンチ用の合成バンドル生成 (Goun-AI を read-only import)
│   ├── verify_parity.py     PyTorch 参照との一致検証ドライバ (cargo test の統合テストから呼ばれる)
│   ├── bench_pytorch.py     PyTorch CPU 基準の生成速度測定
│   └── bench_compare.py     比較表生成 (BENCH.md / bench/bench_results.json)
├── scripts/export_kouun_rs.py   Goun-AI 同梱用の薄いラッパー (tools/export_goun.py へ転送)
├── tests/
│   ├── parity_torch.rs      Python ドライバを実行する統合テスト (Goun-AI / python+torch が無ければスキップ)
│   └── fixtures/parity_report.json  直近の一致検証レポート
├── bench/                   ベンチ用 .goun と bench_results.json
└── target/.../release/kouun-rs   ビルド済み静的バイナリ
```

---

## 3. `.goun` 独自フォーマット

64 byte のプリアンブル + UTF-8 JSON ヘッダー + 4096 byte アライン済み連続データ (各テンソル 64 byte アライン)。
ヘッダーに `config` と `tokenizer.json` を丸ごと埋め込むので、**.goun 1 個だけで自己完結**します。

```
[0..8]    magic  b"GOUNRS01"
[8..12]   version u32 = 1
[12..16]  header_json_len u32
[16..24]  data_offset u64 (4096 アライン)
[24..32]  file_size u64
[32..40]  n_tensors u64
[40..64]  reserved (0)
[64 .. 64+header_json_len]  JSON ヘッダー
[data_offset ..]            テンソルデータ (offset は data_offset 基準)
```

JSON ヘッダー:
```json
{
  "format": "goun-rs", "version": 1, "quant": "q4_0",
  "config": { ...Goun-AI config.json... },
  "tokenizer": { ...tokenizer.json... },
  "lm_head_clusters": {"cluster_size": 32, "order": [0,1,2,...]},
  "tensors": [
    {"name": "embed_tokens.weight", "dtype": "q4_0", "shape": [600, 64],
     "offset": 0, "nbytes": 1800, "rows": 600, "cols": 64, "blocks_per_row": 2},
    {"name": "embed_tokens.weight.row_norms", "dtype": "f32", "shape": [600], "offset": 1856, "nbytes": 2400}
  ]
}
```

- `lm_head_clusters`: `order` は任意の並べ替え (既定は id 順)。`cluster_size` ごとにクラスタ分割。
  `--no-clusters` で省略可 (省略時は id 順スキャン + 行ノルム枝刈りのみ)。
- `embed_tokens.weight.row_norms`: 量子化後の実データから計算した行 L2 ノルム。lm_head の **厳密な枝刈り上界**に使用
  (無ければロード時に Rust 側で計算)。

### 量子化モード (`--quant`)
| mode | 形式 | 備考 |
|---|---|---|
| `f32` | そのまま 4 byte | 参照実装と同一 |
| `f16` | IEEE half 2 byte | |
| `q8_0` | 32 要素ブロック = `[scale f16 (2B)][int8 × 32]` = 34 B/block | 値 = scale × q |
| `q4_0` | 32 要素ブロック = `[scale f16 (2B)][nibble × 16]` = 18 B/block | 値 = scale × (nibble−8), −8..7。バイト j の下位 nibble = 要素 j、上位 = 要素 j+16。scale = max|x|/7 を f16 に丸めた値 |

q8_0 / q4_0 では「2 次元の `.weight` で最終次元が 32 の倍数」のテンソルだけを量子化し、
norm / bias / router / conv1d / 最終次元が 32 非倍数の行列 (例: `expert_ff=16` の `down_proj`) は f32 のまま保存
(テンソルごとの実 dtype をヘッダーに記録し、ランタイムは混在 dtype をそのまま扱う)。

### 変換スクリプト
```bash
python3 tools/export_goun.py --bundle <dir> --out <file.goun> --quant {f32,f16,q8_0,q4_0} \
        [--no-clusters] [--cluster-size 32] [--drop-mtp] [--no-tokenizer]
# または個別指定: --config c.json --weights model.safetensors --tokenizer tokenizer.json
```
MTP (`mtp.*`) テンソルは書き出しても実行時には使わない (`--drop-mtp` で除去可)。

---

## 4. CLI オプション

| オプション | 説明 |
|---|---|
| `--model <path.goun>` | 必須。mmap で読み込む |
| `--info` | モデル構成・量子化・クラスタ数・ロード時間・peak RSS |
| `--prompt <TEXT>` | 1 回生成して終了 (未指定なら対話 REPL) |
| `--mode auto\|qa_ja\|qa_en\|raw` | 既定 `auto` (かな・漢字・ハングル→qa_ja、他→qa_en)。`qa_ja` = `## 指示\n…\n## 回答\n` |
| `--no-stop` | qa モードの停止文字列 (`\n## 指示` 等 4 種) を無効化 |
| `--temp <f32>` | temperature (0 で greedy。既定 0.6) |
| `--top-p <f32>` / `--top-k <usize>` / `--rep <f32>` | 既定 0.9 / 40 / 1.15 |
| `--max-new <usize>` | 最大生成トークン数 (既定 128) |
| `--seed <u64>` | サンプリング乱数シード (xorshift64*) |
| `--early-exit-margin <f32>` | Margin-Driven Early Exit の閾値 (top1−top2, 0 で無効)。近似高速化 |
| `--prompt-lookup [--prompt-lookup-max <n>]` | Prompt Lookup Drafting (greedy のみ・厳密)。既定最大 8 トークン |
| `--no-two-stage` | 2 段クラスタ lm_head 枝刈りを無効化 (既定 ON, 厳密) |
| `--no-stream` | 逐次表示せずまとめて出力 |
| `--stats` | 生成後に統計 (prefill/decode ms, tok/s, forwards, early_exits, draft, lm_evals, load, RSS) を stderr へ |
| `--ids-out <path>` | 生成 ID・テキスト・統計を JSON 保存 |
| `--dump-logits <path> [--dump-all-logits]` | プロンプトの logits を JSON 書き出し (検証用) |
| `--encode <TEXT>` | トークナイザのエンコード結果 + デコード結果を JSON 出力 |
| `--bench [--bench-new N] [--bench-repeats R] [--bench-json path]` | ベンチモード (JSON 出力) |
| `--version` / `--help` | |

**ストリーミング**: 生成トークンごとに `stdout().flush()` で逐次表示。不完全 UTF-8 バイト列は次のトークンまで保留し、
停止文字列の接頭辞になり得る末尾も保留してから確定分だけ出力 (連結結果は非ストリーミングと一致)。
REPL コマンド: `/temp /top_p /topk /rep /max /seed /mode /reset /help /quit`。

---

## 5. 実装メモ (参照実装 Goun-AI との対応)

- **RMSNorm**: `x * rsqrt(mean(x²)+eps) * w` (FP32)。
- **Mamba-2 SSD (SSM)**: 1 トークンごとの再帰
  `h_t = exp(dt_t·A) h_{t−1} + dt_t x_t Bᵀ`, `y_t = h_t C + D x_t` (逐次再帰は参照の chunked SSD と数値等価)。
  depthwise conv (`d_conv`, 因果), gated RMSNorm (`norm(y)·silu(z)`, 次元は `d_inner` 全体)。
  `dt = softplus(dt_raw + dt_bias)`, `A = −exp(A_log)`。キャッシュ: conv 状態 `[conv_dim, d_conv−1]` と SSM 状態 `[nheads, headdim, d_state]`。
- **GQA Attention**: RoPE (half-split, θ=rope_theta) → QK-Norm (per-head RMSNorm) → RoPE → KV キャッシュに追記 →
  因果 + attention sink (head ごとの学習可能 logit を softmax 分母に追加、value=0 寄与)。scale = 1/√head_dim。
- **DeepSeekMoE**: router (`sigmoid(x·Wᵀ) + e_score_correction_bias` → グループごと top-2 和で top_k_groups → 選択グループ内 top_k)
  → 重みは bias 無しの sigmoid スコア、`top_k>1 かつ norm_topk_prob` で正規化、×`routed_scaling_factor`。
  shared expert は `ff = expert_ff·n_shared_experts` の SwiGLU を常時加算。
- **lm_head**: `embed_tokens.weight` と tied。logits = 各行との内積。
- **生成**: `ids = [bos] + encode(formatted_prompt)`。allowed mask = 語彙内かつ bos/pad/unk 以外 (eos は許可)。
  greedy は rep penalty (logit>0 なら割る、≤0 なら掛ける) + mask の上で argmax。
  サンプリングは top_k → softmax(logits/temp) → top_p (nucleus, `keep = (cum − p) < top_p, keep[0]=true`) → multinomial。

### 内蔵の高速化
1. **Greedy 短絡 + 2 段クラスタ lm_head (厳密)**
   - 各行の L2 ノルムを事前計算し、Cauchy–Schwarz 上界 `‖h‖·‖w_v‖ (×1.0005 余裕)` で「現時点の top1 (top2 要求時は top2) を超えられない行/クラスタ」をスキップ。
   - クラスタは `max_norm` 降順、クラスタ内トークンは行ノルム降順に並べ、上界が閾値以下になったら打ち切る。
   - 上界は数学的に厳密 (浮動小数点丸めの余裕込み) なので、**全走査と同一の argmax** になる。
   - `--no-two-stage` で id 順 + 行ノルム枝刈りのみに切替。
2. **Margin-Driven Early Exit (近似)**
   - 各層の後で最終 RMSNorm を掛け、lm_head の top1−top2 が `--early-exit-margin` を超えたら残り層をスキップ。
   - スキップした層の Attention KV スロットはゼロ埋め。**近似なので出力は変わり得る** (margin を大きくすれば一致)。
   - T=1 デコード時のみ。`--prompt-lookup` とは併用しない (PLD は early exit 無効時のみ作動)。
3. **Prompt Lookup Drafting (greedy 限定・厳密)**
   - 直前に選ばれたトークンで終わる n-gram (2..4) を履歴から探し、過去の続きトークンを最大 `--prompt-lookup-max` 個下書き。
   - 候補列 `[next] ++ draft` を **1 回のバッチ forward** (`T>1` 経路) で検証し、一致した接頭辞を一括採用。
     不一致時は `Cache::snapshot/restore` (SSM 状態 + KV の再利用バッファコピー) で巻き戻して再 feed。
   - greedy (temp≤0, rep=1, early exit 無効) のときだけ有効で、**出力 ID 列は baseline と厳密一致**する。
4. **実行時 AVX2/FMA/F16C ディスパッチ (`quant.rs`)**
   - `is_x86_feature_detected!` で AVX2+FMA (+F16C) を検出し、`#[target_feature]` カーネルにディスパッチ。
     f16 は `_mm256_cvtph_ps`、q8_0/q4_0 は int8/nibble 展開 → `cvtepi32_ps` → FMA、ブロック scale はベクトル累積に掛けて最後に 1 回水平加算。
   - 非対応 CPU・他アーキテクチャでは、固定長配列 + 8 本アキュムレータのポータブルな純 Rust ループに自動フォールバック。
5. **バッチ forward**: `forward_tokens(&[u32], T)` は `Mat::matmul` で重み行を 1 回読んで T 本のベクトルへ適用。
   Attention は T クエリそれぞれ因果 + sink でキャッシュ全体へ attend、SSM は T トークン連続で再帰更新。

---

## 6. 検証 (`cargo test --release`)

```bash
export PATH="$HOME/.cargo/bin:$PATH"      # (+ この環境では zig cc を cc として PATH に)
cargo test --release --target x86_64-unknown-linux-musl
```
- **単体テスト 15 件**: f16 全 65536 パターンの往復・既知値、q8_0/q4_0 ドット積 (スカラー + ディスパッチ双方) と逆量子化の一致、
  RMSNorm / RoPE ノルム保存 / 復元、top-k サンプリング、repetition penalty、n-gram 下書き、停止文字列 Emitter、クラスタ分割。
- **統合テスト `tests/parity_torch.rs`** → `tools/verify_parity.py`:
  合成 tiny バンドル (Goun-AI の config/tokenizer から seed 固定で生成, 381,972 params) と実 `outputs/demo`
  (学習済み 0.05b, 381,972 params) の両方で f32 / f16 / q8_0 / q4_0 を検査。

| モデル | quant | 逆量子化 PyTorch 参照との max abs logits 差 | 全位置 argmax 一致 | greedy 20 トークン一致 | 元 f32 からの max abs | 元 f32 との greedy 一致率 |
|---|---|---:|---|---|---:|---:|
| synth_tiny | f32 | 1.02e-6 | ✅ | ✅ | 1.02e-6 | 1.00 |
| synth_tiny | f16 | 8.57e-7 | ✅ | ✅ | 1.24e-3 | 1.00 |
| synth_tiny | q8_0 | 9.69e-7 | ✅ | ✅ | 6.07e-1 | 0.30 |
| synth_tiny | q4_0 | 5.07e-7 | ✅ | ✅ | 8.55e-1 | 0.01 |
| demo (学習済み) | f32 | 1.43e-6 | ✅ | ✅ | 1.43e-6 | 1.00 |
| demo (学習済み) | f16 | 1.91e-6 | ✅ | ✅ | 2.38e-3 | 1.00 |
| demo (学習済み) | q8_0 | 1.91e-6 | ✅ | ✅ | 8.47e-2 | 1.00 |
| demo (学習済み) | q4_0 | 1.91e-6 | ✅ | ✅ | 7.45e-1 | 0.88 |

- 6 種類のプロンプト (日本語・英語・コード・記号/空白) の全位置 logits を比較 (各モデル)。
- **量子化の厳密性**: q8_0 / q4_0 / f16 の `.goun` から numpy で逆量子化した重みを PyTorch に載せ替えた参照と比べ、
  Rust の量子化ドット積は `~1e-6` で一致 (≒ 実装誤差ゼロ)。「元 f32 からの劣化」は別列として分離して報告。
  - q4_0 は 4bit ブロック量子化の性質上、トイモデル (d=64, 382K params) では logits 誤差が大きく
    ランダム初期化モデルではほぼ argmax が変わる。学習済み demo は greedy 先頭一致率 0.88。実モデルでの精度は
    モデル規模・重み分布に依存するため、品質重視なら q8_0 / f16 を推奨 (下のベンチ参照)。
- **トークナイザ**: 13 種のテキスト (日本語、英語、コード、連続空白、絵文字、アクセント、contraction 等) で
  HuggingFace `tokenizers` と encode/decode 完全一致 (mismatch 0)。
- **追加整合性**: `--prompt-lookup` / `--no-two-stage` / `--early-exit-margin 1e9` (exit 0 回) がいずれも baseline と同一 ID 列。
- 詳細レポート: `tests/fixtures/parity_report.json`。

---

## 7. ベンチマーク (要旨)

詳細表は **[BENCH.md](BENCH.md)**、生データは `bench/bench_results.json`。
条件: AMD EPYC 9R14 (この環境は 4 cores 割当, 2.6GHz)、PyTorch 2.16.0+cpu **4 threads**、kouun-rs は **単一スレッド**。
プロンプト `## 指示\nこんにちは。\n## 回答\n`、greedy で 64 新規トークン、decode 区間のみの tok/s。

| モデル | パラメータ | PyTorch cached | Rust f32 | Rust f16 | Rust q8_0 | Rust q4_0 | 最大倍率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| demo (学習済み 0.05b) | 381,972 | 463 tok/s | 15,806 (34x) | 16,302 (35x) | 11,255 (24x) | 11,166 (24x) | **35x** |
| small (合成) | 1,970,984 | 459 tok/s | 6,507 (14x) | 6,544 (14x) | 6,049 (13x) | 5,602 (12x) | **14x** |
| 05b 幅 (合成, 4 層 d=512 vocab=4096) | 19,936,416 | 154 tok/s | 699 (4.5x) | 1,077 (7.0x) | 1,005 (6.5x) | 942 (6.1x) | **7.0x** |

その他 (実測):
- **起動 (ロード) 時間**: 4.5〜23.6 ms (mmap + メタデータ + 行ノルム)。peak RSS = ファイルサイズ相当 (05b: f32 66.5 MB / f16 35.5 MB / q8_0 20.8 MB / q4_0 13.1 MB)。
- **two-stage lm_head**: 学習済み demo で lm_head 行評価を 1,804 → 1,299 に削減 (厳密)。05b では行ノルム枝刈りだけで 4096 → 579 行/トークン (86% 削減)。
- **early exit (近似)**: 05b q4_0 で margin=0.5 → 2,405 tok/s (2.6x)、margin=1.0 → 2,228 tok/s。出力は大きく変わる。
  demo f32 margin=0.5 → 36,345 tok/s (2.3x) だが ID 一致 40%。**速度と品質のトレードオフ機能**。
- **prompt lookup**: 05b f32 で 699 → 821 tok/s (+17%, 出力厳密一致)。draft が当たる反復出力では更に効くが、
  トークン単価が極小な demo/small では snapshot コピー (0.3–0.75 ms/回) が上回り遅くなることもある。
- ポータブル (AVX2 無しの SSE2 ノート) へフォールバックした場合は f32/q8_0 で概ね 1/2〜1/4 程度の速度になります。

---

## 8. 未対応・制限 (正直な注記)

- **対象外の config 機能** (読み込み時に明示エラー): `head_mode=adaptive`、`moe_mode=capacity/lora`、`moe_router=relu`、
  `moe_dynamic_topk`、`moe_micro_lora`、`moe_split_heads>=2`、`moe_shared_bank_size>=2`、`moe_router_momentum>0`、
  `compute_controller`、`ssm_mode=mamba3/kda`、`residual_mode=mhc2`、`use_engram`、`use_titans_lite`、`attention_sink_tokens!=1`、
  `tie_word_embeddings=false`。現行 `0.05b` プリセット/`outputs/demo` はすべて対応範囲内。
- **MTP は推論に使わない** (重みは読み飛ばし)。投機デコードは Prompt Lookup Drafting のみ。
- **early exit は近似** (残り層スキップ)。厳密性が必要な場合は `--early-exit-margin 0` (既定)。
- **単一スレッド** (バッチ内の行列積も 1 スレッド)。マルチスレッド化・SIMD のさらなる最適化の余地あり。
- サンプリングの乱数系列は PyTorch と一致しません (greedy は完全一致)。`--seed` は同じバイナリ内で再現可能な xorshift64*。
- `Mat::matmul` (T>1) は重み行を 1 回読んで T 本のベクトルに適用する簡潔な実装で、大型行列向けの GEMM タイル化はしていません。
- この環境の実測は共有ホスト上のため、負荷により tok/s が ±20% 程度変動します (表は中央値)。
- Windows / WASM 向けの具体ビルド確認はしていません (Rust 標準のみで書かれており `#[cfg(target_arch="x86_64")]` ガードで他アーキでもコンパイル可能な構造)。

---

## 9. Goun-AI への統合メモ
- この `kouun-rs/` は Goun-AI リポジトリ直下にそのまま配置済み (`Goun-AI/kouun-rs/`)。
  リポジトリルートから `python3 kouun-rs/scripts/export_kouun_rs.py --bundle outputs/kouun-0.05b --out kouun_q4_0.goun --quant q4_0` で変換できます
  (ラッパーは `kouun-rs/tools/export_goun.py` へ転送。`GOUN_AI_REPO` を設定すれば Goun-AI の場所を上書き可)。
- Mac でのビルド・変換・実行 (Goun-AI ルートで 1 行):
  ```bash
  git pull && cargo build --release --manifest-path kouun-rs/Cargo.toml && python3 kouun-rs/scripts/export_kouun_rs.py --bundle outputs/kouun-0.05b --out kouun_q4_0.goun --quant q4_0 && ./kouun-rs/target/release/kouun-rs --model kouun_q4_0.goun --prompt "こんにちは。" --max-new 64
  ```
  (`outputs/kouun-0.05b` が無ければ `outputs/latest` や `outputs/demo` に読み替え。`cargo` は初回のみ `curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh` で導入。)
- ビルドはこのサンドボックス環境では `PATH="$HOME/.cargo/bin:/workspace/.local/zig:$PATH" cargo build --release --target x86_64-unknown-linux-musl`。
- `kouun-rs/target/` と `*.goun` は Goun-AI の `.gitignore` で除外済み (大容量生成物はコミットしない)。
