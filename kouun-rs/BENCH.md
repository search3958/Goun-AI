# kouun-rs ベンチマーク実測結果

- CPU: AMD EPYC 9R14 96-Core Processor (4 cores)
- PyTorch 2.16.0+cpu (CPU, threads=4), Python 3.12.16
- Rust: rustc 1.100.1 (20ddd0171 2026-11-25), binary 854,168 bytes (static musl, 依存: memmap2 + serde_json のみ)
- プロンプト: `'## 指示\nこんにちは。\n## 回答\n'` / 新規生成 64 トークン / greedy (temperature 0, repetition_penalty 1.0, allowed mask)
- Rust は中央値 (5 回反復)、PyTorch は 3 回中央値。tok/s は decode 区間のみ (prefill 除く)。
- kouun-rs は **単一スレッド**、PyTorch は 4 threads で実行。共有ホスト上の実測のため負荷により ±20% 程度変動する。
- kouun-rs のカーネルは実行時検出で AVX2/FMA/F16C にディスパッチ (この CPU では AVX2/FMA/F16C 使用)。

## モデル `demo` — 381,972 params

| ランタイム | 量子化 | ファイル | tok/s | ms/token | 対 PyTorch | 起動(load) | peak RSS |
|---|---|---:|---:|---:|---:|---:|---:|
| **PyTorch CPU (cached)** | f32 | — | 463.0 | 2.16 | 1.0x | — | — |
| **kouun-rs** | f32 | 1,576,224 B (1.58 MB) | 15806.2 | 0.063 | 34.1x | 14.8 ms | 4.0 MB |
| **kouun-rs** | f16 | 812,320 B (0.81 MB) | 16301.5 | 0.061 | 35.2x | 11.1 ms | 3.4 MB |
| **kouun-rs** | q8_0 | 654,432 B (0.65 MB) | 11254.9 | 0.089 | 24.3x | 9.0 ms | 3.3 MB |
| **kouun-rs** | q4_0 | 496,800 B (0.50 MB) | 11165.9 | 0.090 | 24.1x | 4.5 ms | 3.2 MB |

追加機能 (greedy, 64 tokens):

| モデル量子化 | 設定 | tok/s | ms/token | 出力ID一致 | 備考 |
|---|---|---:|---:|---|---|
| f32 | baseline (two-stage on) | 15806.2 | 0.063 | — | lm_head evals 1,299 |
| f32 | --no-two-stage | 15969.8 | 0.063 | True | lm_head evals 1,804 |
| f32 | --prompt-lookup | 3010.2 | 0.332 | True | forwards 6 (draft 3/12 accept) |
| f32 | --early-exit-margin 0.5 | 36345.2 | 0.028 | False (40%) | exits 63/63, layers 67 |
| f32 | --early-exit-margin 1.0 | 16115.8 | 0.062 | False (20%) | exits 32/63, layers 176 |
| f32 | --early-exit-margin 2.0 | 13357.2 | 0.075 | True (100%) | exits 0/63, layers 20 |
| q4_0 | baseline (two-stage on) | 11165.9 | 0.090 | — | lm_head evals 1,301 |
| q4_0 | --no-two-stage | 9838.2 | 0.102 | True | lm_head evals 1,780 |
| q4_0 | --prompt-lookup | 2494.5 | 0.401 | True | forwards 6 (draft 3/12 accept) |
| q4_0 | --early-exit-margin 0.5 | 29932.3 | 0.033 | False (40%) | exits 63/63, layers 67 |
| q4_0 | --early-exit-margin 1.0 | 9726.5 | 0.103 | True (100%) | exits 1/63, layers 18 |
| q4_0 | --early-exit-margin 2.0 | 9463.4 | 0.106 | True (100%) | exits 0/63, layers 20 |

※ early exit は残り層をスキップする近似高速化 (margin を下げるほど速いが出力は変わる)。
※ prompt lookup drafting は greedy 限定・n-gram 下書きをバッチ検証 (出力は baseline と厳密一致)。
※ two-stage lm_head (クラスタ + 行ノルム上界) は厳密 (全走査と同一 argmax)。

## モデル `small` — 1,970,984 params

| ランタイム | 量子化 | ファイル | tok/s | ms/token | 対 PyTorch | 起動(load) | peak RSS |
|---|---|---:|---:|---:|---:|---:|---:|
| **PyTorch CPU (cached)** | f32 | — | 458.6 | 2.18 | 1.0x | — | — |
| **kouun-rs** | f32 | 7,932,192 B (7.93 MB) | 6506.6 | 0.154 | 14.2x | 18.6 ms | 9.1 MB |
| **kouun-rs** | f16 | 3,990,304 B (3.99 MB) | 6544.4 | 0.153 | 14.3x | 14.6 ms | 5.7 MB |
| **kouun-rs** | q8_0 | 2,199,712 B (2.20 MB) | 6049.0 | 0.165 | 13.2x | 11.1 ms | 3.9 MB |
| **kouun-rs** | q4_0 | 1,222,560 B (1.22 MB) | 5601.8 | 0.179 | 12.2x | 7.7 ms | 3.1 MB |

追加機能 (greedy, 64 tokens):

| モデル量子化 | 設定 | tok/s | ms/token | 出力ID一致 | 備考 |
|---|---|---:|---:|---|---|
| f32 | baseline (two-stage on) | 6506.6 | 0.154 | — | lm_head evals 38,208 |
| f32 | --no-two-stage | 6600.3 | 0.152 | True | lm_head evals 38,208 |
| f32 | --prompt-lookup | 4142.4 | 0.241 | True | forwards 45 (draft 21/36 accept) |
| f32 | --early-exit-margin 0.5 | 5847.4 | 0.171 | False (14%) | exits 3/63, layers 247 |
| f32 | --early-exit-margin 1.0 | 5721.8 | 0.175 | True (100%) | exits 0/63, layers 256 |
| f32 | --early-exit-margin 2.0 | 5260.1 | 0.190 | True (100%) | exits 0/63, layers 256 |
| q4_0 | baseline (two-stage on) | 5601.8 | 0.179 | — | lm_head evals 38,208 |
| q4_0 | --no-two-stage | 5789.0 | 0.173 | True | lm_head evals 38,208 |
| q4_0 | --prompt-lookup | 4383.7 | 0.228 | True | forwards 38 (draft 27/27 accept) |
| q4_0 | --early-exit-margin 0.5 | 4927.7 | 0.203 | True (100%) | exits 0/63, layers 256 |
| q4_0 | --early-exit-margin 1.0 | 4858.4 | 0.206 | True (100%) | exits 0/63, layers 256 |
| q4_0 | --early-exit-margin 2.0 | 5003.4 | 0.200 | True (100%) | exits 0/63, layers 256 |

※ early exit は残り層をスキップする近似高速化 (margin を下げるほど速いが出力は変わる)。
※ prompt lookup drafting は greedy 限定・n-gram 下書きをバッチ検証 (出力は baseline と厳密一致)。
※ two-stage lm_head (クラスタ + 行ノルム上界) は厳密 (全走査と同一 argmax)。

## モデル `05b` — 19,936,416 params

| ランタイム | 量子化 | ファイル | tok/s | ms/token | 対 PyTorch | 起動(load) | peak RSS |
|---|---|---:|---:|---:|---:|---:|---:|
| **PyTorch CPU (cached)** | f32 | — | 153.7 | 6.51 | 1.0x | — | — |
| **kouun-rs** | f32 | 79,823,808 B (79.82 MB) | 699.0 | 1.431 | 4.5x | 20.3 ms | 66.5 MB |
| **kouun-rs** | f16 | 39,951,296 B (39.95 MB) | 1077.2 | 0.928 | 7.0x | 23.6 ms | 35.5 MB |
| **kouun-rs** | q8_0 | 21,428,672 B (21.43 MB) | 1004.6 | 0.995 | 6.5x | 20.3 ms | 20.8 MB |
| **kouun-rs** | q4_0 | 11,487,680 B (11.49 MB) | 941.5 | 1.062 | 6.1x | 22.2 ms | 13.1 MB |

追加機能 (greedy, 64 tokens):

| モデル量子化 | 設定 | tok/s | ms/token | 出力ID一致 | 備考 |
|---|---|---:|---:|---|---|
| f32 | baseline (two-stage on) | 699.0 | 1.431 | — | lm_head evals 37,056 |
| f32 | --no-two-stage | 762.2 | 1.312 | True | lm_head evals 37,056 |
| f32 | --prompt-lookup | 820.7 | 1.218 | True | forwards 42 (draft 23/23 accept) |
| f32 | --early-exit-margin 0.5 | 3046.3 | 0.328 | False (2%) | exits 63/63, layers 67 |
| f32 | --early-exit-margin 1.0 | 1293.5 | 0.773 | False (5%) | exits 57/63, layers 137 |
| f32 | --early-exit-margin 2.0 | 687.3 | 1.455 | True (100%) | exits 0/63, layers 256 |
| q4_0 | baseline (two-stage on) | 941.5 | 1.062 | — | lm_head evals 37,056 |
| q4_0 | --no-two-stage | 943.7 | 1.060 | True | lm_head evals 37,056 |
| q4_0 | --prompt-lookup | 911.1 | 1.098 | True | forwards 60 (draft 4/4 accept) |
| q4_0 | --early-exit-margin 0.5 | 2405.2 | 0.416 | False (2%) | exits 61/63, layers 73 |
| q4_0 | --early-exit-margin 1.0 | 2228.2 | 0.449 | False (2%) | exits 57/63, layers 85 |
| q4_0 | --early-exit-margin 2.0 | 890.2 | 1.123 | True (100%) | exits 8/63, layers 232 |

※ early exit は残り層をスキップする近似高速化 (margin を下げるほど速いが出力は変わる)。
※ prompt lookup drafting は greedy 限定・n-gram 下書きをバッチ検証 (出力は baseline と厳密一致)。
※ two-stage lm_head (クラスタ + 行ノルム上界) は厳密 (全走査と同一 argmax)。

