//! kouun-rs: 孤雲LLM (Kouun LLM) v7 の純 Rust ポータブル推論ランタイム。
//!
//! - ハード依存ゼロ (CUDA / Metal / BLAS 不使用、純 Rust ループのみ)
//! - 独自 `.goun` 形式を `mmap` で直接読む (f32 / f16 / q8_0 / q4_0)
//! - GQA Attention (RoPE + QK-Norm + Attention Sink) / Mamba-2 SSD 1-step cache /
//!   DeepSeekMoE (routed + shared experts) / weight-tied lm_head
//! - 高速化: greedy 短絡 + 2 段クラスタ lm_head / margin-driven early exit /
//!   prompt lookup drafting (n-gram 下書きのバッチ検証)

pub mod format;
pub mod quant;
pub mod ops;
pub mod tokenizer;
pub mod model;
pub mod engine;

pub use format::{DType, GounFile, Mat, TensorMeta};
pub use model::{Cache, Config, ForwardOpts, ForwardStats, Model};
pub use tokenizer::Tokenizer;
