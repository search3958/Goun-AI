//! 孤雲LLM (KouunLLM) の純 Rust forward エンジン。
//!
//! 構成: Pre-Norm ブロック × n_layers
//!   - Mixer: Mamba-2 SSD (逐次再帰・1-token 状態キャッシュ) または GQA Attention
//!            (RoPE + QK-Norm + attention sink + KV キャッシュ)
//!   - MoE: DeepSeekMoE (shared expert 1 + routed fine-grained experts, group-limited top-k,
//!          aux-loss-free bias は選択のみに使用)
//!   - weight-tied lm_head (embed_tokens と共有)
//!
//! 対応している config は `Config::check_supported` 参照。
//! (mamba3 / kda / adaptive head / ReMoE / LoRA-MoE / micro-LoRA / split-head / mHC2 /
//!  Engram / Titans-Lite / compute controller / MTP 推論は対象外。MTP 重みは読み飛ばす)

use crate::format::{DType, GounFile, Mat};
use crate::ops::{
    apply_rep_penalty, l2_norm, rmsnorm, rmsnorm_inplace, sigmoid, silu, softplus, RopeTable, SeenSet,
};
use crate::quant::dot_f32;
use crate::tokenizer::Tokenizer;
use serde_json::Value;
use std::cell::RefCell;

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------
#[derive(Debug, Clone)]
pub struct Config {
    pub vocab_size: usize,
    pub n_layers: usize,
    pub d_model: usize,
    pub layer_types: Vec<String>,
    pub eps: f32,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rope_theta: f32,
    pub qk_norm: bool,
    pub attention_sink_tokens: usize,
    pub d_state: usize,
    pub ssm_headdim: usize,
    pub d_conv: usize,
    pub expand: usize,
    pub ngroups: usize,
    pub d_inner: usize,
    pub ssm_nheads: usize,
    pub n_routed_experts: usize,
    pub n_shared_experts: usize,
    pub top_k: usize,
    pub expert_ff: usize,
    pub n_expert_groups: usize,
    pub top_k_groups: usize,
    pub routed_scaling_factor: f32,
    pub norm_topk_prob: bool,
    pub max_seq_len: usize,
    pub bos_id: u32,
    pub eos_id: u32,
    pub pad_id: u32,
    pub unk_id: u32,
    // 機能フラグ (未対応検出用)
    pub head_mode: String,
    pub moe_mode: String,
    pub moe_router: String,
    pub moe_router_momentum: f32,
    pub moe_dynamic_topk: bool,
    pub moe_micro_lora: bool,
    pub moe_split_heads: usize,
    pub moe_shared_bank_size: usize,
    pub compute_controller: bool,
    pub ssm_mode: String,
    pub residual_mode: String,
    pub use_engram: bool,
    pub use_titans_lite: bool,
    pub tie_word_embeddings: bool,
    pub mtp_stages: usize,
}

fn jv<'a>(v: &'a Value, key: &str) -> Option<&'a Value> {
    v.get(key)
}
fn j_usize(v: &Value, key: &str, default: usize) -> usize {
    jv(v, key).and_then(|x| x.as_u64()).map(|u| u as usize).unwrap_or(default)
}
fn j_f32(v: &Value, key: &str, default: f32) -> f32 {
    jv(v, key).and_then(|x| x.as_f64()).map(|u| u as f32).unwrap_or(default)
}
fn j_bool(v: &Value, key: &str, default: bool) -> bool {
    jv(v, key).and_then(|x| x.as_bool()).unwrap_or(default)
}
fn j_str(v: &Value, key: &str, default: &str) -> String {
    jv(v, key).and_then(|x| x.as_str()).unwrap_or(default).to_string()
}

impl Config {
    pub fn from_json(v: &Value) -> Result<Config, String> {
        if v.get("model_type").and_then(|x| x.as_str()).unwrap_or("kouun") != "kouun" {
            return Err(format!(
                "unsupported model_type: {:?}",
                v.get("model_type").and_then(|x| x.as_str())
            ));
        }
        let n_layers = j_usize(v, "n_layers", 4);
        let d_model = j_usize(v, "d_model", 512);
        let expand = j_usize(v, "expand", 2);
        let ssm_headdim = j_usize(v, "ssm_headdim", 64);
        let d_inner = j_usize(v, "d_inner", expand * d_model);
        let ssm_nheads = j_usize(v, "ssm_nheads", d_inner / ssm_headdim.max(1));

        let pattern: Vec<String> = jv(v, "layer_pattern")
            .and_then(|x| x.as_array())
            .map(|a| a.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect())
            .unwrap_or_else(|| vec!["ssm".into(), "ssm".into(), "ssm".into(), "attn".into()]);
        if pattern.is_empty() {
            return Err("empty layer_pattern".into());
        }
        // layer_types が config にあれば優先 (Python の property と同じ結果だが念のため検証)
        let layer_types: Vec<String> = if let Some(lt) = jv(v, "layer_types").and_then(|x| x.as_array()) {
            if lt.len() == n_layers {
                lt.iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect()
            } else {
                (0..n_layers).map(|i| pattern[i % pattern.len()].clone()).collect()
            }
        } else {
            (0..n_layers).map(|i| pattern[i % pattern.len()].clone()).collect()
        };

        let cfg = Config {
            vocab_size: j_usize(v, "vocab_size", 65536),
            n_layers,
            d_model,
            layer_types,
            eps: j_f32(v, "eps", 1e-6),
            n_q_heads: j_usize(v, "n_q_heads", 8),
            n_kv_heads: j_usize(v, "n_kv_heads", 2),
            head_dim: j_usize(v, "head_dim", 64),
            rope_theta: j_f32(v, "rope_theta", 10000.0),
            qk_norm: j_bool(v, "qk_norm", true),
            attention_sink_tokens: j_usize(v, "attention_sink_tokens", 1),
            d_state: j_usize(v, "d_state", 128),
            ssm_headdim,
            d_conv: j_usize(v, "d_conv", 4),
            expand,
            ngroups: j_usize(v, "ngroups", 1),
            d_inner,
            ssm_nheads,
            n_routed_experts: j_usize(v, "n_routed_experts", 12),
            n_shared_experts: j_usize(v, "n_shared_experts", 1),
            top_k: j_usize(v, "top_k", 2),
            expert_ff: j_usize(v, "expert_ff", 128),
            n_expert_groups: j_usize(v, "n_expert_groups", 4),
            top_k_groups: j_usize(v, "top_k_groups", 2),
            routed_scaling_factor: j_f32(v, "routed_scaling_factor", 1.0),
            norm_topk_prob: j_bool(v, "norm_topk_prob", true),
            max_seq_len: j_usize(v, "max_seq_len", 4096),
            bos_id: j_usize(v, "bos_token_id", 0) as u32,
            eos_id: j_usize(v, "eos_token_id", 1) as u32,
            pad_id: j_usize(v, "pad_token_id", 2) as u32,
            unk_id: j_usize(v, "unk_token_id", 3) as u32,
            head_mode: j_str(v, "head_mode", "full"),
            moe_mode: j_str(v, "moe_mode", "sparse"),
            moe_router: j_str(v, "moe_router", "softmax"),
            moe_router_momentum: j_f32(v, "moe_router_momentum", 0.0),
            moe_dynamic_topk: j_bool(v, "moe_dynamic_topk", false),
            moe_micro_lora: j_bool(v, "moe_micro_lora", false),
            moe_split_heads: j_usize(v, "moe_split_heads", 0),
            moe_shared_bank_size: j_usize(v, "moe_shared_bank_size", 0),
            compute_controller: j_bool(v, "compute_controller", false),
            ssm_mode: j_str(v, "ssm_mode", "mamba2"),
            residual_mode: j_str(v, "residual_mode", "std"),
            use_engram: j_bool(v, "use_engram", false),
            use_titans_lite: j_bool(v, "use_titans_lite", false),
            tie_word_embeddings: j_bool(v, "tie_word_embeddings", true),
            mtp_stages: j_usize(v, "mtp_stages", 1),
        };
        cfg.check_basic()?;
        cfg.check_supported()?;
        Ok(cfg)
    }

    fn check_basic(&self) -> Result<(), String> {
        let mut errs: Vec<String> = Vec::new();
        if self.d_model != self.n_q_heads * self.head_dim {
            errs.push(format!(
                "d_model({}) != n_q_heads({}) * head_dim({})",
                self.d_model, self.n_q_heads, self.head_dim
            ));
        }
        if self.n_kv_heads == 0 || self.n_q_heads % self.n_kv_heads != 0 {
            errs.push("n_q_heads must be divisible by n_kv_heads".into());
        }
        if self.n_layers % self.layer_types.len() != 0 {
            errs.push(format!(
                "n_layers({}) must be a multiple of layer_pattern length({})",
                self.n_layers,
                self.layer_types.len()
            ));
        }
        for t in self.layer_types.iter() {
            if t != "ssm" && t != "attn" {
                errs.push(format!("unknown layer type: {}", t));
            }
        }
        if self.ssm_headdim == 0 || self.d_inner % self.ssm_headdim != 0 {
            errs.push("d_inner must be divisible by ssm_headdim".into());
        }
        if self.ngroups == 0 || self.ssm_nheads % self.ngroups != 0 {
            errs.push("ssm_nheads must be divisible by ngroups".into());
        }
        if self.ngroups != 0 && self.ssm_nheads % self.ngroups == 0 && (self.ssm_nheads / self.ngroups) == 0 {
            errs.push("invalid ngroups".into());
        }
        if self.n_expert_groups == 0 || self.n_routed_experts % self.n_expert_groups != 0 {
            errs.push("n_routed_experts must be divisible by n_expert_groups".into());
        }
        let group_size = self.n_routed_experts / self.n_expert_groups.max(1);
        if self.top_k_groups * group_size < self.top_k {
            errs.push("top_k_groups * group_size must be >= top_k".into());
        }
        if self.top_k == 0 || self.top_k > self.n_routed_experts {
            errs.push("top_k out of range".into());
        }
        if self.d_state == 0 || self.d_conv == 0 {
            errs.push("d_state and d_conv must be >= 1".into());
        }
        if self.layer_types.iter().filter(|t| t.as_str() == "attn").count() == 0 {
            errs.push("layer_pattern must contain at least one attn layer".into());
        }
        if errs.is_empty() {
            Ok(())
        } else {
            Err(format!("invalid config: {}", errs.join("; ")))
        }
    }

    /// kouun-rs v1 が計算できる構成かどうか (未対応は明示的にエラー)。
    pub fn check_supported(&self) -> Result<(), String> {
        let mut bad: Vec<String> = Vec::new();
        if self.head_mode != "full" {
            bad.push(format!("head_mode={} (only 'full' tied head supported)", self.head_mode));
        }
        if !self.tie_word_embeddings {
            bad.push("tie_word_embeddings=false is not supported".into());
        }
        if self.moe_mode != "sparse" {
            bad.push(format!("moe_mode={} (only 'sparse')", self.moe_mode));
        }
        if self.moe_router != "softmax" {
            bad.push(format!("moe_router={} (only 'softmax')", self.moe_router));
        }
        if self.moe_router_momentum > 0.0 {
            bad.push("moe_router_momentum > 0 is not supported".into());
        }
        if self.moe_dynamic_topk {
            bad.push("moe_dynamic_topk is not supported".into());
        }
        if self.moe_micro_lora {
            bad.push("moe_micro_lora is not supported".into());
        }
        if self.moe_split_heads >= 2 {
            bad.push("moe_split_heads >= 2 is not supported".into());
        }
        if self.moe_shared_bank_size >= 2 {
            bad.push("moe_shared_bank_size >= 2 is not supported".into());
        }
        if self.compute_controller {
            bad.push("compute_controller is not supported".into());
        }
        if self.ssm_mode != "mamba2" {
            bad.push(format!("ssm_mode={} (only 'mamba2')", self.ssm_mode));
        }
        if self.residual_mode != "std" {
            bad.push(format!("residual_mode={} (only 'std')", self.residual_mode));
        }
        if self.use_engram {
            bad.push("use_engram is not supported".into());
        }
        if self.use_titans_lite {
            bad.push("use_titans_lite is not supported".into());
        }
        if self.attention_sink_tokens != 1 {
            bad.push(format!(
                "attention_sink_tokens={} (only 1 supported)",
                self.attention_sink_tokens
            ));
        }
        if bad.is_empty() {
            Ok(())
        } else {
            Err(format!("config uses features not supported by kouun-rs: {}", bad.join("; ")))
        }
    }

    pub fn d_in_proj(&self) -> usize {
        2 * self.d_inner + 2 * self.ngroups * self.d_state + self.ssm_nheads
    }
    pub fn conv_dim(&self) -> usize {
        self.d_inner + 2 * self.ngroups * self.d_state
    }
    pub fn q_dim(&self) -> usize {
        self.n_q_heads * self.head_dim
    }
    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }
    pub fn shared_ff(&self) -> usize {
        self.expert_ff * self.n_shared_experts
    }
    pub fn n_attn_layers(&self) -> usize {
        self.layer_types.iter().filter(|t| t.as_str() == "attn").count()
    }
    pub fn n_ssm_layers(&self) -> usize {
        self.layer_types.iter().filter(|t| t.as_str() == "ssm").count()
    }
}

// ---------------------------------------------------------------------------
// 重み
// ---------------------------------------------------------------------------
struct SwiGluW<'a> {
    gate: Mat<'a>,
    up: Mat<'a>,
    down: Mat<'a>,
    ff: usize,
}

struct MoeW<'a> {
    router_w: Mat<'a>,
    router_bias: Vec<f32>,
    shared: SwiGluW<'a>,
    experts: Vec<SwiGluW<'a>>,
}

struct SsmW<'a> {
    in_proj: Mat<'a>,
    out_proj: Mat<'a>,
    conv_w: Vec<f32>,
    conv_bias: Vec<f32>,
    dt_bias: Vec<f32>,
    a: Vec<f32>,
    d_vec: Vec<f32>,
    gnorm_w: Vec<f32>,
    conv_dim: usize,
    d_in_proj: usize,
}

struct AttnW<'a> {
    q: Mat<'a>,
    k: Mat<'a>,
    v: Mat<'a>,
    o: Mat<'a>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    sink_logits: Vec<f32>,
}

enum MixerW<'a> {
    Ssm(SsmW<'a>),
    Attn(AttnW<'a>),
}

struct LayerW<'a> {
    norm1: Vec<f32>,
    norm2: Vec<f32>,
    mixer: MixerW<'a>,
    moe: MoeW<'a>,
}

// ---------------------------------------------------------------------------
// キャッシュ (attn KV / SSM conv+state)
// ---------------------------------------------------------------------------
pub enum LayerState {
    Attn { k: Vec<f32>, v: Vec<f32> },
    Ssm { conv: Vec<f32>, ssm: Vec<f32> },
}

enum LayerSnap {
    Attn { k: Vec<f32>, v: Vec<f32> },
    Ssm { conv: Vec<f32>, ssm: Vec<f32> },
}

pub struct CacheSnap {
    seen: usize,
    layers: Vec<LayerSnap>,
}

impl CacheSnap {
    /// 再利用バッファとしての空スナップショット (generate ループで 1 個確保して使い回す)。
    pub fn empty(cfg: &Config) -> CacheSnap {
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for t in cfg.layer_types.iter() {
            if t == "attn" {
                layers.push(LayerSnap::Attn { k: Vec::new(), v: Vec::new() });
            } else {
                layers.push(LayerSnap::Ssm {
                    conv: vec![0.0; cfg.conv_dim() * (cfg.d_conv - 1)],
                    ssm: vec![0.0; cfg.ssm_nheads * cfg.ssm_headdim * cfg.d_state],
                });
            }
        }
        CacheSnap { seen: 0, layers }
    }
}

pub struct Cache {
    pub seen: usize,
    layers: Vec<LayerState>,
}

impl Cache {
    pub fn new(cfg: &Config) -> Cache {
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for t in cfg.layer_types.iter() {
            if t == "attn" {
                layers.push(LayerState::Attn { k: Vec::new(), v: Vec::new() });
            } else {
                layers.push(LayerState::Ssm {
                    conv: vec![0.0; cfg.conv_dim() * (cfg.d_conv - 1)],
                    ssm: vec![0.0; cfg.ssm_nheads * cfg.ssm_headdim * cfg.d_state],
                });
            }
        }
        Cache { seen: 0, layers }
    }

    pub fn reset(&mut self, cfg: &Config) {
        *self = Cache::new(cfg);
    }

    /// 現在の状態の完全なコピー (prompt lookup drafting の巻き戻し用)。
    pub fn snapshot(&self, cfg: &Config) -> CacheSnap {
        let kv_dim = cfg.kv_dim();
        let used = self.seen * kv_dim;
        let mut layers = Vec::with_capacity(self.layers.len());
        for st in self.layers.iter() {
            match st {
                LayerState::Attn { k, v } => layers.push(LayerSnap::Attn {
                    k: k[..used.min(k.len())].to_vec(),
                    v: v[..used.min(v.len())].to_vec(),
                }),
                LayerState::Ssm { conv, ssm } => layers.push(LayerSnap::Ssm { conv: conv.clone(), ssm: ssm.clone() }),
            }
        }
        CacheSnap { seen: self.seen, layers }
    }

    /// 再利用バッファへ状態をコピーする (割り当てなし、容量は保持される)。
    pub fn snapshot_into(&self, cfg: &Config, snap: &mut CacheSnap) {
        snap.seen = self.seen;
        let used = self.seen * cfg.kv_dim();
        if snap.layers.len() != self.layers.len() {
            *snap = CacheSnap::empty(cfg);
            snap.seen = self.seen;
        }
        for (st, sn) in self.layers.iter().zip(snap.layers.iter_mut()) {
            match (st, sn) {
                (LayerState::Attn { k, v }, LayerSnap::Attn { k: sk, v: sv }) => {
                    let n = used.min(k.len());
                    sk.clear();
                    sk.extend_from_slice(&k[..n]);
                    sv.clear();
                    sv.extend_from_slice(&v[..n]);
                }
                (LayerState::Ssm { conv, ssm }, LayerSnap::Ssm { conv: sc, ssm: ss }) => {
                    if sc.len() != conv.len() {
                        sc.resize(conv.len(), 0.0);
                    }
                    sc.copy_from_slice(conv);
                    if ss.len() != ssm.len() {
                        ss.resize(ssm.len(), 0.0);
                    }
                    ss.copy_from_slice(ssm);
                }
                _ => {}
            }
        }
    }

    pub fn restore(&mut self, snap: &CacheSnap) {
        self.seen = snap.seen;
        for (st, sn) in self.layers.iter_mut().zip(snap.layers.iter()) {
            match (st, sn) {
                (LayerState::Attn { k, v }, LayerSnap::Attn { k: sk, v: sv }) => {
                    k.clear();
                    k.extend_from_slice(sk);
                    v.clear();
                    v.extend_from_slice(sv);
                }
                (LayerState::Ssm { conv, ssm }, LayerSnap::Ssm { conv: sc, ssm: ss }) => {
                    conv.copy_from_slice(sc);
                    ssm.copy_from_slice(ss);
                }
                _ => {}
            }
        }
    }
}

// ---------------------------------------------------------------------------
// lm_head 枝刈り用クラスタ
// ---------------------------------------------------------------------------
struct Cluster {
    /// 行ノルム降順に並べたトークン ID。
    tokens: Vec<u32>,
    max_norm: f32,
}

#[derive(Default, Clone, Debug)]
pub struct LmHeadStats {
    pub evals: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct ForwardOpts {
    /// > 0 で Margin-Driven Early Exit 有効 (top1 - top2 がこの値を超えたら残り層スキップ)。
    pub early_exit_margin: f32,
    /// true でクラスタ付き 2 段 lm_head 枝刈り (greedy 短絡) を使う。
    pub two_stage: bool,
}

impl Default for ForwardOpts {
    fn default() -> Self {
        ForwardOpts { early_exit_margin: 0.0, two_stage: true }
    }
}

#[derive(Default, Clone, Debug)]
pub struct ForwardStats {
    pub layers_total: usize,
    pub layers_executed: usize,
    pub early_exits: usize,
    pub last_exit_layer: Option<usize>,
}

// ---------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------
pub struct Model<'a> {
    pub cfg: Config,
    pub embed: Mat<'a>,
    pub final_norm: Vec<f32>,
    layers: Vec<LayerW<'a>>,
    pub row_norms: Vec<f32>,
    prune_clusters: Vec<Cluster>,
    pub has_cluster_table: bool,
    rope: RefCell<RopeTable>,
    pub allowed: Vec<bool>,
    pub tok: Option<Tokenizer>,
    pub file_quant: String,
    pub file_bytes: usize,
}

fn load_vec(file: &GounFile, name: &str, expected_len: usize) -> Result<Vec<f32>, String> {
    let meta = file
        .tensor(name)
        .ok_or_else(|| format!("missing tensor: {}", name))?;
    let total: usize = meta.shape.iter().product();
    if total != expected_len {
        return Err(format!(
            "tensor {}: numel {} != expected {} (shape {:?})",
            name, total, expected_len, meta.shape
        ));
    }
    let data = file.data(name)?;
    let mut out = vec![0.0f32; expected_len];
    match meta.dtype {
        DType::F32 => {
            if data.len() < expected_len * 4 {
                return Err(format!("tensor {}: f32 data too small", name));
            }
            for i in 0..expected_len {
                out[i] = f32::from_le_bytes([
                    data[4 * i],
                    data[4 * i + 1],
                    data[4 * i + 2],
                    data[4 * i + 3],
                ]);
            }
        }
        DType::F16 => crate::quant::dequant_f16(data, &mut out),
        DType::Q8_0 | DType::Q4_0 => {
            return Err(format!(
                "tensor {}: unexpected quantized dtype {} for 1-D vector",
                name,
                meta.dtype.as_str()
            ))
        }
    }
    Ok(out)
}

impl<'a> Model<'a> {
    pub fn load(file: &'a GounFile) -> Result<Model<'a>, String> {
        let cfg_json = file.config()?;
        let cfg = Config::from_json(cfg_json)?;
        let d = cfg.d_model;

        let embed = Mat::from_file_auto(file, "embed_tokens.weight")?;
        if embed.rows != cfg.vocab_size || embed.cols != d {
            return Err(format!(
                "embed_tokens.weight shape [{}, {}] != expected [{}, {}]",
                embed.rows, embed.cols, cfg.vocab_size, d
            ));
        }
        let final_norm = load_vec(file, "norm.weight", d)?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let p = format!("layers.{}", i);
            let norm1 = load_vec(file, &format!("{}.norm1.weight", p), d)?;
            let norm2 = load_vec(file, &format!("{}.norm2.weight", p), d)?;
            let mixer = match cfg.layer_types[i].as_str() {
                "ssm" => {
                    let mp = format!("{}.mixer", p);
                    let d_ip = cfg.d_in_proj();
                    let conv_dim = cfg.conv_dim();
                    let in_proj = Mat::from_file(file, &format!("{}.in_proj.weight", mp), d_ip, d)?;
                    let out_proj = Mat::from_file(file, &format!("{}.out_proj.weight", mp), d, cfg.d_inner)?;
                    let conv_w = load_vec(file, &format!("{}.conv1d.weight", mp), conv_dim * cfg.d_conv)?;
                    let conv_bias = load_vec(file, &format!("{}.conv1d.bias", mp), conv_dim)?;
                    let dt_bias = load_vec(file, &format!("{}.dt_bias", mp), cfg.ssm_nheads)?;
                    let a_log = load_vec(file, &format!("{}.A_log", mp), cfg.ssm_nheads)?;
                    let a: Vec<f32> = a_log.iter().map(|&v| -(v.exp())).collect();
                    let d_vec = load_vec(file, &format!("{}.D", mp), cfg.ssm_nheads)?;
                    let gnorm_w = load_vec(file, &format!("{}.norm.weight", mp), cfg.d_inner)?;
                    MixerW::Ssm(SsmW {
                        in_proj,
                        out_proj,
                        conv_w,
                        conv_bias,
                        dt_bias,
                        a,
                        d_vec,
                        gnorm_w,
                        conv_dim,
                        d_in_proj: d_ip,
                    })
                }
                "attn" => {
                    let mp = format!("{}.mixer", p);
                    let q = Mat::from_file(file, &format!("{}.q_proj.weight", mp), cfg.q_dim(), d)?;
                    let k = Mat::from_file(file, &format!("{}.k_proj.weight", mp), cfg.kv_dim(), d)?;
                    let v = Mat::from_file(file, &format!("{}.v_proj.weight", mp), cfg.kv_dim(), d)?;
                    let o = Mat::from_file(file, &format!("{}.o_proj.weight", mp), d, cfg.q_dim())?;
                    let (q_norm, k_norm) = if cfg.qk_norm {
                        (
                            load_vec(file, &format!("{}.q_norm.weight", mp), cfg.head_dim)?,
                            load_vec(file, &format!("{}.k_norm.weight", mp), cfg.head_dim)?,
                        )
                    } else {
                        (vec![1.0; cfg.head_dim], vec![1.0; cfg.head_dim])
                    };
                    let sink_logits = load_vec(file, &format!("{}.sink_logits", mp), cfg.n_q_heads)?;
                    MixerW::Attn(AttnW { q, k, v, o, q_norm, k_norm, sink_logits })
                }
                t => return Err(format!("unknown layer type {}", t)),
            };
            // MoE
            let mp = format!("{}.moe", p);
            let router_w = Mat::from_file(file, &format!("{}.router.weight", mp), cfg.n_routed_experts, d)?;
            let router_bias = load_vec(file, &format!("{}.router.e_score_correction_bias", mp), cfg.n_routed_experts)?;
            let ff_s = cfg.shared_ff();
            let shared = SwiGluW {
                gate: Mat::from_file(file, &format!("{}.shared_experts.gate_proj.weight", mp), ff_s, d)?,
                up: Mat::from_file(file, &format!("{}.shared_experts.up_proj.weight", mp), ff_s, d)?,
                down: Mat::from_file(file, &format!("{}.shared_experts.down_proj.weight", mp), d, ff_s)?,
                ff: ff_s,
            };
            let mut experts = Vec::with_capacity(cfg.n_routed_experts);
            for e in 0..cfg.n_routed_experts {
                let ep = format!("{}.experts.{}", mp, e);
                experts.push(SwiGluW {
                    gate: Mat::from_file(file, &format!("{}.gate_proj.weight", ep), cfg.expert_ff, d)?,
                    up: Mat::from_file(file, &format!("{}.up_proj.weight", ep), cfg.expert_ff, d)?,
                    down: Mat::from_file(file, &format!("{}.down_proj.weight", ep), d, cfg.expert_ff)?,
                    ff: cfg.expert_ff,
                });
            }
            let moe = MoeW { router_w, router_bias, shared, experts };
            layers.push(LayerW { norm1, norm2, mixer, moe });
        }

        // lm_head 行ノルム (枝刈り境界用): .goun に同梱されていれば使う、無ければ量子化後データから計算
        let row_norms: Vec<f32> = if file.has("embed_tokens.weight.row_norms") {
            let v = load_vec(file, "embed_tokens.weight.row_norms", cfg.vocab_size)?;
            v
        } else {
            let mut v = Vec::with_capacity(cfg.vocab_size);
            let mut buf = vec![0.0f32; d];
            for r in 0..cfg.vocab_size {
                embed.dequant_row(r, &mut buf);
                let mut s = 0.0f64;
                for &x in buf.iter() {
                    s += (x as f64) * (x as f64);
                }
                v.push(s.sqrt() as f32);
            }
            v
        };

        // クラスタテーブル (任意)。無ければ 1 クラスタ = 全語彙 (行ノルム降順)。
        let mut has_cluster_table = false;
        let mut order: Vec<u32> = (0..cfg.vocab_size as u32).collect();
        let mut cluster_size = cfg.vocab_size.max(1);
        if let Some(cl) = file.clusters() {
            if let (Some(cs), Some(arr)) = (
                cl.get("cluster_size").and_then(|x| x.as_u64()),
                cl.get("order").and_then(|x| x.as_array()),
            ) {
                let cs = cs as usize;
                if cs >= 1 && arr.len() == cfg.vocab_size {
                    let mut seen = vec![false; cfg.vocab_size];
                    let mut ok = true;
                    let mut ord: Vec<u32> = Vec::with_capacity(arr.len());
                    for x in arr {
                        let id = x.as_u64().unwrap_or(u64::MAX) as usize;
                        if id >= cfg.vocab_size || seen[id] {
                            ok = false;
                            break;
                        }
                        seen[id] = true;
                        ord.push(id as u32);
                    }
                    if ok {
                        order = ord;
                        cluster_size = cs;
                        has_cluster_table = true;
                    }
                }
            }
        }
        let prune_clusters = build_clusters(&order, cluster_size, &row_norms);

        // トークナイザ + 生成許可マスク
        let tok = match file.tokenizer() {
            Some(tv) => Some(Tokenizer::from_json(tv, cfg.bos_id, cfg.eos_id, cfg.pad_id, cfg.unk_id)?),
            None => None,
        };
        let mut allowed = vec![true; cfg.vocab_size];
        if let Some(t) = tok.as_ref() {
            allowed = t.allowed_mask(cfg.vocab_size);
        } else {
            for id in [cfg.bos_id, cfg.pad_id, cfg.unk_id] {
                if (id as usize) < cfg.vocab_size {
                    allowed[id as usize] = false;
                }
            }
        }

        let mut rope = RopeTable::new(cfg.head_dim, cfg.rope_theta);
        rope.ensure(cfg.max_seq_len.min(4096).max(1));

        Ok(Model {
            cfg,
            embed,
            final_norm,
            layers,
            row_norms,
            prune_clusters,
            has_cluster_table,
            rope: RefCell::new(rope),
            allowed,
            tok,
            file_quant: file.quant.clone(),
            file_bytes: file.file_len(),
        })
    }

    pub fn eos_id(&self) -> u32 {
        self.cfg.eos_id
    }

    // -----------------------------------------------------------------------
    // キャッシュ付き forward (T トークンまとめて処理可能)
    // -----------------------------------------------------------------------
    /// tokens をキャッシュに追加し、各トークンの最終隠れ状態 (最終 RMSNorm 後, 長さ d_model) を返す。
    pub fn forward_tokens(
        &self,
        cache: &mut Cache,
        tokens: &[u32],
        opts: &ForwardOpts,
    ) -> Result<(Vec<Vec<f32>>, ForwardStats), String> {
        let cfg = &self.cfg;
        let d = cfg.d_model;
        let t_len = tokens.len();
        if t_len == 0 {
            return Err("forward_tokens: empty token sequence".into());
        }
        if cache.seen + t_len > cfg.max_seq_len {
            return Err(format!(
                "sequence length {} exceeds max_seq_len {}",
                cache.seen + t_len,
                cfg.max_seq_len
            ));
        }
        for &t in tokens {
            if t as usize >= cfg.vocab_size {
                return Err(format!("token id {} out of vocab_size {}", t, cfg.vocab_size));
            }
        }
        let past = cache.seen;
        let mut x = vec![0.0f32; t_len * d];
        for (ti, &tok) in tokens.iter().enumerate() {
            self.embed.dequant_row(tok as usize, &mut x[ti * d..(ti + 1) * d]);
        }
        let mut h1 = vec![0.0f32; t_len * d];
        let mut mixer_out = vec![0.0f32; t_len * d];
        let mut moe_in = vec![0.0f32; t_len * d];
        let mut moe_out = vec![0.0f32; t_len * d];
        let mut stats = ForwardStats {
            layers_total: self.layers.len(),
            ..Default::default()
        };
        let mut exit_h: Option<Vec<f32>> = None;

        for (li, layer) in self.layers.iter().enumerate() {
            for ti in 0..t_len {
                rmsnorm(
                    &x[ti * d..(ti + 1) * d],
                    &layer.norm1,
                    cfg.eps,
                    &mut h1[ti * d..(ti + 1) * d],
                );
            }
            match &layer.mixer {
                MixerW::Ssm(sw) => {
                    let st = &mut cache.layers[li];
                    self.mixer_ssm(sw, st, &h1, t_len, &mut mixer_out);
                }
                MixerW::Attn(aw) => {
                    let st = &mut cache.layers[li];
                    self.mixer_attn(aw, st, &h1, t_len, past, &mut mixer_out);
                }
            }
            for i in 0..t_len * d {
                x[i] += mixer_out[i];
            }
            for ti in 0..t_len {
                rmsnorm(
                    &x[ti * d..(ti + 1) * d],
                    &layer.norm2,
                    cfg.eps,
                    &mut moe_in[ti * d..(ti + 1) * d],
                );
            }
            self.moe_forward_batch(&layer.moe, &moe_in, t_len, &mut moe_out);
            for i in 0..t_len * d {
                x[i] += moe_out[i];
            }
            stats.layers_executed += 1;

            // Margin-Driven Early Exit (T == 1 のデコード時のみ)
            if opts.early_exit_margin > 0.0 && t_len == 1 && li + 1 < self.layers.len() {
                let mut hn = vec![0.0f32; d];
                rmsnorm(&x[..d], &self.final_norm, cfg.eps, &mut hn);
                let mut lms = LmHeadStats::default();
                let (_id, top1, top2) = self.lm_head_argmax(&hn, None, 1.0, true, opts.two_stage, &mut lms);
                if top1 - top2 > opts.early_exit_margin {
                    exit_h = Some(hn);
                    stats.early_exits += 1;
                    stats.last_exit_layer = Some(li + 1);
                    break;
                }
            }
        }

        // 早期終了でスキップした層のキャッシュを (attn は) ゼロ埋めして整合性を保つ
        if exit_h.is_some() {
            let kv_dim = cfg.kv_dim();
            for (li, st) in cache.layers.iter_mut().enumerate() {
                if let LayerState::Attn { k, v } = st {
                    let need = (past + t_len) * kv_dim;
                    if k.len() < need {
                        k.resize(need, 0.0);
                        v.resize(need, 0.0);
                    }
                    let seg = &mut k[past * kv_dim..need];
                    seg.fill(0.0);
                    let segv = &mut v[past * kv_dim..need];
                    segv.fill(0.0);
                }
                let _ = li;
            }
        }
        cache.seen += t_len;

        let hs: Vec<Vec<f32>> = if let Some(h) = exit_h {
            vec![h]
        } else {
            let mut out = vec![vec![0.0f32; d]; t_len];
            for ti in 0..t_len {
                rmsnorm(&x[ti * d..(ti + 1) * d], &self.final_norm, cfg.eps, &mut out[ti]);
            }
            out
        };
        Ok((hs, stats))
    }

    // -----------------------------------------------------------------------
    // SSM (Mamba-2 SSD) — 逐次再帰 + 1-token 状態キャッシュ
    // -----------------------------------------------------------------------
    fn mixer_ssm(&self, w: &SsmW, state: &mut LayerState, h1: &[f32], t_len: usize, out: &mut [f32]) {
        let cfg = &self.cfg;
        let di = cfg.d_inner;
        let nh = cfg.ssm_nheads;
        let hd = cfg.ssm_headdim;
        let ns = cfg.d_state;
        let ng = cfg.ngroups;
        let dc = cfg.d_conv;
        let conv_dim = w.conv_dim;
        let d_ip = w.d_in_proj;
        let rep = nh / ng;
        let (conv_state, ssm_state) = match state {
            LayerState::Ssm { conv, ssm } => (conv, ssm),
            _ => unreachable!("ssm mixer on non-ssm layer state"),
        };
        let mut proj = vec![0.0f32; t_len * d_ip];
        w.in_proj.matmul(h1, t_len, &mut proj);
        let mut y_all = vec![0.0f32; t_len * di];
        let mut xbc = vec![0.0f32; conv_dim];
        let mut y_head = vec![0.0f32; hd];

        for ti in 0..t_len {
            let p = &proj[ti * d_ip..(ti + 1) * d_ip];
            let z = &p[..di];
            let raw = &p[di..di + conv_dim];
            let dt_raw = &p[di + conv_dim..];
            // depthwise causal conv + 状態シフト
            for c in 0..conv_dim {
                let wc = &w.conv_w[c * dc..(c + 1) * dc];
                let mut acc = w.conv_bias[c];
                if dc > 1 {
                    let cs = &mut conv_state[c * (dc - 1)..(c + 1) * (dc - 1)];
                    for k in 0..dc - 1 {
                        acc += wc[k] * cs[k];
                    }
                    acc += wc[dc - 1] * raw[c];
                    for k in 0..dc - 2 {
                        cs[k] = cs[k + 1];
                    }
                    cs[dc - 2] = raw[c];
                } else {
                    acc += wc[0] * raw[c];
                }
                xbc[c] = silu(acc);
            }
            let xs = &xbc[..di];
            let bm = &xbc[di..di + ng * ns];
            let cm = &xbc[di + ng * ns..di + 2 * ng * ns];
            let row = &mut y_all[ti * di..(ti + 1) * di];
            for h in 0..nh {
                let dt = softplus(dt_raw[h] + w.dt_bias[h]);
                let a = (dt * w.a[h]).exp();
                let g = h / rep;
                let xh = &xs[h * hd..(h + 1) * hd];
                let bvec = &bm[g * ns..(g + 1) * ns];
                let cvec = &cm[g * ns..(g + 1) * ns];
                let hs = &mut ssm_state[h * hd * ns..(h + 1) * hd * ns];
                for pk in 0..hd {
                    let xv = xh[pk];
                    let hrow = &mut hs[pk * ns..(pk + 1) * ns];
                    let mut acc = 0.0f32;
                    for n in 0..ns {
                        let hv = a * hrow[n] + dt * xv * bvec[n];
                        hrow[n] = hv;
                        acc += hv * cvec[n];
                    }
                    y_head[pk] = acc + w.d_vec[h] * xv;
                }
                row[h * hd..(h + 1) * hd].copy_from_slice(&y_head);
            }
            // RMSNormGated: y * rsqrt(mean(y^2)+eps) * weight * silu(z)
            let mut ss = 0.0f32;
            for &v in row.iter() {
                ss += v * v;
            }
            let rms = 1.0 / (ss / di as f32 + cfg.eps).sqrt();
            for i in 0..di {
                row[i] = row[i] * rms * w.gnorm_w[i] * silu(z[i]);
            }
        }
        w.out_proj.matmul(&y_all, t_len, out);
    }

    // -----------------------------------------------------------------------
    // Attention (GQA + RoPE + QK-Norm + attention sink + KV キャッシュ)
    // -----------------------------------------------------------------------
    fn mixer_attn(
        &self,
        w: &AttnW,
        state: &mut LayerState,
        h1: &[f32],
        t_len: usize,
        past: usize,
        out: &mut [f32],
    ) {
        let cfg = &self.cfg;
        let nq = cfg.n_q_heads;
        let nkv = cfg.n_kv_heads;
        let hd = cfg.head_dim;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let (k_cache, v_cache) = match state {
            LayerState::Attn { k, v } => (k, v),
            _ => unreachable!("attn mixer on non-attn layer state"),
        };
        let mut q = vec![0.0f32; t_len * q_dim];
        w.q.matmul(h1, t_len, &mut q);
        let mut k = vec![0.0f32; t_len * kv_dim];
        w.k.matmul(h1, t_len, &mut k);
        let mut v = vec![0.0f32; t_len * kv_dim];
        w.v.matmul(h1, t_len, &mut v);

        let need = (past + t_len) * kv_dim;
        if k_cache.len() < need {
            k_cache.resize(need, 0.0);
            v_cache.resize(need, 0.0);
        }
        {
            let mut rope = self.rope.borrow_mut();
            rope.ensure(past + t_len);
            for ti in 0..t_len {
                let pos = past + ti;
                if cfg.qk_norm {
                    for h in 0..nq {
                        rmsnorm_inplace(
                            &mut q[ti * q_dim + h * hd..ti * q_dim + (h + 1) * hd],
                            &w.q_norm,
                            cfg.eps,
                        );
                    }
                    for h in 0..nkv {
                        rmsnorm_inplace(
                            &mut k[ti * kv_dim + h * hd..ti * kv_dim + (h + 1) * hd],
                            &w.k_norm,
                            cfg.eps,
                        );
                    }
                }
                for h in 0..nq {
                    rope.apply(&mut q[ti * q_dim + h * hd..ti * q_dim + (h + 1) * hd], pos);
                }
                for h in 0..nkv {
                    rope.apply(&mut k[ti * kv_dim + h * hd..ti * kv_dim + (h + 1) * hd], pos);
                }
                k_cache[pos * kv_dim..(pos + 1) * kv_dim]
                    .copy_from_slice(&k[ti * kv_dim..(ti + 1) * kv_dim]);
                v_cache[pos * kv_dim..(pos + 1) * kv_dim]
                    .copy_from_slice(&v[ti * kv_dim..(ti + 1) * kv_dim]);
            }
        }

        let scale = 1.0 / (hd as f32).sqrt();
        let rep = nq / nkv;
        let mut attn_out = vec![0.0f32; t_len * q_dim];
        let mut scores = vec![0.0f32; past + t_len + 1];
        for ti in 0..t_len {
            let qpos = past + ti;
            for h in 0..nq {
                let kvh = h / rep;
                let qh = &q[ti * q_dim + h * hd..ti * q_dim + (h + 1) * hd];
                let mut mx = f32::NEG_INFINITY;
                for j in 0..=qpos {
                    let kj = &k_cache[j * kv_dim + kvh * hd..j * kv_dim + (kvh + 1) * hd];
                    let s = dot_f32(qh, kj) * scale;
                    scores[j] = s;
                    if s > mx {
                        mx = s;
                    }
                }
                let sink = w.sink_logits[h];
                if sink > mx {
                    mx = sink;
                }
                let mut sum = 0.0f32;
                for j in 0..=qpos {
                    let e = (scores[j] - mx).exp();
                    scores[j] = e;
                    sum += e;
                }
                sum += (sink - mx).exp();
                let inv = 1.0 / sum;
                let o = &mut attn_out[ti * q_dim + h * hd..ti * q_dim + (h + 1) * hd];
                for j in 0..=qpos {
                    let p = scores[j] * inv;
                    if p != 0.0 {
                        let vj = &v_cache[j * kv_dim + kvh * hd..j * kv_dim + (kvh + 1) * hd];
                        for x in 0..hd {
                            o[x] += p * vj[x];
                        }
                    }
                }
            }
        }
        w.o.matmul(&attn_out, t_len, out);
    }

    // -----------------------------------------------------------------------
    // DeepSeekMoE
    // -----------------------------------------------------------------------
    fn moe_forward_batch(&self, w: &MoeW, h: &[f32], t_len: usize, out: &mut [f32]) {
        let cfg = &self.cfg;
        let d = cfg.d_model;
        let ff_s = w.shared.ff;
        // shared expert (全トークン共通・バッチ行列積)
        let mut g = vec![0.0f32; t_len * ff_s];
        let mut u = vec![0.0f32; t_len * ff_s];
        w.shared.gate.matmul(h, t_len, &mut g);
        w.shared.up.matmul(h, t_len, &mut u);
        for i in 0..t_len * ff_s {
            g[i] = silu(g[i]) * u[i];
        }
        w.shared.down.matmul(&g, t_len, out);

        let e_n = cfg.n_routed_experts;
        let top_k = cfg.top_k;
        let ng = cfg.n_expert_groups;
        let kg = cfg.top_k_groups;
        let gsz = e_n / ng;
        let ff_e = cfg.expert_ff;
        let mut scores = vec![0.0f32; e_n];
        let mut choice = vec![0.0f32; e_n];
        let mut group_scores = vec![0.0f32; ng];
        let mut gate_buf = vec![0.0f32; ff_e];
        let mut up_buf = vec![0.0f32; ff_e];
        let mut tmp = vec![0.0f32; ff_e];
        let mut y = vec![0.0f32; d];
        let mut cand: Vec<usize> = Vec::with_capacity(kg * gsz);
        let mut exp_idx: Vec<usize> = Vec::with_capacity(top_k);
        let mut exp_w: Vec<f32> = Vec::with_capacity(top_k);

        for ti in 0..t_len {
            let x = &h[ti * d..(ti + 1) * d];
            for e in 0..e_n {
                let s = sigmoid(w.router_w.row_dot(e, x));
                scores[e] = s;
                choice[e] = s + w.router_bias[e];
            }
            // group score = 各グループ内 top-2 の choice の和
            for gi in 0..ng {
                let base = gi * gsz;
                let mut m1 = f32::NEG_INFINITY;
                let mut m2 = f32::NEG_INFINITY;
                for j in 0..gsz {
                    let v = choice[base + j];
                    if v > m1 {
                        m2 = m1;
                        m1 = v;
                    } else if v > m2 {
                        m2 = v;
                    }
                }
                group_scores[gi] = if gsz >= 2 { m1 + m2 } else { m1 };
            }
            // 上位 top_k_groups グループを選択 (score desc, index asc)
            let mut gidx: Vec<usize> = (0..ng).collect();
            gidx.sort_by(|&a, &b| {
                group_scores[b]
                    .partial_cmp(&group_scores[a])
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.cmp(&b))
            });
            let nsel_g = kg.min(ng);
            cand.clear();
            for &gi in gidx[..nsel_g].iter() {
                for j in 0..gsz {
                    cand.push(gi * gsz + j);
                }
            }
            // 選択グループ内から choice 上位 top_k
            cand.sort_by(|&a, &b| {
                choice[b]
                    .partial_cmp(&choice[a])
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.cmp(&b))
            });
            let nsel = top_k.min(cand.len());
            exp_idx.clear();
            exp_idx.extend_from_slice(&cand[..nsel]);
            exp_w.clear();
            let mut wsum = 0.0f32;
            for &e in exp_idx.iter() {
                let v = scores[e];
                exp_w.push(v);
                wsum += v;
            }
            if cfg.top_k > 1 && cfg.norm_topk_prob {
                let denom = wsum + 1e-20;
                for v in exp_w.iter_mut() {
                    *v /= denom;
                }
            }
            for v in exp_w.iter_mut() {
                *v *= cfg.routed_scaling_factor;
            }
            let o = &mut out[ti * d..(ti + 1) * d];
            for (i, &e) in exp_idx.iter().enumerate() {
                let ew = &w.experts[e];
                for f in 0..ew.ff {
                    gate_buf[f] = ew.gate.row_dot(f, x);
                    up_buf[f] = ew.up.row_dot(f, x);
                }
                for f in 0..ew.ff {
                    tmp[f] = silu(gate_buf[f]) * up_buf[f];
                }
                for r in 0..d {
                    y[r] = ew.down.row_dot(r, &tmp[..ew.ff]);
                }
                let wt = exp_w[i];
                for r in 0..d {
                    o[r] += wt * y[r];
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // lm_head (tied embed_tokens)
    // -----------------------------------------------------------------------
    /// 全語彙の logits を計算 (サンプリング時など)。
    pub fn lm_head_logits(&self, h: &[f32], out: &mut [f32], stats: &mut LmHeadStats) {
        let v_n = self.cfg.vocab_size;
        debug_assert!(out.len() >= v_n);
        for v in 0..v_n {
            out[v] = self.embed.row_dot(v, h);
        }
        stats.evals += v_n as u64;
    }

    /// 厳密 argmax (+ 必要なら top2)。Cauchy–Schwarz 上界による枝刈り付き。
    ///
    /// 戻り値: (best_id, best_logit, second_logit)。second_logit は want_top2=false なら -inf。
    /// 枝刈りは「上界 ≤ 現時点の閾値」のときだけスキップするので、結果は全走査と厳密に一致する。
    pub fn lm_head_argmax(
        &self,
        h: &[f32],
        seen: Option<&SeenSet>,
        rep_pen: f32,
        want_top2: bool,
        two_stage: bool,
        stats: &mut LmHeadStats,
    ) -> (u32, f32, f32) {
        let vocab = self.cfg.vocab_size;
        let hnorm = l2_norm(h);
        let safety = 1.0005f32;
        let epsb = 1e-5f32;
        // 枝刈りが安全なのは repetition penalty が logit を増やさない rep_pen >= 1 のときだけ
        let prune = rep_pen >= 1.0 && hnorm > 0.0 && self.row_norms.len() == vocab;
        let mut best = f32::NEG_INFINITY;
        let mut best_id = 0u32;
        let mut second = f32::NEG_INFINITY;

        let push = |id: u32, val: f32, best: &mut f32, best_id: &mut u32, second: &mut f32| {
            if val > *best {
                *second = *best;
                *best = val;
                *best_id = id;
            } else if val > *second {
                *second = val;
            }
        };

        if two_stage && prune && self.prune_clusters.len() > 1 {
            for cluster in self.prune_clusters.iter() {
                let cbound = hnorm * cluster.max_norm * safety + epsb;
                let thresh = if want_top2 { second } else { best };
                if cbound <= thresh {
                    break;
                }
                for &v in cluster.tokens.iter() {
                    let vi = v as usize;
                    if !self.allowed[vi] {
                        continue;
                    }
                    let bound = hnorm * self.row_norms[vi] * safety + epsb;
                    let thresh = if want_top2 { second } else { best };
                    if bound <= thresh {
                        break; // クラスタ内は行ノルム降順
                    }
                    let logit = self.embed.row_dot(vi, h);
                    stats.evals += 1;
                    let is_seen = seen.map_or(false, |s| s.contains(v));
                    let val = apply_rep_penalty(logit, is_seen, rep_pen);
                    push(v, val, &mut best, &mut best_id, &mut second);
                }
            }
        } else {
            for v in 0..vocab as u32 {
                let vi = v as usize;
                if !self.allowed[vi] {
                    continue;
                }
                if prune {
                    let bound = hnorm * self.row_norms[vi] * safety + epsb;
                    let thresh = if want_top2 { second } else { best };
                    if bound <= thresh {
                        continue;
                    }
                }
                let logit = self.embed.row_dot(vi, h);
                stats.evals += 1;
                let is_seen = seen.map_or(false, |s| s.contains(v));
                let val = apply_rep_penalty(logit, is_seen, rep_pen);
                push(v, val, &mut best, &mut best_id, &mut second);
            }
        }
        (best_id, best, second)
    }

    /// greedy (temperature <= 0): allowed mask + repetition penalty を考慮した argmax。
    pub fn greedy_next(
        &self,
        h: &[f32],
        seen: &SeenSet,
        rep_pen: f32,
        two_stage: bool,
        stats: &mut LmHeadStats,
    ) -> u32 {
        self.lm_head_argmax(h, Some(seen), rep_pen, false, two_stage, stats).0
    }

    /// モデル情報 (--info 用)。
    pub fn info_string(&self) -> String {
        let c = &self.cfg;
        format!(
            "kouun-rs model: quant={} file={:.2} MB\n  layers={} ({}) d_model={} vocab={} max_seq_len={}\n  attn: n_q={} n_kv={} head_dim={} rope_theta={} qk_norm={} sink={}\n  ssm: mamba2 d_state={} headdim={} d_conv={} expand={} ngroups={} d_inner={} nheads={}\n  moe: routed={} shared={} top_k={} ff={} groups={} top_k_groups={} scale={} norm_topk={}\n  lm_head: tied embed_tokens, cluster_table={}, two_stage_prune={}\n  tokenizer: {}",
            self.file_quant,
            self.file_bytes as f64 / 1e6,
            c.n_layers,
            c.layer_types.join(","),
            c.d_model,
            c.vocab_size,
            c.max_seq_len,
            c.n_q_heads,
            c.n_kv_heads,
            c.head_dim,
            c.rope_theta,
            c.qk_norm,
            c.attention_sink_tokens,
            c.d_state,
            c.ssm_headdim,
            c.d_conv,
            c.expand,
            c.ngroups,
            c.d_inner,
            c.ssm_nheads,
            c.n_routed_experts,
            c.n_shared_experts,
            c.top_k,
            c.expert_ff,
            c.n_expert_groups,
            c.top_k_groups,
            c.routed_scaling_factor,
            c.norm_topk_prob,
            if self.has_cluster_table { "yes" } else { "no" },
            self.prune_clusters.len(),
            if self.tok.is_some() { "embedded" } else { "none" },
        )
    }
}

fn build_clusters(order: &[u32], cluster_size: usize, row_norms: &[f32]) -> Vec<Cluster> {
    let cs = cluster_size.max(1);
    let mut clusters: Vec<Cluster> = Vec::new();
    let vocab = row_norms.len();
    let mut start = 0usize;
    while start < order.len() {
        let end = (start + cs).min(order.len());
        let mut toks: Vec<u32> = order[start..end]
            .iter()
            .copied()
            .filter(|&t| (t as usize) < vocab)
            .collect();
        toks.sort_by(|&a, &b| {
            row_norms[b as usize]
                .partial_cmp(&row_norms[a as usize])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(&b))
        });
        let max_norm = toks
            .first()
            .map(|&t| row_norms[t as usize])
            .unwrap_or(0.0);
        clusters.push(Cluster { tokens: toks, max_norm });
        start = end;
    }
    clusters.sort_by(|a, b| {
        b.max_norm
            .partial_cmp(&a.max_norm)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    clusters
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clusters_partition_tokens() {
        let norms: Vec<f32> = (0..10).map(|i| (i as f32 * 0.37).sin().abs() + 0.1).collect();
        let order: Vec<u32> = (0..10).collect();
        let cl = build_clusters(&order, 4, &norms);
        assert_eq!(cl.len(), 3);
        let total: usize = cl.iter().map(|c| c.tokens.len()).sum();
        assert_eq!(total, 10);
        // クラスタは max_norm 降順
        for w in cl.windows(2) {
            assert!(w[0].max_norm >= w[1].max_norm);
        }
        // クラスタ内は行ノルム降順
        for c in cl.iter() {
            for w in c.tokens.windows(2) {
                assert!(norms[w[0] as usize] >= norms[w[1] as usize]);
            }
        }
    }
}
