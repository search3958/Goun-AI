//! 自己回帰生成エンジン: greedy / sampling / prompt lookup drafting / streaming。

use crate::model::{Cache, CacheSnap, ForwardOpts, LmHeadStats, Model};
use crate::ops::{apply_rep_penalty, sample_from_logits, Rng, SeenSet};
use crate::tokenizer::Tokenizer;
use std::time::Instant;

#[derive(Clone, Debug)]
pub struct GenConfig {
    pub max_new: usize,
    /// <= 0 で greedy。
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub rep_pen: f32,
    pub seed: Option<u64>,
    pub early_exit_margin: f32,
    pub two_stage: bool,
    pub prompt_lookup: bool,
    pub prompt_lookup_max: usize,
    pub prompt_lookup_min_ngram: usize,
    pub stop_strings: Vec<String>,
}

impl Default for GenConfig {
    fn default() -> Self {
        GenConfig {
            max_new: 128,
            temperature: 0.6,
            top_p: 0.9,
            top_k: 40,
            rep_pen: 1.15,
            seed: None,
            early_exit_margin: 0.0,
            two_stage: true,
            prompt_lookup: false,
            prompt_lookup_max: 8,
            prompt_lookup_min_ngram: 2,
            stop_strings: Vec::new(),
        }
    }
}

#[derive(Default, Clone, Debug)]
pub struct GenStats {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub forwards: usize,
    pub draft_proposed: usize,
    pub draft_accepted: usize,
    pub early_exits: usize,
    pub layers_executed: u64,
    pub lm_head_evals: u64,
    /// forward_tokens に費やした時間 (prefill 除く / decode 内訳)
    pub fwd_ms: f64,
    /// スナップショット/復元に費やした時間
    pub snap_ms: f64,
    /// バッチ forward で処理したトークン数 (PLD 検証含む)
    pub batch_tokens: usize,
}

#[derive(Debug)]
pub struct GenResult {
    pub generated_ids: Vec<u32>,
    pub text: String,
    pub stop_reason: String,
    pub matched_stop: Option<String>,
    pub stats: GenStats,
}

// ---------------------------------------------------------------------------
// ストリーミング表示 (不完全 UTF-8 と停止文字列の断片を保留)
// ---------------------------------------------------------------------------
pub struct Emitter {
    stops: Vec<String>,
    pending_bytes: Vec<u8>,
    carry: String,
    emitted: String,
    pub stopped: bool,
    pub matched: Option<String>,
}

impl Emitter {
    pub fn new(stops: Vec<String>) -> Self {
        Emitter {
            stops,
            pending_bytes: Vec::new(),
            carry: String::new(),
            emitted: String::new(),
            stopped: false,
            matched: None,
        }
    }

    /// 1 トークン追加 → 確定した差分テキストを返す。
    pub fn push(&mut self, tok: &Tokenizer, id: u32) -> String {
        if self.stopped {
            return String::new();
        }
        let piece = tok.decode_incremental(&[id], &mut self.pending_bytes);
        if piece.is_empty() {
            return String::new();
        }
        self.feed(piece)
    }

    fn feed(&mut self, piece: String) -> String {
        let full = format!("{}{}", self.carry, piece);
        if !self.stops.is_empty() {
            let mut best: Option<(usize, usize)> = None;
            for (si, s) in self.stops.iter().enumerate() {
                if let Some(p) = full.find(s.as_str()) {
                    if best.map_or(true, |(bp, _)| p < bp) {
                        best = Some((p, si));
                    }
                }
            }
            if let Some((pos, si)) = best {
                let emit = full[..pos].to_string();
                self.carry.clear();
                self.stopped = true;
                self.matched = Some(self.stops[si].clone());
                self.emitted.push_str(&emit);
                return emit;
            }
            // 停止文字列の接頭辞になりうる末尾を保留
            let mut hold = 0usize;
            for s in self.stops.iter() {
                let maxk = (s.len().saturating_sub(1)).min(full.len());
                for k in (hold + 1..=maxk).rev() {
                    if full.is_char_boundary(full.len() - k)
                        && s.is_char_boundary(k)
                        && full.ends_with(&s[..k])
                    {
                        hold = k;
                        break;
                    }
                }
            }
            if hold > 0 {
                let cut = full.len() - hold;
                let emit = full[..cut].to_string();
                self.carry = full[cut..].to_string();
                self.emitted.push_str(&emit);
                return emit;
            }
        }
        self.carry.clear();
        self.emitted.push_str(&full);
        full
    }

    /// 生成終了時の残り (保留していたテキスト)。
    pub fn finalize(&mut self) -> String {
        if self.stopped {
            return String::new();
        }
        let rest = std::mem::take(&mut self.carry);
        self.emitted.push_str(&rest);
        rest
    }

    pub fn text(&self) -> &str {
        &self.emitted
    }
}

// ---------------------------------------------------------------------------
// Prompt Lookup Drafting: 履歴中の n-gram 一致から下書きトークンを引く
// ---------------------------------------------------------------------------
/// hist: 処理済みトークン列 (prompt + 生成済み)。next: 直前に選ばれた次トークン。
/// hist + [next] の末尾 n-gram に一致する過去出現を探し、その後のトークンを下書きとして返す。
pub fn ngram_draft(hist: &[u32], next: u32, max_draft: usize, min_ngram: usize) -> Vec<u32> {
    if max_draft == 0 {
        return Vec::new();
    }
    let mut seq: Vec<u32> = Vec::with_capacity(hist.len() + 1);
    seq.extend_from_slice(hist);
    seq.push(next);
    let n = seq.len();
    let min_ng = min_ngram.max(1);
    if n <= min_ng + 1 || hist.is_empty() {
        return Vec::new();
    }
    let max_ng = 4.min(n - 1);
    for ng in (min_ng..=max_ng).rev() {
        let suffix = &seq[n - ng..n];
        for j in (0..n - ng).rev() {
            if seq[j..j + ng] == *suffix {
                let start = j + ng;
                if start >= hist.len() {
                    continue;
                }
                let end = (start + max_draft).min(hist.len());
                if end > start {
                    return hist[start..end].to_vec();
                }
            }
        }
    }
    Vec::new()
}

// ---------------------------------------------------------------------------
// 1 トークン選択
// ---------------------------------------------------------------------------
fn select_next(
    model: &Model,
    h: &[f32],
    seen: &SeenSet,
    cfg: &GenConfig,
    greedy: bool,
    rng: &mut Rng,
    lm_stats: &mut LmHeadStats,
    logits_buf: &mut Vec<f32>,
) -> u32 {
    if greedy {
        return model.greedy_next(h, seen, cfg.rep_pen, cfg.two_stage, lm_stats);
    }
    let vocab = model.cfg.vocab_size;
    if logits_buf.len() < vocab {
        logits_buf.resize(vocab, 0.0);
    }
    model.lm_head_logits(h, &mut logits_buf[..vocab], lm_stats);
    if cfg.rep_pen != 1.0 {
        for &id in seen.ids.iter() {
            let i = id as usize;
            if i < vocab {
                logits_buf[i] = apply_rep_penalty(logits_buf[i], true, cfg.rep_pen);
            }
        }
    }
    for v in 0..vocab {
        if !model.allowed[v] {
            logits_buf[v] = f32::NEG_INFINITY;
        }
    }
    sample_from_logits(&logits_buf[..vocab], cfg.temperature, cfg.top_k, cfg.top_p, rng)
}

/// 自己回帰生成。`prompt_ids` は BOS を含む完全なプロンプト ID 列を渡す。
pub fn generate(
    model: &Model,
    tok: &Tokenizer,
    prompt_ids: &[u32],
    cfg: &GenConfig,
    mut on_text: Option<&mut dyn FnMut(&str)>,
) -> Result<GenResult, String> {
    let eos = model.cfg.eos_id;
    let fopts = ForwardOpts { early_exit_margin: cfg.early_exit_margin, two_stage: cfg.two_stage };
    let mut cache = Cache::new(&model.cfg);

    let mut stats = GenStats { prompt_tokens: prompt_ids.len(), ..Default::default() };
    let t0 = Instant::now();
    let (hs, fs) = model.forward_tokens(&mut cache, prompt_ids, &fopts)?;
    stats.prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
    stats.forwards = 1;
    stats.early_exits += fs.early_exits;
    stats.layers_executed += fs.layers_executed as u64;

    let mut tokens: Vec<u32> = prompt_ids.to_vec();
    let mut last_h: Vec<f32> = hs.last().unwrap().clone();
    let mut seen = SeenSet::new(model.cfg.vocab_size);
    for &t in prompt_ids {
        seen.insert(t);
    }
    let mut rng = Rng::new(cfg.seed.unwrap_or(0x1234_5678_9abc_def0));
    let mut lm_stats = LmHeadStats::default();
    let mut logits_buf: Vec<f32> = Vec::new();
    let mut emitter = Emitter::new(cfg.stop_strings.clone());
    let mut out_ids: Vec<u32> = Vec::new();
    let mut snap = CacheSnap::empty(&model.cfg);

    let greedy = cfg.temperature <= 0.0;
    let pld_enabled = cfg.prompt_lookup && greedy && cfg.rep_pen == 1.0 && cfg.early_exit_margin <= 0.0;

    let mut max_new = cfg.max_new;
    let mut capped_by_len = false;
    if model.cfg.max_seq_len > prompt_ids.len() {
        let room = model.cfg.max_seq_len - prompt_ids.len();
        if max_new > room {
            max_new = room;
            capped_by_len = true;
        }
    } else {
        max_new = 0;
        capped_by_len = true;
    }
    let mut stop_reason = if capped_by_len { "max_seq_len".to_string() } else { "max_new_tokens".to_string() };
    let mut stopped = false;

    while out_ids.len() < max_new && !stopped {
        let td = Instant::now();
        let next = select_next(
            model,
            &last_h,
            &seen,
            cfg,
            greedy,
            &mut rng,
            &mut lm_stats,
            &mut logits_buf,
        );
        if next == eos {
            stop_reason = "eos".to_string();
            stats.decode_ms += td.elapsed().as_secs_f64() * 1000.0;
            break;
        }

        // ---- Prompt Lookup Drafting (greedy のみ) ----
        if pld_enabled && max_new - out_ids.len() > 1 {
            let draft = ngram_draft(&tokens, next, cfg.prompt_lookup_max, cfg.prompt_lookup_min_ngram);
            if !draft.is_empty() {
                let mut cand = Vec::with_capacity(1 + draft.len());
                cand.push(next);
                cand.extend_from_slice(&draft);
                let ts0 = Instant::now();
                cache.snapshot_into(&model.cfg, &mut snap);
                stats.snap_ms += ts0.elapsed().as_secs_f64() * 1000.0;
                let tf = Instant::now();
                let (chs, fs) = model.forward_tokens(&mut cache, &cand, &fopts)?;
                stats.fwd_ms += tf.elapsed().as_secs_f64() * 1000.0;
                stats.batch_tokens += cand.len();
                stats.forwards += 1;
                stats.early_exits += fs.early_exits;
                stats.layers_executed += fs.layers_executed as u64;
                stats.draft_proposed += draft.len();
                let c = cand.len();
                let mut j = 1usize;
                while j < c {
                    let pred = model.greedy_next(&chs[j - 1], &seen, 1.0, cfg.two_stage, &mut lm_stats);
                    if pred == cand[j] {
                        j += 1;
                    } else {
                        break;
                    }
                }
                if j == c {
                    stats.draft_accepted += c - 1;
                    tokens.extend_from_slice(&cand);
                    last_h = chs[c - 1].clone();
                } else {
                    stats.draft_accepted += j - 1;
                    let tr0 = Instant::now();
                    cache.restore(&snap);
                    stats.snap_ms += tr0.elapsed().as_secs_f64() * 1000.0;
                    let tf2 = Instant::now();
                    let (rhs, fs2) = model.forward_tokens(&mut cache, &cand[..j], &fopts)?;
                    stats.fwd_ms += tf2.elapsed().as_secs_f64() * 1000.0;
                    stats.batch_tokens += j;
                    stats.forwards += 1;
                    stats.early_exits += fs2.early_exits;
                    stats.layers_executed += fs2.layers_executed as u64;
                    tokens.extend_from_slice(&cand[..j]);
                    last_h = rhs[j - 1].clone();
                }
                // 確定トークンを出力へ
                for &id in cand[..j].iter() {
                    if id == eos {
                        stop_reason = "eos".to_string();
                        stopped = true;
                        break;
                    }
                    out_ids.push(id);
                    seen.insert(id);
                    let delta = emitter.push(tok, id);
                    if !delta.is_empty() {
                        if let Some(cb) = on_text.as_deref_mut() {
                            cb(&delta);
                        }
                    }
                    if emitter.stopped {
                        stop_reason = "stop_string".to_string();
                        stopped = true;
                        break;
                    }
                    if out_ids.len() >= max_new {
                        stop_reason = if capped_by_len { "max_seq_len".into() } else { "max_new_tokens".into() };
                        stopped = true;
                        break;
                    }
                }
                stats.decode_ms += td.elapsed().as_secs_f64() * 1000.0;
                continue;
            }
        }

        // ---- 通常の 1 トークン経路 ----
        out_ids.push(next);
        seen.insert(next);
        tokens.push(next);
        let delta = emitter.push(tok, next);
        if !delta.is_empty() {
            if let Some(cb) = on_text.as_deref_mut() {
                cb(&delta);
            }
        }
        if emitter.stopped {
            stop_reason = "stop_string".to_string();
            stats.decode_ms += td.elapsed().as_secs_f64() * 1000.0;
            break;
        }
        if out_ids.len() >= max_new {
            stop_reason = if capped_by_len { "max_seq_len".into() } else { "max_new_tokens".into() };
            stats.decode_ms += td.elapsed().as_secs_f64() * 1000.0;
            break;
        }
        let tf = Instant::now();
        let (nhs, fs) = model.forward_tokens(&mut cache, &[next], &fopts)?;
        stats.fwd_ms += tf.elapsed().as_secs_f64() * 1000.0;
        stats.batch_tokens += 1;
        stats.forwards += 1;
        stats.early_exits += fs.early_exits;
        stats.layers_executed += fs.layers_executed as u64;
        last_h = nhs[0].clone();
        stats.decode_ms += td.elapsed().as_secs_f64() * 1000.0;
    }

    // 残りの保留テキスト
    let tail = emitter.finalize();
    if !tail.is_empty() {
        if let Some(cb) = on_text.as_deref_mut() {
            cb(&tail);
        }
    }
    stats.generated_tokens = out_ids.len();
    stats.lm_head_evals = lm_stats.evals;
    Ok(GenResult {
        generated_ids: out_ids,
        text: emitter.text().to_string(),
        stop_reason,
        matched_stop: emitter.matched.clone(),
        stats,
    })
}

/// `--prompt` 形式 / chat.py と同じプロンプト整形。
pub fn format_prompt(text: &str, mode: &str) -> String {
    match mode {
        "raw" | "none" | "" => text.to_string(),
        "qa_ja" => format!("## 指示\n{}\n## 回答\n", text),
        "qa_en" | "qa_code" | "qa" => format!("## Instruction\n{}\n## Response\n", text),
        _ => text.to_string(),
    }
}

/// chat.py の --mode auto と同じ判定: かな/漢字/ハングルを含めば qa_ja、それ以外は qa_en。
pub fn resolve_mode(mode: &str, text: &str) -> String {
    if mode != "auto" {
        return mode.to_string();
    }
    for ch in text.chars() {
        let o = ch as u32;
        if (0x3040..=0x30FF).contains(&o) || (0x4E00..=0x9FFF).contains(&o) || (0xAC00..=0xD7AF).contains(&o) {
            return "qa_ja".to_string();
        }
    }
    "qa_en".to_string()
}

pub const STOP_STRINGS: [&str; 4] = ["\n## 指示", "\n## Instruction", "\n## 回答", "\n## Response"];

/// chat.py と同じ停止文字列リスト。
pub fn stopped_stop_strings() -> Vec<String> {
    STOP_STRINGS.iter().map(|s| s.to_string()).collect()
}

/// Linux の VmHWM (peak RSS, KB) を読む。取れなければ None。
pub fn peak_rss_kb() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in s.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let num: String = rest.chars().filter(|c| c.is_ascii_digit()).collect();
            return num.parse::<u64>().ok();
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ngram_draft_finds_continuation() {
        // 履歴 "a b c a b" に next=c を足すと suffix "a b c" が位置 0 に一致 → 続きも見つかる
        let hist = [1u32, 2, 3, 4, 5, 1, 2];
        let draft = ngram_draft(&hist, 3, 4, 2);
        // seq = 1,2,3,4,5,1,2,3 ; suffix ng=3 = [1,2,3] が j=0 に一致 → continuation = hist[3..7] = [4,5,1,2]
        assert_eq!(draft, vec![4, 5, 1, 2]);
    }

    #[test]
    fn ngram_draft_empty_when_no_match() {
        let hist = [1u32, 2, 3, 4];
        assert!(ngram_draft(&hist, 9, 4, 2).is_empty());
        assert!(ngram_draft(&[], 9, 4, 2).is_empty());
    }

    #[test]
    fn emitter_handles_stops_and_holdback() {
        // (stops は小文字・ASCII のテスト文字列で検証)
        let stops = vec!["\n##".to_string(), "END".to_string()];
        let mut e = Emitter::new(stops);
        let d1 = e.feed("hello\n#".to_string());
        assert_eq!(d1, "hello"); // "\n#" は停止文字列 "\n##" の接頭辞なので保留
        let d2 = e.feed("world".to_string());
        // 保留 "\n#" + "world" → 停止文字列ではないので全部放出
        assert_eq!(d2, "\n#world");
        assert!(!e.stopped);
        let d3 = e.feed("xxENDyy".to_string());
        assert_eq!(d3, "xx");
        assert!(e.stopped);
        assert_eq!(e.matched.as_deref(), Some("END"));
    }
}
