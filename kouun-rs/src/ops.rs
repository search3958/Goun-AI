//! 基本演算: RMSNorm / RoPE / SiLU / Softmax / サンプリング / PRNG。

use crate::quant::dot_f32;

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// PyTorch F.softplus (beta=1, threshold=20) と同じ挙動。
#[inline]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

/// RMSNorm: out = x * rsqrt(mean(x^2) + eps) * w
pub fn rmsnorm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let rms = 1.0 / (ss / n as f32 + eps).sqrt();
    for i in 0..n {
        out[i] = x[i] * rms * w[i];
    }
}

/// インプレース RMSNorm (QK-Norm 用)。
pub fn rmsnorm_inplace(x: &mut [f32], w: &[f32], eps: f32) {
    let n = x.len();
    let mut ss = 0.0f32;
    for &v in x.iter() {
        ss += v * v;
    }
    let rms = 1.0 / (ss / n as f32 + eps).sqrt();
    for i in 0..n {
        x[i] = x[i] * rms * w[i];
    }
}

/// L2 ノルム
#[inline]
pub fn l2_norm(x: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for &v in x {
        s += v * v;
    }
    s.sqrt()
}

/// 数値安定な softmax (インプレース)。
pub fn softmax_inplace(scores: &mut [f32]) {
    let mut m = f32::NEG_INFINITY;
    for &s in scores.iter() {
        if s > m {
            m = s;
        }
    }
    let mut sum = 0.0f32;
    for s in scores.iter_mut() {
        let e = (*s - m).exp();
        *s = e;
        sum += e;
    }
    let inv = 1.0 / sum;
    for s in scores.iter_mut() {
        *s *= inv;
    }
}

// ---------------------------------------------------------------------------
// RoPE (half-split 回転) cos/sin テーブル
// ---------------------------------------------------------------------------
pub struct RopeTable {
    pub head_dim: usize,
    pub theta: f32,
    half: usize,
    /// [len * half] で cos/sin を持つ (前半分のみ、後半は同じ値を使う)。
    cos: Vec<f32>,
    sin: Vec<f32>,
    len: usize,
}

impl RopeTable {
    pub fn new(head_dim: usize, theta: f32) -> Self {
        let half = head_dim / 2;
        RopeTable { head_dim, theta, half, cos: Vec::new(), sin: Vec::new(), len: 0 }
    }

    pub fn ensure(&mut self, need: usize) {
        if need <= self.len {
            return;
        }
        let mut new_len = self.len.max(256);
        while new_len < need {
            new_len *= 2;
        }
        let half = self.half;
        self.cos.resize(new_len * half, 0.0);
        self.sin.resize(new_len * half, 0.0);
        // inv_freq[i] = 1 / theta^(2i / head_dim)
        let mut inv_freq = vec![0.0f32; half];
        for i in 0..half {
            inv_freq[i] = 1.0 / (self.theta as f64).powf((2 * i) as f64 / self.head_dim as f64) as f32;
        }
        for pos in self.len..new_len {
            let base = pos * half;
            for i in 0..half {
                let ang = pos as f32 * inv_freq[i];
                self.cos[base + i] = ang.cos();
                self.sin[base + i] = ang.sin();
            }
        }
        self.len = new_len;
    }

    /// x (長さ head_dim) を位置 pos で回転。
    #[inline]
    pub fn apply(&self, x: &mut [f32], pos: usize) {
        let half = self.half;
        let base = pos * half;
        for i in 0..half {
            let c = self.cos[base + i];
            let s = self.sin[base + i];
            let a = x[i];
            let b = x[i + half];
            x[i] = a * c - b * s;
            x[i + half] = b * c + a * s;
        }
    }
}

// ---------------------------------------------------------------------------
// PRNG (xorshift64*)
// ---------------------------------------------------------------------------
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng { state: if seed == 0 { 0x9e3779b97f4a7c15 } else { seed } }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545f4914f6cdd1d)
    }

    /// [0, 1) の一様乱数
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / (1u32 << 24) as f32
    }
}

/// repetition penalty (HF 準拠): logit > 0 なら割る、そうでなければ掛ける。
#[inline]
pub fn apply_rep_penalty(logit: f32, seen: bool, pen: f32) -> f32 {
    if !seen || pen == 1.0 {
        logit
    } else if logit > 0.0 {
        logit / pen
    } else {
        logit * pen
    }
}

/// temperature / top_k / top_p サンプリング (greedy は呼び出し側で別経路)。
/// logits は既に repetition penalty と allowed mask が適用済みであること。
pub fn sample_from_logits(logits: &[f32], temperature: f32, top_k: usize, top_p: f32, rng: &mut Rng) -> u32 {
    let n = logits.len();
    if n == 0 {
        return 0;
    }
    let temp = if temperature > 0.0 { temperature } else { 1.0 };
    // top_k 候補
    let mut idx: Vec<u32> = (0..n as u32).collect();
    let mut cand: Vec<(u32, f32)> = Vec::with_capacity(n);
    if top_k > 0 && top_k < n {
        let mut all: Vec<(u32, f32)> = (0..n as u32).map(|i| (i, logits[i as usize])).collect();
        all.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        all.truncate(top_k);
        cand = all;
    } else {
        cand.reserve(n);
        for (i, &l) in logits.iter().enumerate() {
            cand.push((i as u32, l));
        }
    }
    let _ = &mut idx;
    // softmax(logits / temp)
    let mut m = f32::NEG_INFINITY;
    for &(_, l) in cand.iter() {
        if l > m {
            m = l;
        }
    }
    let mut sum = 0.0f32;
    let mut probs: Vec<(u32, f32)> = Vec::with_capacity(cand.len());
    for &(i, l) in cand.iter() {
        let e = ((l - m) / temp).exp();
        sum += e;
        probs.push((i, e));
    }
    if sum <= 0.0 || !sum.is_finite() {
        // すべて -inf (あり得ないが安全策): 最大のものを返す
        let mut best = 0u32;
        let mut bl = f32::NEG_INFINITY;
        for (i, &l) in logits.iter().enumerate() {
            if l > bl {
                bl = l;
                best = i as u32;
            }
        }
        return best;
    }
    for p in probs.iter_mut() {
        p.1 /= sum;
    }
    // top_p (nucleus): 降順で累積が top_p を超える直前まで残す (keep = (cum - p) < top_p, keep[0]=true)
    if top_p > 0.0 && top_p < 1.0 {
        probs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let mut cum = 0.0f32;
        let mut kept: Vec<(u32, f32)> = Vec::new();
        for (i, (id, p)) in probs.iter().enumerate() {
            let prev = cum;
            cum += *p;
            if i == 0 || prev < top_p {
                kept.push((*id, *p));
            } else {
                break;
            }
        }
        let s: f32 = kept.iter().map(|x| x.1).sum();
        probs = kept;
        if s > 0.0 {
            for p in probs.iter_mut() {
                p.1 /= s;
            }
        }
    }
    // multinomial
    let u = rng.next_f32();
    let mut acc = 0.0f32;
    for (id, p) in probs.iter() {
        acc += *p;
        if u < acc {
            return *id;
        }
    }
    probs.last().map(|x| x.0).unwrap_or(0)
}

/// 既出トークンの集合 (repetition penalty 用、重複なし)。
pub struct SeenSet {
    mask: Vec<bool>,
    pub ids: Vec<u32>,
}

impl SeenSet {
    pub fn new(vocab: usize) -> Self {
        SeenSet { mask: vec![false; vocab], ids: Vec::new() }
    }
    #[inline]
    pub fn contains(&self, id: u32) -> bool {
        self.mask.get(id as usize).copied().unwrap_or(false)
    }
    pub fn insert(&mut self, id: u32) {
        if let Some(m) = self.mask.get_mut(id as usize) {
            if !*m {
                *m = true;
                self.ids.push(id);
            }
        }
    }
    pub fn clear(&mut self) {
        for &id in self.ids.iter() {
            self.mask[id as usize] = false;
        }
        self.ids.clear();
    }
    pub fn sync_from(&mut self, tokens: &[u32]) {
        self.clear();
        for &t in tokens {
            self.insert(t);
        }
    }
}

/// 高速 argmax (f32 スライス、NaN 無視)。
#[inline]
pub fn argmax(x: &[f32]) -> u32 {
    let mut best = 0u32;
    let mut bl = f32::NEG_INFINITY;
    for (i, &v) in x.iter().enumerate() {
        if v > bl {
            bl = v;
            best = i as u32;
        }
    }
    best
}

/// ベクトル化された内積の再エクスポート (model.rs 用)。
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    dot_f32(a, b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rmsnorm_matches_formula() {
        let x = [1.0f32, 2.0, 3.0, 4.0];
        let w = [1.5f32, 0.5, 2.0, 1.0];
        let eps = 1e-6f32;
        let mut out = [0f32; 4];
        rmsnorm(&x, &w, eps, &mut out);
        let ms = (1.0 + 4.0 + 9.0 + 16.0) / 4.0 + eps;
        let r = 1.0 / ms.sqrt();
        for i in 0..4 {
            assert!((out[i] - x[i] * r * w[i]).abs() < 1e-6);
        }
    }

    #[test]
    fn rope_rotation_preserves_norm() {
        let mut t = RopeTable::new(8, 10000.0);
        t.ensure(16);
        let mut x = [0.3f32, -1.2, 0.5, 2.0, 1.0, 0.25, -0.5, 0.75];
        let before = l2_norm(&x);
        t.apply(&mut x, 5);
        let after = l2_norm(&x);
        assert!((before - after).abs() < 1e-5);
        // 位置 0 は回転なし
        let mut y = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let y0 = y;
        t.apply(&mut y, 0);
        for i in 0..8 {
            assert!((y[i] - y0[i]).abs() < 1e-6);
        }
    }

    #[test]
    fn sampling_respects_top_k() {
        let logits = [0.1f32, 5.0, 0.2, 4.0, 0.3];
        let mut rng = Rng::new(42);
        for _ in 0..100 {
            let id = sample_from_logits(&logits, 1.0, 2, 0.0, &mut rng);
            assert!(id == 1 || id == 3, "picked {}", id);
        }
    }

    #[test]
    fn rep_penalty_semantics() {
        assert_eq!(apply_rep_penalty(2.0, true, 2.0), 1.0);
        assert_eq!(apply_rep_penalty(-2.0, true, 2.0), -4.0);
        assert_eq!(apply_rep_penalty(2.0, false, 2.0), 2.0);
    }
}
