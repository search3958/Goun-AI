//! fp16 変換とブロック量子化 (q8_0 / q4_0) の高速ドット積。
//!
//! - q8_0 ブロック (34 byte): `[scale: f16 LE][q: i8 × 32]`、値 = scale * q[i]。
//! - q4_0 ブロック (18 byte): `[scale: f16 LE][packed nibble × 16]`。
//!   バイト j の下位 nibble = 要素 j (0..15)、上位 nibble = 要素 j+16 (16..31)。
//!   値 = scale * (nibble - 8)  (符号付き -8..7)。
//!
//! カーネルは 2 系統:
//!   - ポータブルな純 Rust ループ (固定長配列 + 8 本アキュムレータで自動ベクトル化しやすい形)
//!   - x86_64 のみ: 実行時検出 (AVX2 + FMA + F16C) で std::arch カーネルへディスパッチ。
//!     非対応 CPU / 他アーキテクチャでは自動的にスカラーループへフォールバックする。

use std::sync::OnceLock;

pub const QK: usize = 32;
pub const Q8_BLOCK_BYTES: usize = 34;
pub const Q4_BLOCK_BYTES: usize = 18;

// ---------------------------------------------------------------------------
// IEEE 754 binary16 ↔ f32
// ---------------------------------------------------------------------------
/// FP16 → FP32 (Fabian Giesen の分岐なし bit アルゴリズム)。
/// subnormal / zero / inf / NaN もビット厳密。
#[inline]
pub fn f16_bits_to_f32_u32(bits: u32) -> f32 {
    let w = bits << 16;
    let sign = w & 0x8000_0000;
    let two_w = w.wrapping_add(w);
    let normalized = f32::from_bits((two_w >> 4) + (0xE0 << 23)) * f32::from_bits(15 << 23);
    let denormalized = f32::from_bits((two_w >> 17) | (126 << 23)) - 0.5f32;
    let cutoff: u32 = 1 << 27;
    let mag = if two_w < cutoff { denormalized.to_bits() } else { normalized.to_bits() };
    f32::from_bits(sign | mag)
}

#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    f16_bits_to_f32_u32(bits as u32)
}

/// f32 → f16 (round-to-nearest-even)。テスト・書き出し用。
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if frac != 0 { 0x0200 | (frac >> 13) as u16 } else { 0 };
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    if unbiased >= -14 {
        let mut e = (unbiased + 15) as u32;
        let mut f = frac >> 13;
        let rem = frac & 0x1fff;
        if rem > 0x1000 || (rem == 0x1000 && (f & 1) == 1) {
            f += 1;
            if f == 0x400 {
                f = 0;
                e += 1;
                if e >= 0x1f {
                    return sign | 0x7c00;
                }
            }
        }
        return sign | ((e as u16) << 10) | (f as u16);
    }
    if unbiased < -25 {
        return sign;
    }
    let shift = (-14 - unbiased) as u32 + 13;
    let mant = frac | 0x0080_0000;
    let mut f = mant >> shift;
    let rem_mask = (1u32 << shift) - 1;
    let rem = mant & rem_mask;
    let half = 1u32 << (shift - 1);
    if rem > half || (rem == half && (f & 1) == 1) {
        f += 1;
    }
    sign | (f as u16)
}

// ---------------------------------------------------------------------------
// 逆量子化 (1 行)
// ---------------------------------------------------------------------------
pub fn dequant_f16(bytes: &[u8], out: &mut [f32]) {
    for (i, o) in out.iter_mut().enumerate() {
        let bits = (bytes[2 * i] as u32) | ((bytes[2 * i + 1] as u32) << 8);
        *o = f16_bits_to_f32_u32(bits);
    }
}

pub fn dequant_q8_0(bytes: &[u8], out: &mut [f32]) {
    let n = out.len();
    let nb = n / QK;
    for b in 0..nb {
        let off = b * Q8_BLOCK_BYTES;
        let d = f16_to_f32(u16::from_le_bytes([bytes[off], bytes[off + 1]]));
        let q = &bytes[off + 2..off + Q8_BLOCK_BYTES];
        let o = &mut out[b * QK..(b + 1) * QK];
        for j in 0..QK {
            o[j] = d * (q[j] as i8 as f32);
        }
    }
}

pub fn dequant_q4_0(bytes: &[u8], out: &mut [f32]) {
    let n = out.len();
    let nb = n / QK;
    for b in 0..nb {
        let off = b * Q4_BLOCK_BYTES;
        let d = f16_to_f32(u16::from_le_bytes([bytes[off], bytes[off + 1]]));
        let qs = &bytes[off + 2..off + Q4_BLOCK_BYTES];
        let o = &mut out[b * QK..(b + 1) * QK];
        for j in 0..16 {
            let byte = qs[j];
            let lo = (byte & 0x0f) as i32 - 8;
            let hi = (byte >> 4) as i32 - 8;
            o[j] = d * (lo as f32);
            o[j + 16] = d * (hi as f32);
        }
    }
}

// ---------------------------------------------------------------------------
// スカラーループ (ポータブル / フォールバック)
// ---------------------------------------------------------------------------
/// f32 ベクトル同士の内積 (8 本アキュムレータ)。
#[inline]
pub fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let n8 = n & !7;
    let mut acc = [0.0f32; 8];
    let mut i = 0;
    while i < n8 {
        for j in 0..8 {
            acc[j] += a[i + j] * b[i + j];
        }
        i += 8;
    }
    let mut s = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    while i < n {
        s += a[i] * b[i];
        i += 1;
    }
    s
}

/// f32 ベクトル × f16 行。
#[inline]
pub fn dot_f16_scalar(x: &[f32], bytes: &[u8], cols: usize) -> f32 {
    let n8 = cols & !7;
    let mut acc = [0.0f32; 8];
    let mut i = 0;
    while i < n8 {
        for j in 0..8 {
            let idx = i + j;
            let bits = (bytes[2 * idx] as u32) | ((bytes[2 * idx + 1] as u32) << 8);
            acc[j] += x[idx] * f16_bits_to_f32_u32(bits);
        }
        i += 8;
    }
    let mut s = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    while i < cols {
        let bits = (bytes[2 * i] as u32) | ((bytes[2 * i + 1] as u32) << 8);
        s += x[i] * f16_bits_to_f32_u32(bits);
        i += 1;
    }
    s
}

/// f32 ベクトル × q8_0 行 (cols は 32 の倍数)。
#[inline]
pub fn dot_q8_0_scalar(x: &[f32], bytes: &[u8], cols: usize) -> f32 {
    let nb = cols / QK;
    let mut total = 0.0f32;
    for b in 0..nb {
        let off = b * Q8_BLOCK_BYTES;
        let d = f16_to_f32(u16::from_le_bytes([bytes[off], bytes[off + 1]]));
        let q = &bytes[off + 2..off + Q8_BLOCK_BYTES];
        let xb = &x[b * QK..(b + 1) * QK];
        let mut qf = [0.0f32; QK];
        for j in 0..QK {
            qf[j] = (q[j] as i8) as f32;
        }
        let mut acc = [0.0f32; 8];
        for blk in 0..4 {
            let base = blk * 8;
            for k in 0..8 {
                acc[k] += xb[base + k] * qf[base + k];
            }
        }
        let s = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
        total += s * d;
    }
    total
}

/// f32 ベクトル × q4_0 行 (cols は 32 の倍数)。
#[inline]
pub fn dot_q4_0_scalar(x: &[f32], bytes: &[u8], cols: usize) -> f32 {
    let nb = cols / QK;
    let mut total = 0.0f32;
    for b in 0..nb {
        let off = b * Q4_BLOCK_BYTES;
        let d = f16_to_f32(u16::from_le_bytes([bytes[off], bytes[off + 1]]));
        let qs = &bytes[off + 2..off + Q4_BLOCK_BYTES];
        let xb = &x[b * QK..(b + 1) * QK];
        let mut w = [0.0f32; QK];
        for j in 0..16 {
            let byte = qs[j];
            w[j] = ((byte & 0x0f) as i32 - 8) as f32;
            w[j + 16] = ((byte >> 4) as i32 - 8) as f32;
        }
        let mut acc = [0.0f32; 8];
        for blk in 0..4 {
            let base = blk * 8;
            for k in 0..8 {
                acc[k] += xb[base + k] * w[base + k];
            }
        }
        let s = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
        total += s * d;
    }
    total
}

// ---------------------------------------------------------------------------
// x86_64 AVX2 / FMA / F16C カーネル (実行時ディスパッチ)
// ---------------------------------------------------------------------------
#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn hsum256(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let s = _mm_add_ps(lo, hi);
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        _mm_cvtss_f32(s)
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let pa = a.as_ptr();
        let pb = b.as_ptr();
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 32 <= n {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i + 8)), _mm256_loadu_ps(pb.add(i + 8)), acc1);
            acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i + 16)), _mm256_loadu_ps(pb.add(i + 16)), acc2);
            acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i + 24)), _mm256_loadu_ps(pb.add(i + 24)), acc3);
            i += 32;
        }
        while i + 8 <= n {
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(pa.add(i)), _mm256_loadu_ps(pb.add(i)), acc0);
            i += 8;
        }
        let acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        let mut s = hsum256(acc);
        while i < n {
            s += *pa.add(i) * *pb.add(i);
            i += 1;
        }
        s
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn dot_f16_avx2(x: &[f32], bytes: &[u8], cols: usize) -> f32 {
        let px = x.as_ptr();
        let pb = bytes.as_ptr();
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 32 <= cols {
            let h0 = _mm_loadu_si128(pb.add(2 * i) as *const __m128i);
            let h1 = _mm_loadu_si128(pb.add(2 * i + 16) as *const __m128i);
            let h2 = _mm_loadu_si128(pb.add(2 * i + 32) as *const __m128i);
            let h3 = _mm_loadu_si128(pb.add(2 * i + 48) as *const __m128i);
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(px.add(i)), _mm256_cvtph_ps(h0), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(px.add(i + 8)), _mm256_cvtph_ps(h1), acc1);
            acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(px.add(i + 16)), _mm256_cvtph_ps(h2), acc2);
            acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(px.add(i + 24)), _mm256_cvtph_ps(h3), acc3);
            i += 32;
        }
        while i + 8 <= cols {
            let h = _mm_loadu_si128(pb.add(2 * i) as *const __m128i);
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(px.add(i)), _mm256_cvtph_ps(h), acc0);
            i += 8;
        }
        let acc = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        let mut s = hsum256(acc);
        while i < cols {
            let bits = (*pb.add(2 * i) as u32) | ((*pb.add(2 * i + 1) as u32) << 8);
            s += *px.add(i) * f16_bits_to_f32_u32(bits);
            i += 1;
        }
        s
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_q8_0_avx2(x: &[f32], bytes: &[u8], cols: usize) -> f32 {
        let nb = cols / QK;
        let px = x.as_ptr();
        let pb = bytes.as_ptr();
        let mut total_v = _mm256_setzero_ps();
        for b in 0..nb {
            let off = b * Q8_BLOCK_BYTES;
            let d = f16_to_f32(u16::from_le_bytes([*pb.add(off), *pb.add(off + 1)]));
            let q = pb.add(off + 2);
            let xb = px.add(b * QK);
            let qlo = _mm_loadu_si128(q as *const __m128i);
            let qhi = _mm_loadu_si128(q.add(16) as *const __m128i);
            let q0 = _mm256_cvtepi8_epi32(qlo);
            let q1 = _mm256_cvtepi8_epi32(_mm_srli_si128(qlo, 8));
            let q2 = _mm256_cvtepi8_epi32(qhi);
            let q3 = _mm256_cvtepi8_epi32(_mm_srli_si128(qhi, 8));
            let mut acc = _mm256_mul_ps(_mm256_loadu_ps(xb), _mm256_cvtepi32_ps(q0));
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(xb.add(8)), _mm256_cvtepi32_ps(q1), acc);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(xb.add(16)), _mm256_cvtepi32_ps(q2), acc);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(xb.add(24)), _mm256_cvtepi32_ps(q3), acc);
            total_v = _mm256_fmadd_ps(acc, _mm256_set1_ps(d), total_v);
        }
        hsum256(total_v)
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn dot_q4_0_avx2(x: &[f32], bytes: &[u8], cols: usize) -> f32 {
        let nb = cols / QK;
        let px = x.as_ptr();
        let pb = bytes.as_ptr();
        let mask0f = _mm_set1_epi8(0x0f);
        let eight = _mm_set1_epi8(8);
        let mut total_v = _mm256_setzero_ps();
        for b in 0..nb {
            let off = b * Q4_BLOCK_BYTES;
            let d = f16_to_f32(u16::from_le_bytes([*pb.add(off), *pb.add(off + 1)]));
            let v = _mm_loadu_si128(pb.add(off + 2) as *const __m128i);
            let lo = _mm_and_si128(v, mask0f);
            let hi = _mm_and_si128(_mm_srli_epi16(v, 4), mask0f);
            let lo_s = _mm_sub_epi8(lo, eight);
            let hi_s = _mm_sub_epi8(hi, eight);
            let q0 = _mm256_cvtepi8_epi32(lo_s);
            let q1 = _mm256_cvtepi8_epi32(_mm_srli_si128(lo_s, 8));
            let q2 = _mm256_cvtepi8_epi32(hi_s);
            let q3 = _mm256_cvtepi8_epi32(_mm_srli_si128(hi_s, 8));
            let xb = px.add(b * QK);
            let mut acc = _mm256_mul_ps(_mm256_loadu_ps(xb), _mm256_cvtepi32_ps(q0));
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(xb.add(8)), _mm256_cvtepi32_ps(q1), acc);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(xb.add(16)), _mm256_cvtepi32_ps(q2), acc);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(xb.add(24)), _mm256_cvtepi32_ps(q3), acc);
            total_v = _mm256_fmadd_ps(acc, _mm256_set1_ps(d), total_v);
        }
        hsum256(total_v)
    }
}

// ---------------------------------------------------------------------------
// ディスパッチ
// ---------------------------------------------------------------------------
#[derive(Clone, Copy)]
pub struct Kernels {
    pub name: &'static str,
    pub dot_f32: unsafe fn(&[f32], &[f32]) -> f32,
    pub dot_f16: unsafe fn(&[f32], &[u8], usize) -> f32,
    pub dot_q8_0: unsafe fn(&[f32], &[u8], usize) -> f32,
    pub dot_q4_0: unsafe fn(&[f32], &[u8], usize) -> f32,
}

static KERNELS: OnceLock<Kernels> = OnceLock::new();

pub fn kernels() -> &'static Kernels {
    KERNELS.get_or_init(detect_kernels)
}

fn detect_kernels() -> Kernels {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            let f16_fn: unsafe fn(&[f32], &[u8], usize) -> f32 = if is_x86_feature_detected!("f16c") {
                x86::dot_f16_avx2
            } else {
                dot_f16_scalar
            };
            return Kernels {
                name: "avx2/fma",
                dot_f32: x86::dot_f32_avx2,
                dot_f16: f16_fn,
                dot_q8_0: x86::dot_q8_0_avx2,
                dot_q4_0: x86::dot_q4_0_avx2,
            };
        }
    }
    Kernels {
        name: "scalar",
        dot_f32: dot_f32_scalar,
        dot_f16: dot_f16_scalar,
        dot_q8_0: dot_q8_0_scalar,
        dot_q4_0: dot_q4_0_scalar,
    }
}

/// 最適カーネルにディスパッチする内積。
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    unsafe { (kernels().dot_f32)(a, b) }
}

#[inline]
pub fn dot_f16(x: &[f32], bytes: &[u8], cols: usize) -> f32 {
    unsafe { (kernels().dot_f16)(x, bytes, cols) }
}

#[inline]
pub fn dot_q8_0(x: &[f32], bytes: &[u8], cols: usize) -> f32 {
    unsafe { (kernels().dot_q8_0)(x, bytes, cols) }
}

#[inline]
pub fn dot_q4_0(x: &[f32], bytes: &[u8], cols: usize) -> f32 {
    unsafe { (kernels().dot_q4_0)(x, bytes, cols) }
}

/// 行の L2 ノルム (量子化後データから直接計算)。
pub fn row_l2_norm_row(mat: &crate::format::Mat, r: usize, buf: &mut [f32]) -> f32 {
    mat.dequant_row(r, buf);
    let mut s = 0.0f32;
    for &v in buf.iter() {
        s += v * v;
    }
    s.sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_roundtrip_known_values() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x3555), 0.33325195);
        assert_eq!(f32_to_f16(1.0), 0x3c00);
        assert_eq!(f32_to_f16(-2.0), 0xc000);
        assert_eq!(f32_to_f16(0.1), 0x2e66); // 0.099975586
        let a = f32::from_bits(0x3f80_1000);
        assert_eq!(f32_to_f16(a) & 0x3ff, 0);
        let b = f32::from_bits(0x3f80_3000);
        assert_eq!(f32_to_f16(b) & 0x3ff, 2);
        assert_eq!(f16_to_f32(0x0001), 2.0f32.powi(-24));
        assert_eq!(f32_to_f16(2.0f32.powi(-24)), 1);
        assert_eq!(f32_to_f16(6.0e-8), 1);
    }

    #[test]
    fn f16_exhaustive_all_bits() {
        for bits in 0u32..=0xffff {
            let b = bits as u16;
            let f = f16_to_f32(b);
            if (b & 0x7c00) == 0x7c00 {
                if (b & 0x3ff) == 0 {
                    assert!(f.is_infinite(), "bits={:#06x} f={}", b, f);
                    assert_eq!(f.is_sign_negative(), (b & 0x8000) != 0);
                } else {
                    assert!(f.is_nan(), "bits={:#06x} f={}", b, f);
                }
                continue;
            }
            assert_eq!(f32_to_f16(f), b, "bits={:#06x} f={}", b, f);
        }
    }

    #[test]
    fn f16_all_finite_roundtrip() {
        for bits in [0x0001u16, 0x03ff, 0x0400, 0x3555, 0x3c00, 0x7bff, 0x8001, 0xbc00] {
            let f = f16_to_f32(bits);
            assert_eq!(f32_to_f16(f), bits, "bits={:#06x} f={}", bits, f);
        }
    }

    #[test]
    fn q8_dot_matches_dequant_all_kernels() {
        let cols = 64;
        let mut bytes = Vec::new();
        let mut x = vec![0.0f32; cols];
        for i in 0..cols {
            x[i] = (i as f32 * 0.37).sin();
        }
        for b in 0..2 {
            bytes.extend_from_slice(&f32_to_f16(0.5 + 0.25 * b as f32).to_le_bytes());
            for j in 0..32 {
                bytes.push(((b * 32 + j) as i32 - 32) as i8 as u8);
            }
        }
        let mut w = vec![0.0f32; cols];
        dequant_q8_0(&bytes, &mut w);
        let expect = dot_f32_scalar(&x, &w);
        for (name, got) in [
            ("scalar", dot_q8_0_scalar(&x, &bytes, cols)),
            ("dispatch", dot_q8_0(&x, &bytes, cols)),
        ] {
            assert!((expect - got).abs() < 1e-4, "{}: {} vs {}", name, expect, got);
        }
        // f16 経路
        let fbytes: Vec<u8> = w.iter().flat_map(|&v| f32_to_f16(v).to_le_bytes()).collect();
        let got = dot_f16(&x, &fbytes, cols);
        assert!((expect - got).abs() < 2e-3, "f16: {} vs {}", expect, got);
        let got_scalar = dot_f16_scalar(&x, &fbytes, cols);
        assert!((expect - got_scalar).abs() < 2e-3, "f16 scalar: {} vs {}", expect, got_scalar);
        // f32 経路
        let got = dot_f32(&x, &w);
        assert!((expect - got).abs() < 1e-5);
    }

    #[test]
    fn q4_dot_matches_dequant_all_kernels() {
        let cols = 32;
        let x: Vec<f32> = (0..cols).map(|i| ((i * 7) % 13) as f32 * 0.1 - 0.5).collect();
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&f32_to_f16(0.25).to_le_bytes());
        for j in 0..16 {
            let lo = (j as u8) & 0x0f;
            let hi = ((15 - j) as u8) & 0x0f;
            bytes.push(lo | (hi << 4));
        }
        let mut w = vec![0.0f32; cols];
        dequant_q4_0(&bytes, &mut w);
        let expect = dot_f32_scalar(&x, &w);
        // 値の確認
        assert_eq!(w[0], (0.0 - 8.0) * 0.25);
        assert_eq!(w[8], 0.0);
        assert_eq!(w[16 + 15], (0.0 - 8.0) * 0.25);
        for (name, got) in [
            ("scalar", dot_q4_0_scalar(&x, &bytes, cols)),
            ("dispatch", dot_q4_0(&x, &bytes, cols)),
        ] {
            assert!((expect - got).abs() < 1e-5, "{}: {} vs {}", name, expect, got);
        }
        // 複数ブロック (cols=96) でも一致
        let x3: Vec<f32> = (0..96).map(|i| (i as f32 * 0.173).cos()).collect();
        let mut b3 = Vec::new();
        for blk in 0..3 {
            b3.extend_from_slice(&f32_to_f16(0.1 * (blk + 1) as f32).to_le_bytes());
            for j in 0..16 {
                let lo = ((j + blk) as u8) & 0x0f;
                let hi = ((j * 3 + blk) as u8) & 0x0f;
                b3.push(lo | (hi << 4));
            }
        }
        let mut w3 = vec![0.0f32; 96];
        dequant_q4_0(&b3, &mut w3);
        let e3 = dot_f32_scalar(&x3, &w3);
        assert!((e3 - dot_q4_0(&x3, &b3, 96)).abs() < 1e-5);
        assert!((e3 - dot_q4_0_scalar(&x3, &b3, 96)).abs() < 1e-5);
    }

    #[test]
    fn dispatch_reports_kernel() {
        let k = kernels();
        eprintln!("selected kernel: {}", k.name);
        assert!(k.name == "avx2/fma" || k.name == "scalar");
    }
}
