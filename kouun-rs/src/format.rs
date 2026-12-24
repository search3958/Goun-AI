//! `.goun` ファイルフォーマットのパーサーと `mmap` 読み込み、行列ビュー。

use crate::quant::{self, QK};
use memmap2::Mmap;
use serde_json::Value;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

pub const MAGIC: &[u8; 8] = b"GOUNRS01";
pub const VERSION: u32 = 1;
pub const PREAMBLE_LEN: usize = 64;

/// 量子化ブロックサイズ (要素数)。q8_0 / q4_0 共通。
pub const BLOCK_SIZE: usize = QK;
pub const Q8_BLOCK_BYTES: usize = 34; // [f16 scale][i8 × 32]
pub const Q4_BLOCK_BYTES: usize = 18; // [f16 scale][packed nibbles × 16]

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    F16,
    Q8_0,
    Q4_0,
}

impl DType {
    pub fn parse(s: &str) -> Option<DType> {
        match s {
            "f32" => Some(DType::F32),
            "f16" => Some(DType::F16),
            "q8_0" => Some(DType::Q8_0),
            "q4_0" => Some(DType::Q4_0),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            DType::F32 => "f32",
            DType::F16 => "f16",
            DType::Q8_0 => "q8_0",
            DType::Q4_0 => "q4_0",
        }
    }

    pub fn is_quantized(self) -> bool {
        matches!(self, DType::Q8_0 | DType::Q4_0)
    }

    pub fn block_bytes(self) -> usize {
        match self {
            DType::Q8_0 => Q8_BLOCK_BYTES,
            DType::Q4_0 => Q4_BLOCK_BYTES,
            _ => 0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorMeta {
    pub name: String,
    pub dtype: DType,
    /// 元の論理 shape (例: [600, 64])。
    pub shape: Vec<usize>,
    /// ファイル先頭からの絶対オフセット。
    pub offset: usize,
    pub nbytes: usize,
    pub rows: usize,
    pub cols: usize,
    pub blocks_per_row: usize,
}

fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}
fn u64_at(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3], b[o + 4], b[o + 5], b[o + 6], b[o + 7]])
}

/// mmap 済みの `.goun` ファイル。
pub struct GounFile {
    mmap: Mmap,
    pub header: Value,
    pub data_offset: usize,
    pub quant: String,
    pub version: u32,
    tensors: HashMap<String, TensorMeta>,
    pub tensor_order: Vec<String>,
}

impl GounFile {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<GounFile, String> {
        let path = path.as_ref();
        let f = File::open(path).map_err(|e| format!("cannot open {}: {}", path.display(), e))?;
        // SAFETY: 読み取り専用 mmap。ファイルはこの構造体が生きている間は追記されない前提
        // (推論中に書き換えられないよう read-only open)。境界は下で全て検証する。
        let mmap = unsafe { Mmap::map(&f).map_err(|e| format!("mmap failed: {}", e))? };
        Self::from_mmap(mmap)
    }

    pub fn from_mmap(mmap: Mmap) -> Result<GounFile, String> {
        let len = mmap.len();
        if len < PREAMBLE_LEN {
            return Err(format!("file too small: {} bytes", len));
        }
        let b = &mmap[..];
        if &b[0..8] != MAGIC {
            return Err(format!(
                "bad magic: {:?} (expected {:?})",
                &b[0..8],
                std::str::from_utf8(MAGIC).unwrap()
            ));
        }
        let version = u32_at(b, 8);
        if version != VERSION {
            return Err(format!("unsupported .goun version: {}", version));
        }
        let header_len = u32_at(b, 12) as usize;
        let data_offset = u64_at(b, 16) as usize;
        let file_size = u64_at(b, 24) as usize;
        let n_tensors = u64_at(b, 32) as usize;
        if PREAMBLE_LEN + header_len > len {
            return Err("header exceeds file size".to_string());
        }
        if data_offset < PREAMBLE_LEN + header_len || data_offset > len {
            return Err(format!("bad data_offset {} (file len {})", data_offset, len));
        }
        if file_size != 0 && file_size != len {
            return Err(format!("file size mismatch: preamble {}, actual {}", file_size, len));
        }
        let header_bytes = &b[PREAMBLE_LEN..PREAMBLE_LEN + header_len];
        let header: Value = serde_json::from_slice(header_bytes)
            .map_err(|e| format!("header JSON parse error: {}", e))?;
        let quant = header
            .get("quant")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
            .to_string();

        let tarr = header
            .get("tensors")
            .and_then(|v| v.as_array())
            .ok_or_else(|| "header missing 'tensors'".to_string())?;
        if tarr.len() != n_tensors {
            return Err(format!(
                "tensor count mismatch: preamble {} vs header {}",
                n_tensors,
                tarr.len()
            ));
        }
        let mut tensors = HashMap::with_capacity(tarr.len());
        let mut tensor_order = Vec::with_capacity(tarr.len());
        for tv in tarr {
            let name = tv
                .get("name")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "tensor missing name".to_string())?
                .to_string();
            let dtype_str = tv.get("dtype").and_then(|v| v.as_str()).unwrap_or("");
            let dtype = DType::parse(dtype_str)
                .ok_or_else(|| format!("tensor {}: unknown dtype {:?}", name, dtype_str))?;
            let shape: Vec<usize> = tv
                .get("shape")
                .and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_u64().map(|u| u as usize)).collect())
                .ok_or_else(|| format!("tensor {}: bad shape", name))?;
            let rel_off = tv.get("offset").and_then(|v| v.as_u64()).unwrap_or(u64::MAX) as usize;
            let nbytes = tv.get("nbytes").and_then(|v| v.as_u64()).unwrap_or(u64::MAX) as usize;
            let abs_off = data_offset
                .checked_add(rel_off)
                .ok_or_else(|| format!("tensor {}: offset overflow", name))?;
            let end = abs_off
                .checked_add(nbytes)
                .ok_or_else(|| format!("tensor {}: size overflow", name))?;
            if end > len {
                return Err(format!(
                    "tensor {}: data out of bounds ({}..{} > {})",
                    name, abs_off, end, len
                ));
            }
            let (rows, cols) = if shape.len() == 2 {
                (shape[0], shape[1])
            } else {
                (1, shape.iter().product::<usize>())
            };
            let blocks_per_row = if dtype.is_quantized() {
                // 最終次元が 32 の倍数の行列のみ量子化されている。
                let last = *shape.last().unwrap_or(&cols);
                if last % QK != 0 {
                    return Err(format!(
                        "tensor {}: quantized dtype {} but last dim {} not a multiple of {}",
                        name, dtype.as_str(), last, QK
                    ));
                }
                last / QK
            } else {
                0
            };
            let m = TensorMeta { name: name.clone(), dtype, shape, offset: abs_off, nbytes, rows, cols, blocks_per_row };
            tensor_order.push(name.clone());
            tensors.insert(name, m);
        }
        Ok(GounFile { mmap, header, data_offset, quant, version, tensors, tensor_order })
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorMeta> {
        self.tensors.get(name)
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// テンソルのデータスライス (mmap 内を直接参照)。
    pub fn data(&self, name: &str) -> Result<&[u8], String> {
        let m = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor: {}", name))?;
        Ok(&self.mmap[m.offset..m.offset + m.nbytes])
    }

    pub fn config(&self) -> Result<&Value, String> {
        self.header
            .get("config")
            .ok_or_else(|| "header missing 'config'".to_string())
    }

    pub fn tokenizer(&self) -> Option<&Value> {
        match self.header.get("tokenizer") {
            Some(Value::Null) | None => None,
            Some(v) => Some(v),
        }
    }

    pub fn clusters(&self) -> Option<&Value> {
        match self.header.get("lm_head_clusters") {
            Some(Value::Null) | None => None,
            Some(v) => Some(v),
        }
    }

    pub fn file_len(&self) -> usize {
        self.mmap.len()
    }

    pub fn num_tensors(&self) -> usize {
        self.tensors.len()
    }
}

/// 行優先 2 次元重み行列のビュー (mmap のデータを直接参照)。
#[derive(Clone, Copy)]
pub struct Mat<'a> {
    pub name: &'a str,
    pub dtype: DType,
    pub rows: usize,
    pub cols: usize,
    pub data: &'a [u8],
    pub row_stride: usize, // 1 行あたりのバイト数
}

impl<'a> Mat<'a> {
    /// `.goun` 内の 2 次元テンソルからビューを作る。shape が期待と違えばエラー。
    pub fn from_file(f: &'a GounFile, name: &str, rows: usize, cols: usize) -> Result<Mat<'a>, String> {
        let m = f.tensor(name).ok_or_else(|| format!("missing tensor: {}", name))?;
        if m.shape.len() != 2 || m.shape[0] != rows || m.shape[1] != cols {
            return Err(format!(
                "tensor {}: shape {:?} != expected [{}, {}]",
                name, m.shape, rows, cols
            ));
        }
        let data = &f.data(name)?[..m.nbytes];
        let row_stride = match m.dtype {
            DType::F32 => cols * 4,
            DType::F16 => cols * 2,
            DType::Q8_0 | DType::Q4_0 => {
                let nb = cols / QK;
                nb * m.dtype.block_bytes()
            }
        };
        if data.len() < rows * row_stride {
            return Err(format!(
                "tensor {}: data too small ({} < {})",
                name,
                data.len(),
                rows * row_stride
            ));
        }
        let name_ref: &'a str = m.name.as_str();
        Ok(Mat { name: name_ref, dtype: m.dtype, rows, cols, data, row_stride })
    }

    /// shape に依存しないビュー (ヘッダーの rows/cols を信頼する)。
    pub fn from_file_auto(f: &'a GounFile, name: &str) -> Result<Mat<'a>, String> {
        let m = f.tensor(name).ok_or_else(|| format!("missing tensor: {}", name))?;
        let rows = if m.shape.len() >= 2 {
            m.shape[..m.shape.len() - 1].iter().product::<usize>()
        } else {
            1
        };
        let cols = *m.shape.last().unwrap_or(&1);
        let data = &f.data(name)?[..m.nbytes];
        let row_stride = match m.dtype {
            DType::F32 => cols * 4,
            DType::F16 => cols * 2,
            DType::Q8_0 | DType::Q4_0 => (cols / QK) * m.dtype.block_bytes(),
        };
        if data.len() < rows * row_stride {
            return Err(format!(
                "tensor {}: data too small ({} < {})",
                name,
                data.len(),
                rows * row_stride
            ));
        }
        let name_ref: &'a str = m.name.as_str();
        Ok(Mat { name: name_ref, dtype: m.dtype, rows, cols, data, row_stride })
    }

    #[inline]
    pub fn row_slice(&self, r: usize) -> &'a [u8] {
        let o = r * self.row_stride;
        &self.data[o..o + self.row_stride]
    }

    /// 1 行 r とベクトル x (長さ cols) の内積。
    #[inline]
    pub fn row_dot(&self, r: usize, x: &[f32]) -> f32 {
        debug_assert_eq!(x.len(), self.cols);
        let bytes = self.row_slice(r);
        match self.dtype {
            DType::F32 => {
                let w: &[f32] = unsafe {
                    std::slice::from_raw_parts(bytes.as_ptr() as *const f32, self.cols)
                };
                quant::dot_f32(x, w)
            }
            DType::F16 => quant::dot_f16(x, bytes, self.cols),
            DType::Q8_0 => quant::dot_q8_0(x, bytes, self.cols),
            DType::Q4_0 => quant::dot_q4_0(x, bytes, self.cols),
        }
    }

    /// 行 r を f32 に展開して out (長さ cols) へ。
    pub fn dequant_row(&self, r: usize, out: &mut [f32]) {
        debug_assert_eq!(out.len(), self.cols);
        let bytes = self.row_slice(r);
        match self.dtype {
            DType::F32 => {
                let w: &[f32] = unsafe {
                    std::slice::from_raw_parts(bytes.as_ptr() as *const f32, self.cols)
                };
                out.copy_from_slice(w);
            }
            DType::F16 => quant::dequant_f16(bytes, out),
            DType::Q8_0 => quant::dequant_q8_0(bytes, out),
            DType::Q4_0 => quant::dequant_q4_0(bytes, out),
        }
    }

    /// y = W · x  (W: [rows, cols], x: [cols], y: [rows])。
    /// カーネル選択は行ループの外で 1 回だけ行い、ホットループでは間接呼び出しだけにする。
    pub fn matvec(&self, x: &[f32], y: &mut [f32]) {
        debug_assert_eq!(x.len(), self.cols);
        debug_assert_eq!(y.len(), self.rows);
        let k = quant::kernels();
        let rows = self.rows;
        let cols = self.cols;
        match self.dtype {
            DType::F32 => {
                for r in 0..rows {
                    let w: &[f32] = unsafe {
                        std::slice::from_raw_parts(self.row_slice(r).as_ptr() as *const f32, cols)
                    };
                    y[r] = unsafe { (k.dot_f32)(x, w) };
                }
            }
            DType::F16 => {
                for r in 0..rows {
                    y[r] = unsafe { (k.dot_f16)(x, self.row_slice(r), cols) };
                }
            }
            DType::Q8_0 => {
                for r in 0..rows {
                    y[r] = unsafe { (k.dot_q8_0)(x, self.row_slice(r), cols) };
                }
            }
            DType::Q4_0 => {
                for r in 0..rows {
                    y[r] = unsafe { (k.dot_q4_0)(x, self.row_slice(r), cols) };
                }
            }
        }
    }

    /// バッチ行列積: X [t, cols] → Y [t, rows] (行優先レイアウト)。
    /// t == 1 のときは matvec に落とす。
    pub fn matmul(&self, x: &[f32], t: usize, y: &mut [f32]) {
        debug_assert_eq!(x.len(), t * self.cols);
        debug_assert_eq!(y.len(), t * self.rows);
        let cols = self.cols;
        let rows = self.rows;
        if t == 1 {
            self.matvec(&x[..cols], &mut y[..rows]);
            return;
        }
        let k = quant::kernels();
        // 重み行 r を 1 回読み、t 本のベクトルへ適用する (行データは L1 に載ったまま t 回使える)。
        match self.dtype {
            DType::F32 => {
                for r in 0..rows {
                    let w: &[f32] = unsafe {
                        std::slice::from_raw_parts(self.row_slice(r).as_ptr() as *const f32, cols)
                    };
                    for ti in 0..t {
                        y[ti * rows + r] = unsafe { (k.dot_f32)(&x[ti * cols..(ti + 1) * cols], w) };
                    }
                }
            }
            DType::F16 => {
                for r in 0..rows {
                    let rb = self.row_slice(r);
                    for ti in 0..t {
                        y[ti * rows + r] = unsafe { (k.dot_f16)(&x[ti * cols..(ti + 1) * cols], rb, cols) };
                    }
                }
            }
            DType::Q8_0 => {
                for r in 0..rows {
                    let rb = self.row_slice(r);
                    for ti in 0..t {
                        y[ti * rows + r] = unsafe { (k.dot_q8_0)(&x[ti * cols..(ti + 1) * cols], rb, cols) };
                    }
                }
            }
            DType::Q4_0 => {
                for r in 0..rows {
                    let rb = self.row_slice(r);
                    for ti in 0..t {
                        y[ti * rows + r] = unsafe { (k.dot_q4_0)(&x[ti * cols..(ti + 1) * cols], rb, cols) };
                    }
                }
            }
        }
    }
}
