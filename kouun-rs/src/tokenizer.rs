//! tokenizer.json (HuggingFace `tokenizers` 形式) ベースの軽量 Byte-level BPE。
//!
//! 依存クレートなしで動くよう、GPT-2 ByteLevel pre-tokenizer の正規表現
//!   `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
//! を手書きスキャナで再現し、BPE マージは rank テーブルで行う。

use serde_json::Value;
use std::collections::HashMap;

/// GPT-2 bytes_to_unicode マップを構築 (byte → unicode char)。
fn build_byte_to_unicode() -> [char; 256] {
    let mut bs: Vec<u32> = Vec::new();
    for b in 33u32..=126 {
        bs.push(b);
    }
    for b in 161u32..=172 {
        bs.push(b);
    }
    for b in 174u32..=255 {
        bs.push(b);
    }
    let mut cs = bs.clone();
    let mut n = 0u32;
    for b in 0u32..256 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut map = ['\0'; 256];
    for (b, c) in bs.iter().zip(cs.iter()) {
        if *b < 256 {
            map[*b as usize] = char::from_u32(*c).unwrap();
        }
    }
    map
}

#[derive(Clone)]
struct AddedToken {
    id: u32,
    content: String,
    special: bool,
}

pub struct Tokenizer {
    vocab: HashMap<String, u32>,
    id_to_token: Vec<String>,
    special: Vec<bool>,
    added: Vec<AddedToken>, // 長い順
    merge_map: HashMap<(u32, u32), (u32, u32)>, // (a,b) -> (rank, merged_id)
    byte_to_id: [u32; 256],
    unicode_to_byte: HashMap<char, u8>,
    pub unk_id: u32,
    pub bos_id: u32,
    pub eos_id: u32,
    pub pad_id: u32,
    pub vocab_size: usize,
}

#[inline]
fn is_l(c: char) -> bool {
    c.is_alphabetic()
}
#[inline]
fn is_n(c: char) -> bool {
    c.is_numeric()
}
#[inline]
fn is_s(c: char) -> bool {
    c.is_whitespace()
}
#[inline]
fn is_other(c: char) -> bool {
    !is_s(c) && !is_l(c) && !is_n(c)
}

fn contraction_len(chars: &[(usize, char)], i: usize) -> Option<usize> {
    if chars[i].1 != '\'' {
        return None;
    }
    let rest: Vec<char> = chars[i + 1..].iter().take(3).map(|x| x.1).collect();
    if rest.is_empty() {
        return None;
    }
    let two: String = rest.iter().take(2).collect();
    if two == "re" || two == "ve" || two == "ll" {
        return Some(3); // ' + 2 chars
    }
    match rest[0] {
        's' | 't' | 'm' | 'd' => Some(2),
        _ => None,
    }
}

impl Tokenizer {
    /// tokenizer.json の Value から構築。
    pub fn from_json(v: &Value, bos_id: u32, eos_id: u32, pad_id: u32, unk_id: u32) -> Result<Tokenizer, String> {
        let model = v.get("model").ok_or_else(|| "tokenizer: missing 'model'".to_string())?;
        let mtype = model.get("type").and_then(|x| x.as_str()).unwrap_or("BPE");
        if mtype != "BPE" {
            return Err(format!("tokenizer: unsupported model type {:?} (only BPE)", mtype));
        }
        let vocab_obj = model
            .get("vocab")
            .and_then(|x| x.as_object())
            .ok_or_else(|| "tokenizer: missing model.vocab".to_string())?;
        let mut vocab: HashMap<String, u32> = HashMap::with_capacity(vocab_obj.len() + 8);
        let mut max_id: usize = 0;
        for (k, v) in vocab_obj.iter() {
            let id = v.as_u64().ok_or_else(|| "tokenizer: bad vocab id".to_string())? as u32;
            max_id = max_id.max(id as usize);
            vocab.insert(k.clone(), id);
        }
        let mut added: Vec<AddedToken> = Vec::new();
        if let Some(arr) = v.get("added_tokens").and_then(|x| x.as_array()) {
            for a in arr {
                let id = a.get("id").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
                let content = a.get("content").and_then(|x| x.as_str()).unwrap_or("").to_string();
                let special = a.get("special").and_then(|x| x.as_bool()).unwrap_or(false);
                if content.is_empty() {
                    continue;
                }
                max_id = max_id.max(id as usize);
                added.push(AddedToken { id, content, special });
            }
        }
        let mut id_to_token = vec![String::new(); max_id + 1];
        for (k, &id) in vocab.iter() {
            id_to_token[id as usize] = k.clone();
        }
        for a in added.iter() {
            id_to_token[a.id as usize] = a.content.clone();
            vocab.entry(a.content.clone()).or_insert(a.id);
        }
        let mut special = vec![false; max_id + 1];
        for a in added.iter() {
            if a.special {
                special[a.id as usize] = true;
            }
        }
        let n_special = special.len();
        if n_special > 0 && (bos_id as usize) < n_special {
            special[bos_id as usize] = true;
        }
        if (eos_id as usize) < special.len() {
            special[eos_id as usize] = true;
        }
        if (pad_id as usize) < special.len() {
            special[pad_id as usize] = true;
        }
        if (unk_id as usize) < special.len() {
            special[unk_id as usize] = true;
        }

        // merges: [[a,b], ...] または ["a b", ...]
        let mut merge_map: HashMap<(u32, u32), (u32, u32)> = HashMap::new();
        if let Some(merges) = model.get("merges").and_then(|x| x.as_array()) {
            for (rank, mv) in merges.iter().enumerate() {
                let (a, b) = if let Some(pair) = mv.as_array() {
                    if pair.len() != 2 {
                        continue;
                    }
                    (
                        pair[0].as_str().unwrap_or("").to_string(),
                        pair[1].as_str().unwrap_or("").to_string(),
                    )
                } else if let Some(s) = mv.as_str() {
                    match s.split_once(' ') {
                        Some((a, b)) => (a.to_string(), b.to_string()),
                        None => continue,
                    }
                } else {
                    continue;
                };
                let (a_id, b_id) = match (vocab.get(&a), vocab.get(&b)) {
                    (Some(&x), Some(&y)) => (x, y),
                    _ => continue,
                };
                let merged = format!("{}{}", a, b);
                if let Some(&new_id) = vocab.get(&merged) {
                    merge_map.insert((a_id, b_id), (rank as u32, new_id));
                }
            }
        }

        let b2u = build_byte_to_unicode();
        let mut unicode_to_byte = HashMap::with_capacity(256);
        for b in 0..256 {
            unicode_to_byte.insert(b2u[b], b as u8);
        }
        let mut byte_to_id = [unk_id; 256];
        for b in 0..256 {
            let s: String = b2u[b].to_string();
            if let Some(&id) = vocab.get(&s) {
                byte_to_id[b] = id;
            }
        }

        added.sort_by(|x, y| y.content.chars().count().cmp(&x.content.chars().count()));

        let vocab_size = id_to_token.len();
        Ok(Tokenizer {
            vocab,
            id_to_token,
            special,
            added,
            merge_map,
            byte_to_id,
            unicode_to_byte,
            unk_id,
            bos_id,
            eos_id,
            pad_id,
            vocab_size,
        })
    }

    pub fn token_str(&self, id: u32) -> &str {
        self.id_to_token.get(id as usize).map(|s| s.as_str()).unwrap_or("")
    }

    pub fn is_special(&self, id: u32) -> bool {
        self.special.get(id as usize).copied().unwrap_or(false)
    }

    /// 生成許可マスク: 語彙内の ID のうち bos / pad / unk を除く (eos は許可)。
    pub fn allowed_mask(&self, vocab_size: usize) -> Vec<bool> {
        let mut mask = vec![false; vocab_size];
        for (id, tok) in self.id_to_token.iter().enumerate() {
            if tok.is_empty() || id >= vocab_size {
                continue;
            }
            let idu = id as u32;
            if idu == self.bos_id || idu == self.pad_id || idu == self.unk_id {
                continue;
            }
            mask[id] = true;
        }
        mask
    }

    /// BPE マージ 1 チャンク分 (すでに文字列チャンク)。
    fn bpe_chunk(&self, chunk: &str, out: &mut Vec<u32>) {
        let mut syms: Vec<u32> = Vec::with_capacity(chunk.len());
        for b in chunk.bytes() {
            syms.push(self.byte_to_id[b as usize]);
        }
        while syms.len() > 1 {
            let mut best_rank = u32::MAX;
            let mut best_pos = usize::MAX;
            let mut best_new = 0u32;
            for p in 0..syms.len() - 1 {
                if let Some(&(rank, new_id)) = self.merge_map.get(&(syms[p], syms[p + 1])) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_pos = p;
                        best_new = new_id;
                    }
                }
            }
            if best_pos == usize::MAX {
                break;
            }
            let a = syms[best_pos];
            let b = syms[best_pos + 1];
            let mut ns: Vec<u32> = Vec::with_capacity(syms.len());
            let mut p = 0;
            while p < syms.len() {
                if p + 1 < syms.len() && syms[p] == a && syms[p + 1] == b {
                    ns.push(best_new);
                    p += 2;
                } else {
                    ns.push(syms[p]);
                    p += 1;
                }
            }
            syms = ns;
        }
        out.extend_from_slice(&syms);
    }

    /// GPT-2 ByteLevel pre-tokenizer で 1 セグメントをチャンクに分割して BPE。
    fn encode_segment(&self, seg: &str, out: &mut Vec<u32>) {
        if seg.is_empty() {
            return;
        }
        let chars: Vec<(usize, char)> = seg.char_indices().collect();
        let n = chars.len();
        let byte_at = |ci: usize| -> usize {
            if ci < n {
                chars[ci].0
            } else {
                seg.len()
            }
        };
        let mut i = 0usize;
        while i < n {
            // 1. contraction
            if let Some(clen) = contraction_len(&chars, i) {
                let end = i + clen;
                self.bpe_chunk(&seg[byte_at(i)..byte_at(end)], out);
                i = end;
                continue;
            }
            // 2-4. optional single space + letters / numbers / other symbols
            let mut j = i;
            if chars[j].1 == ' ' && j + 1 < n {
                j += 1;
            }
            if j < n && is_l(chars[j].1) {
                let mut k = j;
                while k < n && is_l(chars[k].1) {
                    k += 1;
                }
                self.bpe_chunk(&seg[byte_at(i)..byte_at(k)], out);
                i = k;
                continue;
            }
            if j < n && is_n(chars[j].1) {
                let mut k = j;
                while k < n && is_n(chars[k].1) {
                    k += 1;
                }
                self.bpe_chunk(&seg[byte_at(i)..byte_at(k)], out);
                i = k;
                continue;
            }
            if j < n && is_other(chars[j].1) {
                let mut k = j;
                while k < n && is_other(chars[k].1) {
                    k += 1;
                }
                self.bpe_chunk(&seg[byte_at(i)..byte_at(k)], out);
                i = k;
                continue;
            }
            // 5. whitespace: \s+(?!\S) then \s+
            if is_s(chars[i].1) {
                let mut k = i;
                while k < n && is_s(chars[k].1) {
                    k += 1;
                }
                let run = k - i;
                if k == n {
                    self.bpe_chunk(&seg[byte_at(i)..byte_at(k)], out);
                    i = k;
                    continue;
                } else if run >= 2 {
                    let end = k - 1;
                    self.bpe_chunk(&seg[byte_at(i)..byte_at(end)], out);
                    i = end;
                    continue;
                } else {
                    self.bpe_chunk(&seg[byte_at(i)..byte_at(k)], out);
                    i = k;
                    continue;
                }
            }
            // fallback: 1 char
            self.bpe_chunk(&seg[byte_at(i)..byte_at(i + 1)], out);
            i += 1;
        }
    }

    /// エンコード (added special tokens はそのまま ID として扱う)。
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        if text.is_empty() {
            return out;
        }
        // added token を先に分割
        let bytes = text.as_bytes();
        let mut pos = 0usize;
        let mut seg_start = 0usize;
        while pos < text.len() {
            let rest = &text[pos..];
            let mut matched: Option<&AddedToken> = None;
            for a in self.added.iter() {
                if rest.starts_with(a.content.as_str()) {
                    matched = Some(a);
                    break;
                }
            }
            if let Some(a) = matched {
                if seg_start < pos {
                    self.encode_segment(&text[seg_start..pos], &mut out);
                }
                out.push(a.id);
                pos += a.content.len();
                seg_start = pos;
            } else {
                // 次の char へ (UTF-8 境界を守る)
                let ch_len = rest.chars().next().map(|c| c.len_utf8()).unwrap_or(1);
                pos += ch_len;
            }
        }
        let _ = bytes;
        if seg_start < text.len() {
            self.encode_segment(&text[seg_start..], &mut out);
        }
        out
    }

    /// トークン列 → バイト列 (byte-level デコード)。
    fn ids_to_bytes(&self, ids: &[u32], out: &mut Vec<u8>, skip_special_tokens: bool) {
        for &id in ids {
            let tok = match self.id_to_token.get(id as usize) {
                Some(t) if !t.is_empty() => t,
                _ => continue,
            };
            if self.is_special(id) {
                if !skip_special_tokens {
                    out.extend_from_slice(tok.as_bytes());
                }
                continue;
            }
            for ch in tok.chars() {
                if let Some(&b) = self.unicode_to_byte.get(&ch) {
                    out.push(b);
                } else {
                    let mut buf = [0u8; 4];
                    out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
        }
    }

    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> String {
        let mut bytes = Vec::new();
        self.ids_to_bytes(ids, &mut bytes, skip_special_tokens);
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// ストリーミング用: ids を追加でデコードし、確定した UTF-8 文字列だけを返す。
    /// 途中の不完全 UTF-8 バイト列は `pending` に残す。
    pub fn decode_incremental(&self, ids: &[u32], pending: &mut Vec<u8>) -> String {
        self.ids_to_bytes(ids, pending, false);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(pending) {
                Ok(s) => {
                    out.push_str(s);
                    pending.clear();
                    break;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    if valid > 0 {
                        let s = std::str::from_utf8(&pending[..valid]).unwrap();
                        out.push_str(s);
                        pending.drain(..valid);
                    } else {
                        break;
                    }
                    // 残りが不正バイトのみで、もう追加余地がない場合の無限ループ回避
                    if !pending.is_empty() {
                        match std::str::from_utf8(pending) {
                            Ok(_) => continue,
                            Err(e2) => {
                                if e2.error_len().is_some() {
                                    // 本当に不正なバイト列 → lossy に 1 文字進める
                                    let s = String::from_utf8_lossy(pending).into_owned();
                                    out.push_str(&s);
                                    pending.clear();
                                    break;
                                } else {
                                    break;
                                }
                            }
                        }
                    } else {
                        break;
                    }
                }
            }
        }
        out
    }

    /// `vocab` 内のトークン文字列を引く (デバッグ・テスト用)。
    pub fn contains_id(&self, id: u32) -> bool {
        self.id_to_token.get(id as usize).map(|s| !s.is_empty()).unwrap_or(false)
    }

    /// 文字列 → ID (存在しなければ None)。
    pub fn id_of(&self, token: &str) -> Option<u32> {
        self.vocab.get(token).copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_unicode_map_roundtrip() {
        let b2u = build_byte_to_unicode();
        let mut seen = std::collections::HashSet::new();
        for b in 0..256 {
            assert!(seen.insert(b2u[b]), "duplicate mapped char for byte {}", b);
        }
        assert_eq!(b2u[b'!' as usize], '!');
        assert_eq!(b2u[b' ' as usize], '\u{0120}'); // Ġ
        assert_eq!(b2u[10], '\u{010a}'); // Ċ
    }
}
