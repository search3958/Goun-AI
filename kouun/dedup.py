"""データ純化ユーティリティ (v5): 正規化ハッシュ・Shingle 近重複排除・壊れ文フィルタ。

``scripts/prepare_corpus.py`` と ``scripts/prepare_sft.py`` の ``--dedup`` (既定 on) から使う。

- 完全重複: NFKC 正規化 + 空白圧縮 + 小文字化したテキストの blake2b ハッシュ
- 近重複  : n-gram shingle (語/文字の列) の MinHash 署名 + LSH banding。
            候補バケットが一致した相手と MinHash Jaccard 推定値 >= threshold なら重複とみなす。
- ノイズ  : 短文・記号過多・同一文字の異常連続・制御文字混入などの壊れ文を弾く。
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

# 制御文字 (改行・タブ以外)
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WS_RE = re.compile(r"\s+")
# 語/文字トークン: ASCII 英数 / かな / カタカナ / 漢字
_TOKEN_RE = re.compile(r"[0-9A-Za-z]+|[ぁ-んァ-ヶー一-龯]")
# 意味のある文字 (英数・かな・カナ・漢字)
_MEANINGFUL_RE = re.compile(r"[0-9A-Za-zぁ-んァ-ヶー一-龯]")

# ---- v6: 対話のボイラープレート / コードヘッダ・ライセンス・マイグレーション・ノイズ ----
_AI_IDENTITY_RE = re.compile(
    r"(?:オープンアシスタントです|オープンアシスタントとして|Open ?Assistant|OpenAssistant|私はAI(?:アシスタント|言語モデル)?です|"
    r"AI(?:アシスタント|言語モデル)です|仮想アシスタントです|ChatGPTです|アシスタントAIです|"
    r"(?:^|[^A-Za-z])As an AI(?: language model)?|[^A-Za-z]I am an AI(?: language model)?|"
    r"[^A-Za-z]I'm an AI(?: language model)?|[^A-Za-z]AI language model)", re.I)
_APOLOGY_START_RE = re.compile(
    r"^(?:申し訳ありませんが|申し訳ございませんが|申し訳ありません|申し訳ございません|"
    r"すみませんが[、, ]*(?:私|I[^A-Za-z])|I'm sorry, but I (?:don't|cannot|can't|do not|have no|am unable)|"
    r"I am sorry, but I (?:don't|cannot|can't)|Sorry,? but I (?:cannot|can't))", re.I)
_BACKCHANNEL_START_RE = re.compile(r"^(?:確かに[！!。、]|Absolutely[!,]|Certainly[!,]|Of course[!,])")
_ANSWER_SPLIT_RE = re.compile("(?:## 回答|## Response)" + chr(10))
# ---- v6.1: 低情報量の定型先頭句 (「もちろんです。」「もちろん、」「はい、もちろんです」等) ----
# 回答本文が続く場合は定型句だけ外し、定型句だけで終わる回答は filler として除外する。
_ANSWER_HEAD_RE = re.compile(r"^(.*?(?:## 回答|## Response)" + chr(10) + r")(.*)$", re.S)
_FILLER_PREFIX_RE = re.compile(
    r"^(?:はい[、,。・\s]*)?もちろん(?:です|でございます|ですよ)?(?:[！!。、,・.\s]+|$)")
_FILLER_ONLY_RE = re.compile(
    r"^(?:はい[、,。・\s]*)?もちろん(?:です|でございます|ですよ)?[！!。、,・.\s]*$")

# コードの先頭ヘッダ / ライセンス / コーディング宣言 (行単位で除去)
_HSPACE = " " + chr(9)
_TABCLS = "[ " + chr(9) + "]*"
_CODE_LINE_NOISE_RE = re.compile(
    "^" + _TABCLS + "(?:#!.*|"
    "#" + _TABCLS + "[-][*][-]" + _TABCLS + "coding[:=].*|#.*(?:copyright|licen[sc]e|spdx-|all rights reserved|"
    "permission is hereby|merchantability|this file is part of|distributed under|"
    "see (?:the )?license|"
    "type: ignore).*|"
    "(?:/[*]|[*]|//).*(?:copyright|licen[sc]e|spdx-|all rights reserved).*)$", re.I)
_MIGRATION_MARKERS = (
    "django.db import migrations", "django.db.migrations", "class Migration(",
    "migrations.Migration", "migrations.CreateModel", "migrations.AddField",
    "migrations.AlterField", "migrations.DeleteModel",
)


def dialogue_noise_reason(text: str):
    """v6: 対話・SFT テキストのボイラープレート判定。ノイズなら理由文字列、正常なら None。

    - ``ai_identity`` : 「オープンアシスタントです」「OpenAssistant」「As an AI language model」等の他 AI 自己紹介
    - ``over_apology``: 回答冒頭の過剰謝罪（「申し訳ありませんが」「I'm sorry, but I don't have」等） / 連発
    - ``backchannel`` : 「確かに！」「Absolutely!」など翻訳相槌だけの冒頭
    - ``filler`` (v6.1) : 「もちろんです。」「もちろん、」「はい、もちろんです」など低情報量の定型句だけの回答
    回答部分（``## 回答`` / ``## Response`` の後）があればそこだけ、なければ全体を見る。
    """
    if not isinstance(text, str) or not text.strip():
        return None
    parts = _ANSWER_SPLIT_RE.split(text)
    ans = parts[-1].strip() if len(parts) > 1 else text.strip()
    if not ans:
        return None
    if _AI_IDENTITY_RE.search(ans) or (len(parts) > 1 and _AI_IDENTITY_RE.search(parts[0])):
        return "ai_identity"
    if _APOLOGY_START_RE.match(ans):
        return "over_apology"
    if ans.count("申し訳") > 2 or len(re.findall(r"I'?m sorry|I am sorry", ans, flags=re.I)) > 1:
        return "over_apology"
    if _BACKCHANNEL_START_RE.match(ans):
        return "backchannel"
    if _FILLER_ONLY_RE.match(ans):
        return "filler"
    return None


def is_filler_only_answer(text: str) -> bool:
    """v6.1: 回答部分が「もちろんです。」等の定型句だけ (低情報量) かどうか。

    構造化テキスト (``## 回答`` / ``## Response``) は回答部分だけを見る。
    """
    if not isinstance(text, str) or not text.strip():
        return False
    parts = _ANSWER_SPLIT_RE.split(text)
    ans = parts[-1].strip() if len(parts) > 1 else text.strip()
    return bool(ans) and _FILLER_ONLY_RE.match(ans) is not None


def strip_filler_prefix(text: str) -> str:
    """v6.1: 回答冒頭の低情報量な定型句 (「もちろんです。」「もちろん、」等) を取り除く。

    回答本文が続く場合だけ定型句を外して本文を残す
    (``## 回答\\nもちろんです。東京です。`` → ``## 回答\\n東京です。``)。
    定型句だけで終わる回答・回答ヘッダの無い生テキストには触らない。
    """
    if not isinstance(text, str) or not text:
        return text
    m = _ANSWER_HEAD_RE.match(text)
    if m is None:
        return text
    head, ans = m.group(1), m.group(2)
    stripped = ans.lstrip()
    fm = _FILLER_PREFIX_RE.match(stripped)
    if fm is None:
        return text
    rest = stripped[fm.end():].lstrip()
    if not rest:
        return text
    return head + rest


def is_code_migration_noise(text: str) -> bool:
    """django の migrations ファイルなどノイズ性の高いマイグレーションコードか。"""
    s = str(text or "")
    return any(m in s for m in _MIGRATION_MARKERS)


def clean_code_text(text: str, drop_migrations: bool = True) -> str:
    """v6: コードデータの生ヘッダ・ライセンス・コーディング宣言行を除去する。

    マイグレーションファイル (``drop_migrations=True``) は全体を "" として弾く。
    """
    if not isinstance(text, str):
        return ""
    if drop_migrations and is_code_migration_noise(text):
        return ""
    kept = [ln.rstrip() for ln in text.splitlines() if not _CODE_LINE_NOISE_RE.match(ln.rstrip())]
    return "\n".join(kept).strip()


# MinHash の決定的なハッシュ混ぜ (固定 salt)
_SALT_A = (
    0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB, 0xD6E8FEB86659FD93,
    0xA0761D6478BD642F, 0xE7037ED1A0B428DB, 0x8EBC6AF09C88C6E3, 0x589965CC75374CC3,
    0x1D8E4E27C47D124F, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9, 0x85EBCA77C2B2AE63,
    0x27D4EB2F165667C5, 0x9E3779B185EBCA87, 0xC2B2AE3D27D4EB4F, 0xFF51AFD7ED558CCD,
)
_MASK64 = (1 << 64) - 1


def normalize_text(text: str, lowercase: bool = True) -> str:
    """比較用の正規化: NFKC → 制御文字除去 → 空白圧縮 → (任意で) 小文字化。"""
    t = unicodedata.normalize("NFKC", str(text or ""))
    t = _CTRL_RE.sub(" ", t)
    t = _WS_RE.sub(" ", t).strip()
    if lowercase:
        t = t.lower()
    return t


def exact_text_hash(text: str) -> str:
    """正規化テキストの完全重複ハッシュ (16 バイト blake2b の hex)。"""
    n = normalize_text(text)
    return hashlib.blake2b(n.encode("utf-8"), digest_size=16).hexdigest()


def shingle_hashes(text: str, n: int = 5) -> Tuple[int, ...]:
    """テキストの n-gram shingle (64-bit ハッシュ) 列。短い文は 1 つの塊として扱う。"""
    tokens = _TOKEN_RE.findall(normalize_text(text, lowercase=False))
    if len(tokens) >= n:
        pieces = [" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
    elif tokens:
        pieces = [" ".join(tokens)]
    else:
        norm = normalize_text(text)
        pieces = [norm] if norm else []
    out = []
    for p in pieces:
        out.append(int.from_bytes(hashlib.blake2b(p.encode("utf-8"), digest_size=8).digest(), "little"))
    return tuple(out)


def minhash_signature(text: str, n: int = 5, num_hashes: int = 16) -> Tuple[int, ...]:
    """n-gram shingle の MinHash 署名 (長さ num_hashes, 各 63-bit)。"""
    sh = shingle_hashes(text, n=n)
    if not sh:
        return tuple(0 for _ in range(num_hashes))
    mins = [None] * num_hashes
    k = min(num_hashes, len(_SALT_A))
    for h in sh:
        for j in range(k):
            x = (h ^ _SALT_A[j]) & _MASK64
            x = (x * 0x9E3779B97F4A7C15 + _SALT_A[(j + 3) % len(_SALT_A)]) & _MASK64
            v = x >> 1
            cur = mins[j]
            if cur is None or v < cur:
                mins[j] = v
    for j in range(k, num_hashes):
        # salt が足りない場合のフォールバック (通常は k == num_hashes)
        base = mins[j % k]
        mins[j] = (base ^ _SALT_A[j % len(_SALT_A)]) & _MASK64 >> 1
    return tuple(int(m) for m in mins)


def signature_similarity(a: Tuple[int, ...], b: Tuple[int, ...]) -> float:
    """MinHash 署名の一致割合 (= Jaccard 推定値)。"""
    if not a or len(a) != len(b):
        return 0.0
    same = sum(1 for x, y in zip(a, b) if x == y)
    return same / float(len(a))


def is_noisy_text(text: str, min_chars: int = 16, max_symbol_ratio: float = 0.7,
                  max_char_repeat: int = 24, min_meanful_ratio: float = 0.3) -> bool:
    """短文・記号過多・同文字の異常連続など「壊れ文」なら True。"""
    if text is None:
        return True
    s = str(text).strip()
    if len(s) < int(min_chars):
        return True
    # 制御文字の混入が多い
    ctrl = len(_CTRL_RE.findall(s))
    if ctrl > max(2, len(s) * 0.02):
        return True
    meaningful = len(_MEANINGFUL_RE.findall(s))
    if meaningful == 0:
        return True
    if meaningful / max(1, len(s)) < float(min_meanful_ratio):
        return True
    # 記号 (空白・改行以外) の割合が高すぎる
    non_ws = [c for c in s if not c.isspace()]
    if non_ws:
        sym = sum(1 for c in non_ws if not _MEANINGFUL_RE.match(c))
        if sym / len(non_ws) > float(max_symbol_ratio):
            return True
    # 同一文字の異常連続 (ああああ… / ............ / --------)
    run = 1
    prev = ""
    for c in s:
        if c == prev:
            run += 1
            if run >= int(max_char_repeat):
                return True
        else:
            run = 1
            prev = c
    return False


@dataclass
class DedupStats:
    seen: int = 0
    kept: int = 0
    short_or_noise: int = 0
    exact_duplicates: int = 0
    near_duplicates: int = 0

    def as_dict(self) -> Dict[str, int]:
        return {
            "seen": self.seen, "kept": self.kept,
            "short_or_noise": self.short_or_noise,
            "exact_duplicates": self.exact_duplicates,
            "near_duplicates": self.near_duplicates,
            "skipped_total": self.short_or_noise + self.exact_duplicates + self.near_duplicates,
        }


class NearDuplicateFilter:
    """完全重複 + MinHash LSH 近重複 + 壊れ文をまとめて判定するストリーム向けフィルタ。

    ``accept(text) -> (keep: bool, reason: str)``。
    reason は ``"ok" | "noise" | "exact" | "near"``。
    """

    def __init__(self, enabled: bool = True, near_dup: bool = True, min_chars: int = 16,
                 shingle_n: int = 5, num_hashes: int = 16, bands: int = 8,
                 threshold: float = 0.8, max_exact: int = 2_000_000,
                 max_buckets: int = 4_000_000, filter_ai_boilerplate: bool = True):
        self.enabled = bool(enabled)
        self.filter_ai_boilerplate = bool(filter_ai_boilerplate)
        self.near_dup = bool(near_dup) and self.enabled
        self.min_chars = int(min_chars)
        self.shingle_n = int(shingle_n)
        self.num_hashes = int(num_hashes)
        self.bands = max(1, int(bands))
        if self.num_hashes % self.bands != 0:
            # 端数が出ないよう bands を割り切れる数に丸める
            self.bands = max(1, min(self.bands, self.num_hashes))
            while self.num_hashes % self.bands != 0 and self.bands > 1:
                self.bands -= 1
        self.rows = self.num_hashes // self.bands
        self.threshold = float(threshold)
        self.max_exact = int(max_exact)
        self.max_buckets = int(max_buckets)
        self.exact: set = set()
        self.buckets: Dict[Tuple[int, int], int] = {}   # (band, band_hash) -> entry id
        self.entries: Dict[int, Tuple[int, ...]] = {}   # id -> signature
        self._next_id = 0
        self.stats = DedupStats()

    def _band_keys(self, sig: Tuple[int, ...]):
        for b in range(self.bands):
            chunk = sig[b * self.rows:(b + 1) * self.rows]
            h = hash(chunk) & 0xFFFFFFFFFFFFFFFF
            yield (b, h)

    def check(self, text: str) -> str:
        """判定だけ行う (追加はしない)。reason を返す。"""
        if not self.enabled:
            return "ok"
        if is_noisy_text(text, min_chars=self.min_chars):
            return "noise"
        if self.filter_ai_boilerplate and dialogue_noise_reason(text) is not None:
            return "noise"
        h = exact_text_hash(text)
        if h in self.exact:
            return "exact"
        if not self.near_dup:
            return "ok"
        sig = minhash_signature(text, n=self.shingle_n, num_hashes=self.num_hashes)
        for key in self._band_keys(sig):
            eid = self.buckets.get(key)
            if eid is not None:
                cand = self.entries.get(eid)
                if cand is not None and signature_similarity(sig, cand) >= self.threshold:
                    return "near"
        return "ok"

    def add(self, text: str) -> None:
        """重複/ノイズでないと判定済みのテキストをフィルタへ登録する。"""
        if not self.enabled:
            return
        h = exact_text_hash(text)
        if len(self.exact) < self.max_exact:
            self.exact.add(h)
        if not self.near_dup:
            return
        sig = minhash_signature(text, n=self.shingle_n, num_hashes=self.num_hashes)
        eid = self._next_id
        self._next_id += 1
        if len(self.entries) < self.max_buckets:
            self.entries[eid] = sig
            for key in self._band_keys(sig):
                if len(self.buckets) < self.max_buckets:
                    self.buckets.setdefault(key, eid)

    def accept(self, text: str) -> Tuple[bool, str]:
        """判定して、残すなら登録する。戻り値: (keep, reason)。"""
        if not self.enabled:
            self.stats.seen += 1
            self.stats.kept += 1
            return True, "ok"
        self.stats.seen += 1
        reason = self.check(text)
        if reason == "noise":
            self.stats.short_or_noise += 1
            return False, reason
        if reason == "exact":
            self.stats.exact_duplicates += 1
            return False, reason
        if reason == "near":
            self.stats.near_duplicates += 1
            return False, reason
        self.add(text)
        self.stats.kept += 1
        return True, "ok"


# ---------------------------------------------------------------------------
# v7: 徹底掃除 (超長文カット / 記号羅列 / 文字化け / 反復行 / 過剰な文語比率)
# ---------------------------------------------------------------------------
#: 文字化けの典型パターン (U+FFFD / Latin-1→UTF-8 化け / Shift_JIS 化けの断片)
_V7_MOJIBAKE_RE = re.compile(r"\ufffd|Ã[\x80-\xbf]|Â[\x80-\xbf]|ðŸ|â€|ã[\x80-\xbf]|ï»¿")
#: 硬すぎる文語・古語の目印 (現代語と衝突しにくいものだけ。なり/よし 等は除外)
_V7_CLASSICAL_MARKERS = (
    "てふ", "けり", "べし", "ごとし", "すなはち", "ゐ", "ゑ", "候ふ", "まうす",
    "御座候", "しかるに", "されども", "きこゆ", "をり", "あはれ", "いとをかし",
)
_V7_JP_CHAR_RE = re.compile(r"[ぁ-んァ-ヶー一-龯]")


@dataclass
class V7CleanInfo:
    dropped: bool = False
    reason: Optional[str] = None
    cut_long: bool = False
    noise_lines: int = 0
    repeat_lines: int = 0
    mojibake: bool = False
    classical: bool = False
    symbol_spam: bool = False
    orig_chars: int = 0
    chars: int = 0

    def as_dict(self) -> Dict[str, object]:
        return {
            "dropped": self.dropped, "reason": self.reason, "cut_long": self.cut_long,
            "noise_lines": self.noise_lines, "repeat_lines": self.repeat_lines,
            "mojibake": self.mojibake, "classical": self.classical,
            "symbol_spam": self.symbol_spam,
            "orig_chars": self.orig_chars, "chars": self.chars,
        }


def mojibake_ratio(text: str) -> float:
    """文字化け (U+FFFD / 典型化けパターン) のおおよその割合 (0〜1)。"""
    if not text:
        return 0.0
    hits = len(_V7_MOJIBAKE_RE.findall(text))
    return hits / float(max(1, len(text)))


def is_mojibake_text(text: str, max_ratio: float = 0.01, max_replacement: int = 2) -> bool:
    """文字化け文書か。U+FFFD が複数、または化けパターンの比率が高いなら True。"""
    if not text:
        return False
    if text.count("\ufffd") >= int(max_replacement) and mojibake_ratio(text) >= 0.005:
        return True
    return mojibake_ratio(text) > float(max_ratio)


def is_symbol_spam_line(line: str, max_symbol_ratio: float = 0.75, min_len: int = 6,
                        max_char_run: int = 8) -> bool:
    """記号だけの行・記号羅列の行・同じ記号の異常連続を含む行なら True。"""
    s = str(line or "").strip()
    if not s:
        return False
    non_ws = [c for c in s if not c.isspace()]
    if not non_ws:
        return True
    meaningful = sum(1 for c in non_ws if _MEANINGFUL_RE.match(c))
    if len(non_ws) >= int(min_len) and meaningful / float(len(non_ws)) < (1.0 - float(max_symbol_ratio)):
        return True
    # 区切り線・装飾線 (----, ====, ……, ※※※※ 等)
    if meaningful == 0 and len(non_ws) >= 3:
        return True
    run = 1
    prev = ""
    for c in non_ws:
        if c == prev:
            run += 1
            if run >= int(max_char_run) and not _MEANINGFUL_RE.match(c):
                return True
        else:
            run = 1
            prev = c
    return False


def classical_japanese_ratio(text: str) -> float:
    """文語・古語の目印が日本語文字あたりどれくらい現れるか (0〜1 目安)。"""
    if not text:
        return 0.0
    hits = sum(text.count(m) * len(m) for m in _V7_CLASSICAL_MARKERS)
    if hits == 0:
        return 0.0
    jp = len(_V7_JP_CHAR_RE.findall(text))
    return hits / float(max(1, jp))


def is_classical_heavy(text: str, max_ratio: float = 0.03) -> bool:
    """硬すぎる文語・古語の比率が高いなら True (現代日本語の学習を邪魔しないよう抑制)。"""
    return classical_japanese_ratio(text) > float(max_ratio)


def dedupe_repeated_lines(lines, max_line_repeats: int = 2) -> Tuple[list, int, float]:
    """同一行の繰り返しを max_line_repeats 回までに抑える。

    戻り値: (kept_lines, dropped_count, unique_ratio)
      unique_ratio は元の非空行に対する「ユニーク行数 / 非空行数」(重複の多さを見る)。
    """
    kept = []
    counts: Dict[str, int] = {}
    orig_counts: Dict[str, int] = {}
    dropped = 0
    non_empty = 0
    for ln in lines:
        key = normalize_text(ln, lowercase=True)
        if not key:
            # 空行は 1 回だけ残す
            if kept and kept[-1] == "":
                continue
            kept.append("")
            continue
        non_empty += 1
        orig_counts[key] = orig_counts.get(key, 0) + 1
        c = counts.get(key, 0)
        if c >= int(max_line_repeats):
            dropped += 1
            continue
        counts[key] = c + 1
        kept.append(ln.rstrip())
    unique_ratio = (len(orig_counts) / float(max(1, non_empty))) if non_empty else 1.0
    return kept, dropped, unique_ratio


def v7_clean_document(text: str, *, max_chars: int = 12000, min_chars: int = 0,
                      max_line_repeats: int = 2, max_symbol_ratio: float = 0.72,
                      drop_mojibake: bool = True, drop_classical: bool = True,
                      classical_ratio_thr: float = 0.03,
                      repeated_doc_min_lines: int = 6,
                      repeated_doc_unique_ratio: float = 0.5) -> Tuple[str, V7CleanInfo]:
    """v7 徹底掃除の 1 文書処理。戻り値: (cleaned_text, V7CleanInfo)。

    - 超長文カット (max_chars。改行/文末の近くで切る)
    - 記号羅列・文字化けの行を除去
    - 反復行の除去 (同一行は max_line_repeats 回まで) / 反復だらけの文書は破棄
    - 文字化け文書・硬すぎる文語比率の文書は破棄
    - 記号過多の文書は破棄
    破棄時は cleaned_text == ""。
    """
    info = V7CleanInfo()
    if not isinstance(text, str) or not text.strip():
        info.dropped = True
        info.reason = "empty"
        return "", info
    info.orig_chars = len(text)
    t = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if drop_mojibake and is_mojibake_text(t):
        info.dropped = True
        info.reason = "mojibake"
        info.mojibake = True
        return "", info
    if drop_classical and is_classical_heavy(t, classical_ratio_thr):
        info.dropped = True
        info.reason = "classical"
        info.classical = True
        return "", info
    # ---- 超長文カット ----
    if max_chars and len(t) > int(max_chars):
        limit = int(max_chars)
        window = t[max(int(limit * 0.8), 0):limit]
        cut_at = max(window.rfind("\n"), window.rfind("。"), window.rfind(". "), window.rfind("！"), window.rfind("？"))
        if cut_at >= 0:
            cut_pos = max(int(limit * 0.8), 0) + cut_at + 1
        else:
            cut_pos = limit
        t = t[:cut_pos].rstrip()
        info.cut_long = True
    # ---- 行単位の掃除 ----
    raw_lines = t.split("\n")
    kept = []
    for ln in raw_lines:
        if not ln.strip():
            kept.append("")
            continue
        if is_symbol_spam_line(ln, max_symbol_ratio=max_symbol_ratio):
            info.noise_lines += 1
            continue
        if drop_mojibake and is_mojibake_text(ln, max_ratio=0.05, max_replacement=1):
            info.noise_lines += 1
            info.mojibake = True
            continue
        kept.append(ln.rstrip())
    orig_non_empty = sum(1 for ln in kept if ln.strip())
    deduped, dropped_repeats, unique_ratio = dedupe_repeated_lines(kept, max_line_repeats=max_line_repeats)
    info.repeat_lines = int(dropped_repeats)
    if (orig_non_empty >= int(repeated_doc_min_lines)
            and unique_ratio < float(repeated_doc_unique_ratio)):
        info.dropped = True
        info.reason = "repeated_lines"
        return "", info
    cleaned = "\n".join(deduped).strip()
    # 空行の連続を 2 つまでに圧縮
    while "\n\n\n" in cleaned:
        cleaned = cleaned.replace("\n\n\n", "\n\n")
    if not cleaned or (min_chars and len(cleaned) < int(min_chars)):
        info.dropped = True
        info.reason = "too_short"
        return "", info
    non_ws = [c for c in cleaned if not c.isspace()]
    meaningful = sum(1 for c in non_ws if _MEANINGFUL_RE.match(c))
    if non_ws and meaningful / float(len(non_ws)) < (1.0 - float(max_symbol_ratio)):
        info.dropped = True
        info.reason = "symbol_spam"
        info.symbol_spam = True
        return "", info
    info.chars = len(cleaned)
    return cleaned, info
