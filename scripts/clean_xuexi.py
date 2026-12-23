#!/usr/bin/env python3
"""xuexi-data-1 クリーニングスクリプト（学習用 JSONL を作る）。

入力ディレクトリ（例: /kaggle/input/datasets/zaicianri/xuexi-data-1 や
~/Downloads/xuexi-data-1）から:

  1. Gemini.txt 以外の .md / .txt 文書 → そのまま UTF-8 文書として収録
     レコード: {"text": ..., "source": "xuexi_docs:<filename>"}
  2. Gemini.txt（Google「Gemini アプリ アクティビティ」のテキスト書き出し）→ 解析して
     - 「このアクティビティが記録されている理由…」以降のフッター定型文と
       「サービス:...詳細: https://gemini.google.com/app/...」を削除
     - HTML エンティティ (&lt; &gt; &amp; &emsp; &quot; ...) を html.unescape で復元
     - 個人情報マスキング: 電話番号らしいパターン → [PHONE], メール → [EMAIL]
     - 送信メッセージ（質問＋回答）は学習フォーマット「## 指示 … ## 回答 …」に整形
     - 短すぎる・壊れたレコードは除外

出力: data/xuexi_clean.jsonl（1 行 1 JSON: {"text": ..., "source": ...}）と
      <output の拡張子を .stats.json にした統計ファイル。

⚠️ 入力データには個人情報が含まれるため、出力 JSONL / 統計は絶対に GitHub にコミットしないこと
   （.gitignore に data/ が入っています）。

使い方:
  python scripts/clean_xuexi.py --input /kaggle/input/datasets/zaicianri/xuexi-data-1 \\
      --output data/xuexi_clean.jsonl
  python scripts/clean_xuexi.py --input ~/Downloads/xuexi-data-1 --min-chars 20 --max-records 1000
"""
from __future__ import annotations

import argparse
import html
import json
import os
import re
import sys
import time
from typing import Dict, Iterator, List, Optional, Tuple

# ---------------------------------------------------------------------------
# 謝罪・定型応答フィルタ (--drop-apology)
# ---------------------------------------------------------------------------
# Gemini.txt には「大変失礼いたしました。ご指摘の通り…」のような謝罪・定型の前置きが
# 大量に含まれ、学習後に hi などの挨拶へそのまま regurgitate される原因になっていた。
APOLOGY_PREFIXES = (
    "大変失礼いたしました",
    "失礼いたしました",
    "申し訳ございませんでした",
    "申し訳ございません",
    "申し訳ありませんでした",
    "申し訳ありません",
    "誠に申し訳",
    "ご指摘の通り",
    "ご指摘ありがとうございます",
    "ご指摘いただき",
    "おっしゃる通り",
    "恐れ入ります",
    "恐縮ではございますが",
    "恐縮ですが",
)
_APOLOGY_LEADING_CHARS = " \t\r\n\u3000「『\"'“”‘’【】[]（）()<>《》>*_-・●○■□◆◇、。,:：;；!！?？0123456789.）)】"
_APOLOGY_INTERJECTIONS = ("はい", "いいえ", "ええ", "そうですね", "その通り", "了解しました")


def is_apology_response(text: str) -> bool:
    """応答の先頭が謝罪・定型の前置き（「大変失礼いたしました」「申し訳ございません」
    「ご指摘の通り」等）で始まるか。先頭の Markdown 記号や軽い相槌の直後も見る。"""
    if not text:
        return False
    head = text.lstrip(_APOLOGY_LEADING_CHARS)
    if not head:
        return False
    if any(head.startswith(p) for p in APOLOGY_PREFIXES):
        return True
    for lead in _APOLOGY_INTERJECTIONS:
        if head.startswith(lead):
            rest = head[len(lead):].lstrip(_APOLOGY_LEADING_CHARS)
            if any(rest.startswith(p) for p in APOLOGY_PREFIXES):
                return True
    return False


# ---------------------------------------------------------------------------
# Python / コード偏りフィルタ (--drop-code-heavy)
# ---------------------------------------------------------------------------
# xuexi-data-1 には Python コードの質問・回答が大量に含まれ、`## 指示` が全部 Python に
# なる偏り（「What is Python?」→ import numpy ...）の原因になっていた。
# コードブロックや import / def / <!DOCTYPE 等が支配的なターンを除外する。
CODE_LINE_RE = re.compile(
    r"^(?:\s*(?:import\s+[\w.]+|from\s+[\w.]+\s+import\s+|def\s+\w+\s*\(|class\s+\w+\s*[\(:]|"
    r"async\s+def\s+|return\b|yield\b|elif\b|else\s*:|try\s*:|except\b|finally\s*:|"
    r"with\s+.*:\s*$|for\s+.*:\s*$|while\s+.*:\s*$|if\s+.*:\s*$|"
    r"print\s*\(|#include\b|using\s+namespace\b|public\s+(?:static\s+)?\w|"
    r"function\s+\w+\s*\(|const\s+\w+\s*=|let\s+\w+\s*=|var\s+\w+\s*=|"
    r"console\.log\s*\(|<!DOCTYPE\b|<html\b|</?[a-zA-Z][^>]*>|"
    r"SELECT\b|INSERT\s+INTO\b|CREATE\s+TABLE\b|"
    r"(?:npm|pip|pip3|conda|python|python3|bash|git|cd|sudo|apt|brew|curl|wget)\s+\S+))"
)
CODE_HEAD_RE = re.compile(
    r"^(?:<!DOCTYPE\b|<html\b|<\?php|#include\b|import\s+[\w.]+|from\s+[\w.]+\s+import\s+|"
    r"def\s+\w+\s*\(|class\s+\w+\s*[\(:]|```)",
    re.IGNORECASE,
)
_ANSWER_MARKERS = ("## 回答\n", "## Response\n")


def _code_line_is_code(line: str) -> bool:
    s = line.strip()
    if not s:
        return False
    if CODE_LINE_RE.match(line):
        return True
    if s.endswith((";", "{", "}")) and len(s) <= 160:
        return True
    return False


def is_code_heavy(text: str) -> bool:
    """コードブロック・import/def/HTML 等がテキストの支配的なターンか。

    - ``` フェンス内の文字が全体の 25% 以上 → True
    - 先頭が <!DOCTYPE / <html / import / def / class / ``` 等 → True
    - コード行 (import/def/return/print(...)/終端 ; { } など) の割合が 45% 以上
      (ただしコード行が 3 行以上) または 35% 以上かつ 6 行以上 → True
    """
    if not text:
        return False
    t = text.strip()
    if not t:
        return False
    # QA 形式なら回答部分も見る
    candidate = t
    for marker in _ANSWER_MARKERS:
        idx = t.find(marker)
        if idx != -1:
            ans = t[idx + len(marker):].strip()
            if ans and is_code_heavy(ans):
                return True
            candidate = ans or t
            break
    # ``` フェンス比率
    if "```" in candidate:
        blocks = re.findall(r"```.*?```", candidate, flags=re.DOTALL)
        fenced = sum(len(b) for b in blocks)
        if fenced >= 0.25 * max(1, len(candidate)):
            return True
    if CODE_HEAD_RE.match(candidate.lstrip()):
        return True
    lines = [ln for ln in candidate.splitlines() if ln.strip()]
    if not lines:
        return False
    code_lines = sum(1 for ln in lines if _code_line_is_code(ln))
    ratio = code_lines / len(lines)
    if code_lines >= 3 and ratio >= 0.45:
        return True
    if code_lines >= 6 and ratio >= 0.35:
        return True
    return False


# ---------------------------------------------------------------------------
# 個人情報マスキング
# ---------------------------------------------------------------------------
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)+")
PHONE_PATTERNS = [
    # +81 90 1234 5678 / +819012345678 / +81-3-1234-5678
    re.compile(r"(?<![\d])\+81[\s\-]?\(?\d{1,4}\)?[\s\-]?\d{1,4}[\s\-]?\d{3,4}(?!\d)"),
    # 090-1234-5678 / 03-1234-5678 / 0120-123-456 / (03) 1234-5678
    re.compile(r"(?<!\d)\(?0\d{1,4}\)?[\s\-]\d{1,4}[\s\-]\d{3,4}(?!\d)"),
    # 11 桁携帯 (09012345678 / 080-... のハイフンなし)
    re.compile(r"(?<!\d)0[789]0[\s\-]?\d{4}[\s\-]?\d{4}(?!\d)"),
    # 10〜11 桁の 0 始まり数字列 (固定電話・フリーダイヤル等のハイフンなし)
    re.compile(r"(?<!\d)0\d{9,10}(?!\d)"),
]


def mask_pii(text: str) -> Tuple[str, int, int]:
    """電話番号らしいパターンを [PHONE]、メールを [EMAIL] に置換する。

    戻り値: (置換後テキスト, 電話の置換数, メールの置換数)
    """
    n_email = len(EMAIL_RE.findall(text))
    if n_email:
        text = EMAIL_RE.sub("[EMAIL]", text)
    n_phone = 0
    for rx in PHONE_PATTERNS:
        text, k = rx.subn("[PHONE]", text)
        n_phone += k
    return text, n_phone, n_email


# ---------------------------------------------------------------------------
# Gemini.txt パーサ
# ---------------------------------------------------------------------------
FOOTER_END = "こうした設定はこちらで管理できます。"
FOOTER_START = "サービス:&emsp;"
ACTIVITY_HEADER = "Gemini アプリ"
DATE_RE = re.compile(r"\d{4}/\d{2}/\d{2} \d{1,2}:\d{2}:\d{2} JST")
MSG_PREFIX = "Gemini アプリ送信したメッセージ:"
BRANCH_MARKER = "\u00a0に分岐しました"
CANVAS_MARKER = "というタイトルの Gemini Canvas を作成しました"


FOOTER_REASON = "このアクティビティが記録されている理由"


def _strip_footer(chunk: str) -> str:
    """1 レコード分のチャンクからフッター定型文（サービス:… / このアクティビティ… 以降）を落とす。"""
    cut = len(chunk)
    for marker in (FOOTER_START, FOOTER_REASON):
        idx = chunk.rfind(marker)
        if idx != -1 and idx < cut:
            cut = idx
    return chunk[:cut]


def _strip_leading_space(text: str) -> str:
    return text.lstrip("\u00a0\xa0 \t\r\n")


def _split_date(text: str) -> Tuple[str, str, str]:
    """最初の「YYYY/MM/DD H:MM:SS JST」で (前, 日時, 後) に分ける。"""
    m = DATE_RE.search(text)
    if not m:
        return text, "", ""
    return text[: m.start()], m.group(0), text[m.end():]


def _clean_field(text: str) -> str:
    """フィールド用の軽い整形（前後空白除去・行末空白除去）。"""
    text = html.unescape(text)
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in text.split("\n")]
    return "\n".join(lines).strip()


def parse_gemini_text(raw: str, drop_apology: bool = False, drop_code_heavy: bool = False) -> Tuple[List[dict], Dict[str, int]]:
    """Gemini.txt の中身をレコード列に変換する。

    drop_apology=True のとき、回答（または本文）の先頭が「大変失礼いたしました」
    「申し訳ございません」「ご指摘の通り」等の謝罪・定型応答で始まるレコードを除外する。
    drop_code_heavy=True のとき、コードブロック / import / def / <!DOCTYPE 等が
    支配的なレコードを除外する。

    戻り値: (records, stats)
      records の各要素は {"text": ..., "source": "xuexi_gemini:<kind>"}
    """
    stats: Dict[str, int] = {
        "gemini_records_total": 0,
        "gemini_messages": 0,
        "gemini_branches": 0,
        "gemini_canvas": 0,
        "gemini_other": 0,
        "gemini_kept": 0,
        "gemini_dropped_short": 0,
        "gemini_dropped_no_date": 0,
        "gemini_dropped_empty": 0,
        "gemini_dropped_apology": 0,
        "gemini_dropped_code": 0,
        "gemini_masked_records": 0,
        "gemini_phone_masks": 0,
        "gemini_email_masks": 0,
    }
    records: List[dict] = []

    chunks = raw.split(FOOTER_END)
    # 最後の要素は通常空文字（末尾フッターの後）。中身があれば壊れた末尾なので無視。
    for chunk in chunks:
        body = _strip_footer(chunk)
        if not body.strip():
            continue
        stats["gemini_records_total"] += 1

        kind = "other"
        question = ""
        answer = ""
        plain = ""

        if body.startswith(MSG_PREFIX):
            kind = "message"
            content = _strip_leading_space(body[len(MSG_PREFIX):])
            q_raw, date, a_raw = _split_date(content)
            if not date:
                stats["gemini_dropped_no_date"] += 1
                continue
            question = _clean_field(q_raw)
            answer = _clean_field(a_raw)
            stats["gemini_messages"] += 1
        elif body.startswith(ACTIVITY_HEADER) and BRANCH_MARKER in body:
            # 「Gemini アプリ<質問> に分岐しました添付ファイル…<日時>JST<回答>」
            kind = "branch"
            content = _strip_leading_space(body[len(ACTIVITY_HEADER):])
            q_part, date, a_raw = _split_date(content)
            if not date:
                stats["gemini_dropped_no_date"] += 1
                continue
            q_part = q_part.split(BRANCH_MARKER)[0]
            # 「…に分岐しました添付ファイル 1 件- image.jpg」の付帯情報を落とす
            q_part = q_part.rsplit("\u00a0", 1)[0] if q_part.endswith("\u00a0") else q_part
            question = _clean_field(q_part)
            answer = _clean_field(a_raw)
            stats["gemini_branches"] += 1
        elif body.startswith(ACTIVITY_HEADER) and CANVAS_MARKER in body:
            # 「Gemini アプリ<title> というタイトルの Gemini Canvas を作成しました<日時>JST<body>」
            kind = "canvas"
            content = _strip_leading_space(body[len(ACTIVITY_HEADER):])
            title, rest = content.split(CANVAS_MARKER, 1)
            title = _clean_field(title)
            rest = _strip_leading_space(rest)
            rest = DATE_RE.sub("", rest, count=1)
            rest = _clean_field(rest)
            plain = (f"{title}\n{rest}").strip() if rest else title
            stats["gemini_canvas"] += 1
        else:
            # 使用ログ・選択された回答案・フィードバック消去・アンケートなど
            kind = "other"
            content = body
            if content.startswith(ACTIVITY_HEADER):
                content = content[len(ACTIVITY_HEADER):]
            content = DATE_RE.sub("", content, count=1)
            plain = _clean_field(content)
            stats["gemini_other"] += 1

        # ---- 学習テキストを組み立てる ----
        if kind in ("message", "branch"):
            question, phone_q, email_q = mask_pii(question)
            answer, phone_a, email_a = mask_pii(answer)
            phone_n, email_n = phone_q + phone_a, email_q + email_a
            if not question or not answer:
                stats["gemini_dropped_empty"] += 1
                continue
            if drop_apology and is_apology_response(answer):
                stats["gemini_dropped_apology"] += 1
                continue
            if drop_code_heavy and is_code_heavy(answer):
                stats["gemini_dropped_code"] += 1
                continue
            text = f"## 指示\n{question}\n## 回答\n{answer}"
        else:
            plain, phone_n, email_n = mask_pii(plain)
            if not plain:
                stats["gemini_dropped_empty"] += 1
                continue
            if drop_apology and is_apology_response(plain):
                stats["gemini_dropped_apology"] += 1
                continue
            if drop_code_heavy and is_code_heavy(plain):
                stats["gemini_dropped_code"] += 1
                continue
            text = plain

        if phone_n or email_n:
            stats["gemini_masked_records"] += 1
            stats["gemini_phone_masks"] += phone_n
            stats["gemini_email_masks"] += email_n

        records.append({"text": text, "source": f"xuexi_gemini:{kind}"})

    return records, stats


# ---------------------------------------------------------------------------
# ディレクトリ走査・文書収録
# ---------------------------------------------------------------------------
DOC_EXTS = (".txt", ".md", ".markdown")
GEMINI_FILENAME = "gemini.txt"


def list_input_docs(input_path: str) -> Tuple[List[str], List[str]]:
    """入力を走査して (通常文書ファイル一覧, Gemini ファイル一覧) を返す。

    隠しファイルでも拡張子が .txt/.md なら収録対象にする（xuexi-data-1 には
    ファイル名がちょうど「.txt」の文書があるため）。Gemini.txt は別枠。
    """
    docs: List[str] = []
    geminis: List[str] = []
    if os.path.isfile(input_path):
        name = os.path.basename(input_path).lower()
        if name == GEMINI_FILENAME:
            geminis.append(input_path)
        elif name.endswith(DOC_EXTS):
            docs.append(input_path)
        return docs, geminis
    for name in sorted(os.listdir(input_path)):
        full = os.path.join(input_path, name)
        if not os.path.isfile(full):
            continue
        low = name.lower()
        if low == GEMINI_FILENAME:
            geminis.append(full)
        elif low.endswith(DOC_EXTS):
            docs.append(full)
    return docs, geminis


def read_text_file(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()
    if text.startswith("\ufeff"):
        text = text[1:]
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


def iter_input_records(input_path: str, min_chars: int = 20, max_records: Optional[int] = None,
                       verbose: bool = True, drop_apology: bool = False,
                       drop_code_heavy: bool = False):
    """入力を走査して (iterable of records, stats dict) を返す。"""
    docs, geminis = list_input_docs(input_path)
    stats: Dict[str, int] = {
        "input": os.path.abspath(input_path),
        "docs_total": 0,
        "docs_kept": 0,
        "docs_dropped_short": 0,
        "docs_dropped_code": 0,
        "docs_masked_records": 0,
        "docs_phone_masks": 0,
        "docs_email_masks": 0,
        "gemini_files": len(geminis),
        "generated_records_total": 0,
        "kept_records_total": 0,
        "dropped_records_total": 0,
        "masked_records_total": 0,
        "records_with_replacement_char": 0,
        "output_bytes": 0,
    }

    def _gen() -> Iterator[dict]:
        emitted = 0
        # ---- 1) 通常文書 (.md / .txt) ----
        for path in docs:
            stats["docs_total"] += 1
            name = os.path.basename(path)
            text = read_text_file(path)
            if not text:
                stats["docs_dropped_short"] += 1
                continue
            text, phone_n, email_n = mask_pii(text)
            if phone_n or email_n:
                stats["docs_masked_records"] += 1
                stats["docs_phone_masks"] += phone_n
                stats["docs_email_masks"] += email_n
            if len(text) < min_chars:
                stats["docs_dropped_short"] += 1
                continue
            if drop_code_heavy and is_code_heavy(text):
                stats["docs_dropped_code"] += 1
                continue
            stats["docs_kept"] += 1
            if verbose:
                print(f"[docs] {name}: {len(text):,} chars"
                      + (f" (mask phone={phone_n} email={email_n})" if phone_n or email_n else ""),
                      flush=True)
            yield {"text": text, "source": f"xuexi_docs:{name}"}
            emitted += 1
            if max_records is not None and emitted >= max_records:
                return

        # ---- 2) Gemini.txt ----
        for path in geminis:
            if verbose:
                print(f"[gemini] parsing {path} ...", flush=True)
            raw = read_text_file(path)
            recs, gstats = parse_gemini_text(raw, drop_apology=drop_apology,
                                             drop_code_heavy=drop_code_heavy)
            for k, v in gstats.items():
                stats[k] = stats.get(k, 0) + v
            # min_chars 未満の Gemini レコードはここで除外
            for rec in recs:
                if len(rec["text"]) < min_chars:
                    stats["gemini_dropped_short"] = stats.get("gemini_dropped_short", 0) + 1
                    continue
                stats["gemini_kept"] = stats.get("gemini_kept", 0) + 1
                yield rec
                emitted += 1
                if max_records is not None and emitted >= max_records:
                    return
            if verbose:
                print(f"[gemini] parsed {gstats['gemini_records_total']} records "
                      f"(kept so far: {stats.get('gemini_kept', 0)})", flush=True)

    return _gen(), stats


def clean_xuexi(input_path: str, output_path: str, min_chars: int = 20,
                max_records: Optional[int] = None, stats_json: Optional[str] = None,
                verbose: bool = True, drop_apology: bool = False,
                drop_code_heavy: bool = False) -> Dict[str, int]:
    """xuexi-data-1 をクリーンな JSONL に書き出す。統計 dict を返す。"""
    t0 = time.time()
    out_dir = os.path.dirname(os.path.abspath(output_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    gen, stats = iter_input_records(input_path, min_chars=min_chars,
                                    max_records=max_records, verbose=verbose,
                                    drop_apology=drop_apology, drop_code_heavy=drop_code_heavy)
    stats["drop_apology_enabled"] = 1 if drop_apology else 0
    stats["drop_code_heavy_enabled"] = 1 if drop_code_heavy else 0
    # parse_gemini_text は「採用候補」を返すので、min_chars はここでもう一度見る
    n = 0
    n_fffd = 0
    with open(output_path, "w", encoding="utf-8") as f:
        for rec in gen:
            if "\ufffd" in rec["text"]:
                n_fffd += 1
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    stats["records_with_replacement_char"] = n_fffd
    stats["kept_records_total"] = n
    stats["generated_records_total"] = stats.get("gemini_records_total", 0) + stats["docs_total"]
    stats["dropped_records_total"] = max(0, stats["generated_records_total"] - n)
    stats["masked_records_total"] = (stats.get("gemini_masked_records", 0)
                                     + stats.get("docs_masked_records", 0))
    stats["output"] = os.path.abspath(output_path)
    stats["output_bytes"] = os.path.getsize(output_path) if os.path.exists(output_path) else 0
    stats["elapsed_s"] = round(time.time() - t0, 2)
    if stats_json is None:
        base, _ext = os.path.splitext(output_path)
        stats_json = base + ".stats.json"
    try:
        with open(stats_json, "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
    except OSError as e:
        if verbose:
            print(f"[warn] 統計ファイルを書けませんでした: {stats_json}: {e}", file=sys.stderr)
    return stats


def print_stats(stats: Dict[str, int]) -> None:
    print("\n=== clean_xuexi 結果 ===")
    print(f"output            : {stats.get('output')} ({stats.get('output_bytes', 0):,} bytes)")
    print(f"kept records      : {stats.get('kept_records_total', 0):,}")
    print(f"docs              : total={stats.get('docs_total', 0)}  kept={stats.get('docs_kept', 0)}"
          f"  short={stats.get('docs_dropped_short', 0)}  code={stats.get('docs_dropped_code', 0)}"
          f"  masked={stats.get('docs_masked_records', 0)}"
          f" (phone={stats.get('docs_phone_masks', 0)}, email={stats.get('docs_email_masks', 0)})")
    print(f"gemini records    : total={stats.get('gemini_records_total', 0)}"
          f" (message={stats.get('gemini_messages', 0)}, branch={stats.get('gemini_branches', 0)},"
          f" canvas={stats.get('gemini_canvas', 0)}, other={stats.get('gemini_other', 0)})")
    print(f"gemini kept       : {stats.get('gemini_kept', 0)}"
          f"  short={stats.get('gemini_dropped_short', 0)}"
          f"  no_date={stats.get('gemini_dropped_no_date', 0)}"
          f"  empty={stats.get('gemini_dropped_empty', 0)}"
          f"  apology={stats.get('gemini_dropped_apology', 0)}"
          f"  code={stats.get('gemini_dropped_code', 0)}")
    print(f"PII masks         : records={stats.get('masked_records_total', 0)}"
          f"  phone={stats.get('gemini_phone_masks', 0) + stats.get('docs_phone_masks', 0)}"
          f"  email={stats.get('gemini_email_masks', 0) + stats.get('docs_email_masks', 0)}")
    print(f"U+FFFD records    : {stats.get('records_with_replacement_char', 0)} (源ファイル側の壊れた UTF-8)")
    print(f"elapsed           : {stats.get('elapsed_s', 0)} s")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="xuexi-data-1 クリーニング → 学習用 JSONL")
    p.add_argument("--input", "-i", required=True,
                   help="xuexi-data-1 のディレクトリ（または単一ファイル）")
    p.add_argument("--output", "-o", default=os.path.join("data", "xuexi_clean.jsonl"),
                   help="出力 JSONL (既定: data/xuexi_clean.jsonl)")
    p.add_argument("--min-chars", type=int, default=20,
                   help="これより短いテキスト/レコードは除外 (既定 20)")
    p.add_argument("--max-records", type=int, default=None,
                   help="出力レコード数の上限（動作確認用）")
    p.add_argument("--stats-json", type=str, default=None,
                   help="統計 JSON の出力先（既定: <output>.stats.json）")
    p.add_argument("--drop-apology", action="store_true",
                   help="回答/本文の先頭が「大変失礼いたしました」「申し訳ございません」「ご指摘の通り」等の"
                        "謝罪・定型応答で始まるレコードを除外する")
    p.add_argument("--drop-code-heavy", action="store_true",
                   help="コードブロック（```）や import / def / <!DOCTYPE 等が支配的なターン・文書を除外する"
                        "（Python 偏りの解消）")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)

    if not os.path.exists(args.input):
        print(f"エラー: 入力が見つかりません: {args.input}", file=sys.stderr)
        return 1
    stats = clean_xuexi(args.input, args.output, min_chars=args.min_chars,
                        max_records=args.max_records, stats_json=args.stats_json,
                        verbose=not args.quiet, drop_apology=args.drop_apology,
                        drop_code_heavy=args.drop_code_heavy)
    print_stats(stats)
    # 個人情報を含むため、出力先が git 管理下の data/ 以外なら注意を出す
    out_abs = os.path.abspath(args.output)
    if os.sep + "data" + os.sep not in out_abs + os.sep:
        print("[注意] 出力先は data/ の外です。個人情報を含むため絶対にコミットしないでください。",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
