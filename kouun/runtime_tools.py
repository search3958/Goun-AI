"""孤雲LLM v10 推論時ツール (任意・lightweight runtime tools)。

SLM が単体で苦手な 2 点を、推論側の小さな道具で補う:

  1. **計算器 (expression evaluator)**: プロンプトが純粋な四則演算の質問
     (「15 + 27 はいくつですか？」「1+1を計算して」「1+2=」「What is 15 + 27?」) のときだけ、
     ast ベースの安全な評価器で答えを返す。文章題など混合文には発火しない。
  2. **反復ガード / HTML タグ反復カット**: 生成文に同じ n-gram の連続反復や
     `<html>…</body>` のようなタグ羅列ループが現れたら、ループ開始位置で切り、
     タグ羅列は取り除く (生成の破綻を引きずらない)。

すべて決定的・依存ゼロ・オフライン。``scripts/eval_suite.py --runtime-tools`` と
``scripts/chat.py --tools`` から任意で有効化できる (生の生成結果は raw として保持)。
"""
from __future__ import annotations

import ast
import re
from typing import Any, Dict, Optional

__all__ = [
    "extract_arithmetic",
    "evaluate_arithmetic_prompt",
    "sanitize_generated_text",
    "apply_runtime_tools",
    "normalize_fullwidth",
]

_FULLWIDTH_MAP = str.maketrans({
    "０": "0", "１": "1", "２": "2", "３": "3", "４": "4",
    "５": "5", "６": "6", "７": "7", "８": "8", "９": "9",
    "＋": "+", "－": "-", "−": "-", "ー": "-", "×": "*", "＊": "*",
    "÷": "/", "／": "/", "（": "(", "）": ")", "　": " ",
})

# 演算以外に許す「質問の言い回し」 (これだけが残るなら純粋な計算質問とみなす)
_JA_HINT_WORDS = [
    "はいくつですか", "はいくつ", "いくつですか", "いくつ", "を計算して", "を計算してください",
    "を計算", "計算して", "計算してください", "計算", "の答えは何ですか", "の答えは", "答えは",
    "答え", "教えて", "何ですか", "何", "です", "か", "を", "は", "の", "って", "？", "?", "。", "、",
    "！", "!", "=", "：", ":",
]
_EN_HINT_WORDS = [
    "what is", "what's", "calculate", "compute", "the answer to", "the answer", "answer",
    "equals", "please", "times", "plus", "minus", "divided by", "what", "how much is", "is", "to",
    "?", ".", ",", "!", "=",
]

_EXPR_CHARS_RE = re.compile(r"^[0-9.+\-*/() ]+$")


def normalize_fullwidth(text: str) -> str:
    """全角の数字・演算子を半角へ。"""
    return str(text or "").translate(_FULLWIDTH_MAP)


def _strip_template(prompt: str) -> str:
    """## 指示 … ## 回答 / ## Instruction … ## Response のテンプレートを剥がして質問だけ取り出す。"""
    s = str(prompt or "")
    marker = s.rfind("## 回答")
    if marker >= 0:
        s = s[:marker]
    marker = s.rfind("## Response")
    if marker >= 0:
        s = s[:marker]
    for hdr in ("## 指示", "## Instruction"):
        i = s.rfind(hdr)
        if i >= 0:
            s = s[i + len(hdr):]
    return s.strip()


def _safe_eval(expr: str) -> Optional[float]:
    """四則演算 (+, -, *, /, 単項 +/-, 括弧) だけを ast で安全に評価する。"""
    if not expr or len(expr) > 64:
        return None
    try:
        node = ast.parse(expr, mode="eval")
    except SyntaxError:
        return None
    allowed = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Add, ast.Sub,
               ast.Mult, ast.Div, ast.USub, ast.UAdd)

    def _walk(n: ast.AST) -> float:
        if not isinstance(n, allowed):
            raise ValueError("unsupported node")
        if isinstance(n, ast.Expression):
            return _walk(n.body)
        if isinstance(n, ast.Constant):
            if isinstance(n.value, bool) or not isinstance(n.value, (int, float)):
                raise ValueError("non-numeric constant")
            v = float(n.value)
            if abs(v) > 1e12:
                raise ValueError("number too large")
            return v
        if isinstance(n, ast.UnaryOp):
            v = _walk(n.operand)
            return -v if isinstance(n.op, ast.USub) else v
        if isinstance(n, ast.BinOp):
            a, b = _walk(n.left), _walk(n.right)
            if isinstance(n.op, ast.Add):
                return a + b
            if isinstance(n.op, ast.Sub):
                return a - b
            if isinstance(n.op, ast.Mult):
                return a * b
            if isinstance(n.op, ast.Div):
                if b == 0:
                    raise ValueError("division by zero")
                return a / b
        raise ValueError("unsupported op")

    try:
        out = _walk(node)
    except (ValueError, OverflowError, ZeroDivisionError):
        return None
    if out != out or out in (float("inf"), float("-inf")):
        return None
    return out


def _fmt_number(v: float) -> str:
    if float(v).is_integer():
        return str(int(v))
    s = f"{v:.6f}".rstrip("0").rstrip(".")
    return s or "0"


_OP_RE = re.compile(r"([+\-*/])")


def _normalize_expr_space(expr: str) -> str:
    e = re.sub(r"\s+", "", expr)
    # 単項マイナス (先頭 or 括弧直後 or 演算子直後) は前後に空白を入れない
    out = []
    prev = None
    for ch in e:
        if ch in "+-*/":
            is_unary = prev is None or prev in "(+-*/"
            if is_unary:
                out.append(ch)
            else:
                out.append(f" {ch} ")
        elif ch in "()":
            out.append(ch)
        else:
            out.append(ch)
        if ch != " ":
            prev = ch
    return "".join(out).strip()


def extract_arithmetic(prompt: str, lang: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """プロンプトから純粋な四則演算の質問を検出し、評価結果と回答文を返す (非対象は None)。

    返り値: {"expression": "15 + 27", "value": 42.0, "value_text": "42",
             "language": "ja"|"en", "answer_text": "15 + 27 = 42 です。"}
    ``lang`` ("ja"/"en") を渡すと、数字だけのプロンプト (例 "1+2=") でも言語を指定できる。
    """
    q = _strip_template(prompt)
    if not q:
        return None
    has_cjk = any(ord(c) > 0x2E80 for c in q)
    if lang in ("ja", "en"):
        use_lang = lang
    else:
        use_lang = "ja" if has_cjk else "en"
    s = normalize_fullwidth(q).strip()
    low = s.lower()
    if use_lang == "en" or not has_cjk:
        low = low.replace("times", "*").replace("plus", "+").replace("minus", "-")
        low = low.replace("divided by", "/").replace("multiplied by", "*")
    s = low

    # 質問の言い回しを除去して、演算式だけ残す
    rest = s
    if has_cjk:
        for h in sorted(_JA_HINT_WORDS, key=len, reverse=True):
            rest = rest.replace(h, " ")
    else:
        for h in sorted(_EN_HINT_WORDS, key=len, reverse=True):
            if h.isalpha():
                rest = re.sub(r"\b" + re.escape(h) + r"\b", " ", rest)
            else:
                rest = rest.replace(h, " ")
    expr = re.sub(r"\s+", " ", rest).strip()
    if not expr or not _EXPR_CHARS_RE.match(expr):
        return None
    if not re.search(r"\d", expr) or not re.search(r"[+\-*/]", expr):
        return None
    if len(re.findall(r"\d+(?:\.\d+)?", expr)) < 2:
        return None
    # 末尾の余分な演算子や '=' は除去
    expr = expr.rstrip("+-*/= ").strip()
    if not expr:
        return None
    val = _safe_eval(expr)
    if val is None:
        return None
    disp = _normalize_expr_space(expr)
    vt = _fmt_number(val)
    answer = f"{disp} = {vt} です。" if use_lang == "ja" else f"{disp} = {vt}."
    return {"expression": disp, "value": float(val), "value_text": vt,
            "language": use_lang, "answer_text": answer}


def evaluate_arithmetic_prompt(prompt: str, lang: Optional[str] = None) -> Optional[str]:
    """extract_arithmetic の回答文だけを返す簡易 API。"""
    r = extract_arithmetic(prompt, lang=lang)
    return None if r is None else r["answer_text"]


def _find_looped_ngram(text: str, n: int = 8, repeats: int = 3) -> Optional[int]:
    """同じ長さ n の文字列が repeats 回以上連続する最初の位置 (無ければ None)。"""
    L = len(text)
    if L < n * repeats:
        return None
    for i in range(0, L - n * repeats + 1):
        unit = text[i:i + n]
        if not unit.strip():
            continue
        ok = True
        for k in range(1, repeats):
            if text[i + n * k:i + n * (k + 1)] != unit:
                ok = False
                break
        if ok:
            return i
    return None


_TAG_RE = re.compile(r"<[^>\n]{1,80}>")


def sanitize_generated_text(text: str, max_html_tags: int = 4,
                            loop_ngram: int = 8, loop_repeats: int = 3) -> Dict[str, Any]:
    """生成文の反復ループと HTML タグ羅列を切り落とす。

    - HTML タグ (``<...>``) が max_html_tags 個以上、または同じタグが 2 回以上続くなら
      タグ羅列とみなし、タグを除去する。タグ開始で始まっていた破綻出力は空文字になる。
    - 同じ 8 文字が 3 回以上連続する反復を見つけたら、その繰り返し開始位置で切る。
    返り値: {"text": str, "changed": bool, "reasons": [str, ...]}
    """
    raw = str(text or "")
    out = raw
    reasons = []

    tags = list(_TAG_RE.finditer(out))
    if tags:
        tag_texts = [m.group(0) for m in tags]
        has_repeat_tag = len(tag_texts) != len(set(tag_texts))
        if len(tags) >= max_html_tags or has_repeat_tag:
            # タグ以前に意味のある文章があればそこまで残す。無ければタグ除去。
            cut = tags[0].start()
            prefix = out[:cut].strip()
            if len(prefix) >= 2 and not prefix.lstrip().startswith("<"):
                out = prefix
            else:
                # タグ開始で始まっていた破綻出力 (例: <html>… 反復) は取り除いて空にする
                out = ""
            reasons.append("html_tag_loop")

    cut = _find_looped_ngram(out, n=loop_ngram, repeats=loop_repeats)
    if cut is not None:
        out = out[:cut].rstrip(" 　、,。.\n\t-—")
        reasons.append("ngram_loop")

    out = re.sub(r"[ \t]+", " ", out).strip()
    changed = out != raw.strip()
    if out != raw and not reasons:
        reasons.append("whitespace")
    return {"text": out, "changed": bool(changed), "reasons": reasons}


def apply_runtime_tools(prompt: str, generated_text: str, lang: Optional[str] = None) -> Dict[str, Any]:
    """v10 推論時ツールを一括適用する。

    1) プロンプトが純粋な計算質問なら計算器の回答を最終回答にする (calc_used=True)。
    2) それ以外は生成文に反復ガード / HTML タグ反復カットをかける。
    返り値: {"text": 最終回答, "changed": bool, "calc_used": bool,
             "arithmetic": dict|None, "sanitize": dict}
    """
    arith = extract_arithmetic(prompt, lang=lang)
    if arith is not None:
        return {"text": arith["answer_text"], "changed": True, "calc_used": True,
                "arithmetic": arith, "sanitize": {"text": generated_text, "changed": False, "reasons": []}}
    san = sanitize_generated_text(generated_text)
    return {"text": san["text"], "changed": bool(san["changed"]), "calc_used": False,
            "arithmetic": None, "sanitize": san}
