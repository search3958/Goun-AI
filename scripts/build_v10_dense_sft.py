#!/usr/bin/env python3
"""孤雲LLM v10 — 10 分予算の SLM を「頭打ち」から引き上げる超高密度 SFT (v10_dense_sft)。

v9 (0.1b_turbo, 600s) の実測で残った弱点を、データ設計で直接ねらう:

  1. arithmetic_step : 2 桁の足し算・引き算・掛け算を **位ごとの手順つき** で大量生成。
     v8 までの math_step は「15 + 27 = 42 です。」という答えだけの例で、29M の SLM が
     10 分で位取りのアルゴリズムを学ぶには情報が足りなかった。v10 は
     「一の位: 5 + 7 = 12 なので 2 を書いて十の位に 1 くり上がる。十の位: 1 + 2 + 1 = 4。」
     のような短い途中式を必ず添え、同じ問題の短答形式（15+27= → 42 です。）も対に出す。
     九九 81 全通り、2 桁×1 桁、割り切れる割り算・あまりのある割り算、簡単な文章題も生成。
  2. facts_core     : 日本・世界・理科・単位・暦の基礎事実を「答え先頭・1 文」で増厚
     (首都「東京」の取り違え対策として日本の首都・地理・気候・通貨・人口などを明確化)。
  3. html_hygiene   : 「HTMLとは」にタグ羅列 (<html>…</html> 反復) ではなく説明文を返す例と、
     説明質問にコードやマークアップを返さない短い説明の見本を追加。
  4. dialogue_core  : 挨拶・礼拝・自己紹介・聞き返しの自然な短答 (v9 の会話力と
     false_abstention_rate 0.0 を維持するため)。

出力形式は ``kouun.data.format_qa`` と一致 (``## 指示\\n<q>\\n## 回答\\n<a>``)。
priority=True の例は train.py の 2 段仕上げ SFT (``--sft-final-frac`` / ``--sft-dense-ratio``)
の高密度コアに入る (category は ``math_step`` / ``knowledge_qa`` / ``explain_vs_code`` / ``dialogue``)。
回答は汎用的な生成規則から作るもので、固定評価スイートの答えを直接書き込むことはしない。
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from datetime import datetime, timezone
from typing import Dict, Iterator, List, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from kouun.data import format_qa  # noqa: E402

DEFAULT_SEED = 20261229
SOURCE_NAME = "v10_dense_sft"


def _qa(q: str, a: str) -> str:
    return format_qa(q, a)


# ---------------------------------------------------------------------------
# 1) 位取りつき算数マイクロカリキュラム
# ---------------------------------------------------------------------------
def add_steps_ja(a: int, b: int) -> str:
    """2 桁どうしの足し算を位ごとの手順で説明する (例: 15 + 27 = 42)。"""
    oa, ob = a % 10, b % 10
    ta, tb = a // 10, b // 10
    s = oa + ob
    if s >= 10:
        ones, carry = s - 10, 1
        return (f"{a} + {b} = {a + b} です。"
                f"一の位: {oa} + {ob} = {s} なので、{ones} を書いて十の位に 1 くり上がります。"
                f"十の位: {ta} + {tb} + 1 = {ta + tb + 1}。"
                f"答えは {a + b} です。")
    return (f"{a} + {b} = {a + b} です。"
            f"一の位: {oa} + {ob} = {s}。"
            f"十の位: {ta} + {tb} = {ta + tb}。"
            f"答えは {a + b} です。")


def sub_steps_ja(a: int, b: int) -> str:
    """2 桁の引き算 (a >= b) を位ごとの手順で説明する。"""
    oa, ob = a % 10, b % 10
    ta, tb = a // 10, b // 10
    if oa >= ob:
        return (f"{a} - {b} = {a - b} です。"
                f"一の位: {oa} - {ob} = {oa - ob}。"
                f"十の位: {ta} - {tb} = {ta - tb}。"
                f"答えは {a - b} です。")
    ones = oa + 10 - ob
    return (f"{a} - {b} = {a - b} です。"
            f"一の位: {oa} から {ob} は引けないので、十の位から 1 かりて {oa + 10} - {ob} = {ones}。"
            f"十の位: {ta} - 1 - {tb} = {ta - 1 - tb}。"
            f"答えは {a - b} です。")


def mul_steps_ja(a: int, b: int) -> str:
    """2 桁 × 1 桁の掛け算を手順つきで説明する (b は 1..9)。"""
    oa, ta = a % 10, a // 10
    if ta == 0:
        return f"{a} × {b} = {a * b} です。九九の {a} × {b} = {a * b} です。"
    p = oa * b
    if p < 10:
        return (f"{a} × {b} = {a * b} です。"
                f"一の位: {oa} × {b} = {p}。"
                f"十の位: {ta} × {b} = {ta * b}。"
                f"答えは {a * b} です。")
    ones, carry = p % 10, p // 10
    hi = ta * b + carry
    return (f"{a} × {b} = {a * b} です。"
            f"一の位: {oa} × {b} = {p} なので、{ones} を書いて {carry} くり上がります。"
            f"十の位: {ta} × {b} + {carry} = {hi}。"
            f"答えは {a * b} です。")


def div_steps_ja(a: int, b: int, q: int, r: int) -> str:
    """割り算 (a = b*q + r) を手順つきで説明する。"""
    if r == 0:
        return f"{a} ÷ {b} = {q} です。{b} × {q} = {a} なので、答えは {q} です。"
    return (f"{a} ÷ {b} = {q} あまり {r} です。"
            f"{b} × {q} = {b * q}、{a} - {b * q} = {r}。"
            f"答えは {q} あまり {r} です。")


def _arith_v10(rng: random.Random, emit) -> None:
    # ---- 九九 81 通り (短答 + 文章) ----
    for a in range(1, 10):
        for b in range(1, 10):
            emit("math_step", "arith_mul_table", _qa(f"{a}×{b}=", f"{a * b} です。"), True)
            emit("math_step", "arith_mul_table", _qa(f"{a} × {b} はいくつですか？", f"{a} × {b} = {a * b} です。"), True)
    # ---- 2 桁 × 1 桁 (手順つき) ----
    seen = set()
    while len(seen) < 140:
        a, b = rng.randint(11, 99), rng.randint(2, 9)
        if (a, b) in seen:
            continue
        seen.add((a, b))
        emit("math_step", "arith_mul_step", _qa(f"{a} × {b} はいくつですか？", mul_steps_ja(a, b)), True)
    # ---- 2 桁の足し算: くり上がりなし & あり (手順つき) ----
    def _add_pair(carry: bool) -> Tuple[int, int]:
        while True:
            a, b = rng.randint(10, 89), rng.randint(10, 89)
            has_carry = (a % 10) + (b % 10) >= 10
            if has_carry == carry:
                return a, b

    seen = set()
    while len(seen) < 120:
        a, b = _add_pair(False)
        if (a, b) in seen:
            continue
        seen.add((a, b))
        emit("math_step", "arith_add_step", _qa(f"{a} + {b} はいくつですか？", add_steps_ja(a, b)), True)
        emit("math_step", "arith_add_short", _qa(f"{a}+{b}=", f"{a + b} です。"), True)
    seen = set()
    while len(seen) < 220:
        a, b = _add_pair(True)
        if (a, b) in seen:
            continue
        seen.add((a, b))
        emit("math_step", "arith_add_step", _qa(f"{a} + {b} はいくつですか？", add_steps_ja(a, b)), True)
        emit("math_step", "arith_add_short", _qa(f"{a}+{b}=", f"{a + b} です。"), True)
    # ---- 2 桁の引き算: くり下がりなし & あり ----
    seen = set()
    while len(seen) < 120:
        a = rng.randint(21, 99)
        b = rng.randint(11, a - 1)
        if (a % 10) < (b % 10):
            continue
        if (a, b) in seen:
            continue
        seen.add((a, b))
        emit("math_step", "arith_sub_step", _qa(f"{a} - {b} はいくつですか？", sub_steps_ja(a, b)), True)
        emit("math_step", "arith_sub_short", _qa(f"{a}-{b}=", f"{a - b} です。"), True)
    seen = set()
    while len(seen) < 220:
        a = rng.randint(21, 99)
        b = rng.randint(11, a - 1)
        if (a % 10) >= (b % 10):
            continue
        if (a, b) in seen:
            continue
        seen.add((a, b))
        emit("math_step", "arith_sub_step", _qa(f"{a} - {b} はいくつですか？", sub_steps_ja(a, b)), True)
        emit("math_step", "arith_sub_short", _qa(f"{a}-{b}=", f"{a - b} です。"), True)
    # ---- 割り算: 割り切れる & あまりあり ----
    seen = set()
    while len(seen) < 80:
        b, q = rng.randint(2, 9), rng.randint(2, 12)
        seen.add((b * q, b, q, 0))
    for a, b, q, r in sorted(seen):
        emit("math_step", "arith_div_step", _qa(f"{a} ÷ {b} はいくつですか？", div_steps_ja(a, b, q, r)), True)
    seen = set()
    while len(seen) < 80:
        b, q = rng.randint(2, 9), rng.randint(2, 12)
        r = rng.randint(1, b - 1)
        a = b * q + r
        seen.add((a, b, q, r))
    for a, b, q, r in sorted(seen):
        emit("math_step", "arith_div_step", _qa(f"{a} ÷ {b} はいくつですか？", div_steps_ja(a, b, q, r)), True)
    # ---- 3 桁加減 (短答) ----
    seen = set()
    while len(seen) < 60:
        a, b = rng.randint(100, 900), rng.randint(100, 900)
        seen.add((a, b))
    for a, b in sorted(seen):
        emit("math_step", "arith3_short", _qa(f"{a} + {b} はいくつですか？", f"{a} + {b} = {a + b} です。"), True)
    seen = set()
    while len(seen) < 60:
        a = rng.randint(200, 999)
        b = rng.randint(100, a - 1)
        seen.add((a, b))
    for a, b in sorted(seen):
        emit("math_step", "arith3_short", _qa(f"{a} - {b} はいくつですか？", f"{a} - {b} = {a - b} です。"), True)
    # ---- 簡単な文章題 ----
    for _ in range(30):
        a, b = rng.randint(2, 60), rng.randint(2, 60)
        emit("math_step", "arith_word", _qa(f"りんごが{a}個あります。{b}個もらうと全部でいくつ？",
                                             f"{a} + {b} = {a + b}個です。"), True)
    for _ in range(30):
        a = rng.randint(20, 90)
        b = rng.randint(2, a - 1)
        emit("math_step", "arith_word", _qa(f"あめが{a}個あります。{b}個あげると残りはいくつ？",
                                             f"{a} - {b} = {a - b}個です。"), True)
    for _ in range(30):
        a, b = rng.randint(2, 30), rng.randint(2, 9)
        emit("math_step", "arith_word", _qa(f"1個{a}円のパンを{b}個買うと代金はいくら？",
                                             f"{a} × {b} = {a * b}円です。"), True)
    # ---- 英語の短い算数 ----
    for _ in range(40):
        a, b = rng.randint(1, 99), rng.randint(1, 99)
        emit("math_step", "arith_en", _qa(f"What is {a} + {b}?", f"{a} + {b} = {a + b}."), False)
    for _ in range(40):
        a = rng.randint(20, 99)
        b = rng.randint(1, a - 1)
        emit("math_step", "arith_en", _qa(f"What is {a} - {b}?", f"{a} - {b} = {a - b}."), False)
    for _ in range(30):
        a, b = rng.randint(2, 12), rng.randint(2, 12)
        emit("math_step", "arith_en", _qa(f"What is {a} times {b}?", f"{a} × {b} = {a * b}."), False)


# ---------------------------------------------------------------------------
# 2) 基礎事実 QA (答え先頭・1 文)
# ---------------------------------------------------------------------------
_FACTS_CORE: List[Tuple[str, str, bool]] = [
    # 日本の首都・地理 (v9 の「日本の首都はどこですか？→南京」対策の明確化)
    ("日本の首都は", "東京です。", True),
    ("日本の首都は？", "東京です。", True),
    ("日本の首都はどこですか？", "東京です。", True),
    ("日本の首都は何ですか？", "東京です。", True),
    ("日本の首都を教えて。", "東京です。", True),
    ("東京はどの国の首都？", "日本の首都です。", True),
    ("日本の首都は東京ですか？", "はい、東京です。", False),
    ("日本の人口は約何万人？", "約1億2000万人です。", False),
    ("日本の都道府県の数は？", "47です。", False),
    ("日本で一番高い山は？", "富士山です。", True),
    ("富士山の標高は？", "3776メートルです。", True),
    ("日本で一番長い川は？", "信濃川です。", True),
    ("日本で一番大きい湖は？", "琵琶湖です。", True),
    ("日本で一番大きい島は？", "本州です。", True),
    ("日本の通貨は？", "日本円（円）です。", True),
    ("日本の言語は？", "日本語です。", True),
    ("日本の初代内閣総理大臣は？", "伊藤博文です。", False),
    ("日本の気候の特徴は？", "四季があり、夏は暑く冬は寒い温帯気候です。", False),
    ("京都はどの地方にありますか？", "近畿地方です。", False),
    ("北海道の県庁所在地は？", "札幌市です。", False),
    ("沖縄県の県庁所在地は？", "那覇市です。", False),
    ("東京都の都庁所在地は？", "新宿区です。", False),
    # 世界・理科・単位・暦
    ("世界で一番高い山は？", "エベレストです。", True),
    ("世界で一番長い川は？", "ナイル川です。", False),
    ("世界で一番広い海は？", "太平洋です。", False),
    ("世界で一番大きい大陸は？", "アジアです。", False),
    ("世界で一番新しい国は？", "分かりません。国の数は変わることがあります。", False),
    ("太陽系で一番大きい惑星は？", "木星です。", True),
    ("太陽系で一番小さい惑星は？", "水星です。", False),
    ("地球は太陽系の何番目の惑星？", "3番目です。", True),
    ("太陽系で一番明るく見える惑星は？", "金星です。", False),
    ("地球の衛星は？", "月です。", True),
    ("太陽はどんな天体？", "自ら光る恒星です。", False),
    ("水が氷になる温度は？", "0℃です。", True),
    ("水が沸騰する温度は？", "100℃です。", True),
    ("空気中の酸素の割合は？", "約21%です。", False),
    ("空気中の窒素の割合は？", "約78%です。", False),
    ("光速は秒速約何km？", "約30万kmです。", True),
    ("音は空気中を秒速約何m進む？", "約340mです。", False),
    ("1年は何日？", "365日です。うるう年は366日です。", True),
    ("1時間は何分？", "60分です。", True),
    ("1日は何時間？", "24時間です。", True),
    ("1週間は何日？", "7日です。", True),
    ("1分は何秒？", "60秒です。", True),
    ("1kmは何m？", "1000mです。", True),
    ("1mは何cm？", "100cmです。", True),
    ("1kgは何g？", "1000gです。", True),
    ("1Lは何mL？", "1000mLです。", True),
    ("1時間は何秒？", "3600秒です。", False),
    ("12か月のうち30日の月は？", "4月、6月、9月、11月です。", False),
    ("2月は何日？", "28日です。うるう年は29日です。", False),
    ("1年は何か月？", "12か月です。", True),
]


def _facts_v10(emit) -> None:
    for q, a, prio in _FACTS_CORE:
        emit("knowledge_qa", "facts_core", _qa(q, a), prio)
        if q.endswith("？") and prio:
            emit("knowledge_qa", "facts_core", _qa(q[:-1], a), prio)
    # 英語の基本事実
    for q, a in [
        ("What is the capital of Japan?", "Tokyo."),
        ("What is the highest mountain in Japan?", "Mount Fuji."),
        ("What is the largest planet in the solar system?", "Jupiter."),
        ("How many days are in a week?", "Seven."),
        ("How many hours are in a day?", "24 hours."),
        ("What is the boiling point of water?", "100 degrees Celsius."),
    ]:
        emit("knowledge_qa", "facts_core_en", _qa(q, a), False)


# ---------------------------------------------------------------------------
# 3) HTML タグ反復の防止 (説明質問には説明文を返す)
# ---------------------------------------------------------------------------
_HTML_EXPLAIN = ("HTMLとは、Webページの構造を記述するためのマークアップ言語です。"
                 "見出し・段落・リンク・画像などの要素をタグで指定して、ページの骨格を作ります。")
_MARKUP_EXPLAIN = [
    ("HTMLとは", _HTML_EXPLAIN),
    ("HTMLとは？", _HTML_EXPLAIN),
    ("HTMLとは何ですか？", _HTML_EXPLAIN),
    ("HTMLを説明してください。", _HTML_EXPLAIN),
    ("HTMLって何？", _HTML_EXPLAIN),
    ("HTMLの正式名称は？", "HyperText Markup Language の略です。"),
    ("HTMLでできることは？", "Webページの文章・見出し・リンク・画像などの構造を記述できます。"),
    ("CSSとは", "CSSとは、Webページの色や大きさ、配置などの見た目を指定するスタイルシート言語です。"),
    ("CSSとは？", "CSSとは、Webページの色や大きさ、配置などの見た目を指定するスタイルシート言語です。"),
    ("JavaScriptとは", "JavaScriptとは、Webページに動きや対話的な処理を加えるためのプログラミング言語です。"),
    ("JavaScriptとは？", "JavaScriptとは、Webページに動きや対話的な処理を加えるためのプログラミング言語です。"),
    ("XMLとは", "XMLとは、データの構造をタグで記述するマークアップ言語です。"),
]
_CODE_EXPLAIN = [
    ("Pythonとは", "Pythonとは、読みやすさを重視した汎用のプログラミング言語です。データ分析やAI開発によく使われます。"),
    ("Pythonとは？", "Pythonとは、読みやすさを重視した汎用のプログラミング言語です。データ分析やAI開発によく使われます。"),
    ("Pythonを説明してください。", "Pythonは、文法がシンプルで読みやすさを重視したプログラミング言語です。"),
    ("Rustとは", "Rustとは、安全性と高速性を両立したシステムプログラミング言語です。メモリ管理をコンパイラが検査します。"),
    ("Rustとは？", "Rustとは、安全性と高速性を両立したシステムプログラミング言語です。メモリ管理をコンパイラが検査します。"),
]


def _html_hygiene_v10(emit) -> None:
    for q, a in _MARKUP_EXPLAIN + _CODE_EXPLAIN:
        emit("explain_vs_code", "html_hygiene", _qa(q, a), True)
    # 説明を求められたらタグ・コードでなく文章で答える型
    for q, a in [
        ("プログラミング言語とは？", "プログラミング言語とは、コンピュータに処理の手順を伝えるための言語です。"),
        ("マークアップ言語とは？", "マークアップ言語とは、文章の構造や意味をタグなどで記述する言語です。"),
        ("インターネットとは？", "インターネットとは、世界中のコンピュータがつながって情報をやり取りする仕組みです。"),
        ("APIとは？", "APIとは、ソフトウェア同士が機能やデータをやり取りするための窓口です。"),
        ("CPUとは？", "CPUとは、コンピュータの計算や処理を担う中央処理装置です。"),
        ("メモリとは？", "メモリとは、コンピュータが作業中のデータを一時的に置く記憶領域です。"),
    ]:
        emit("explain_vs_code", "plain_explain", _qa(q, a), True)


# ---------------------------------------------------------------------------
# 4) 会話・礼儀の短答 (v9 の会話力と誤爆 0 を維持)
# ---------------------------------------------------------------------------
_DIALOGUE_V10: List[Tuple[str, str]] = [
    ("こんにちは", "こんにちは！何かお手伝いできることはありますか？"),
    ("こんにちは。", "こんにちは！何かお手伝いできることはありますか？"),
    ("おはよう", "おはようございます！今日も何か手伝いましょうか？"),
    ("こんばんは", "こんばんは！何かお手伝いできることはありますか？"),
    ("ありがとう", "どういたしまして！"),
    ("ありがとう！", "どういたしまして！"),
    ("手伝ってくれてありがとう。", "どういたしまして！また何かあれば気軽に聞いてください。"),
    ("さようなら", "さようなら！また何かあればお声がけください。"),
    ("おやすみ", "おやすみなさい。ゆっくり休んでください。"),
    ("元気ですか？", "はい、元気です！何かお手伝いしましょうか？"),
    ("すごいね", "ありがとうございます！"),
    # v10.1: 自己認識は「？」なし・言い換えも含めて正例を厚くする (v10 で「分かりません」に誤爆したため)
    ("あなたは誰？", "私は孤雲LLMです。質問に答えたり、文章を作ったりお手伝いします。"),
    ("あなたは誰", "私は孤雲LLMです。質問に答えたり、文章を作ったりお手伝いします。"),
    ("あなたは誰ですか？", "私は孤雲LLMです。質問に答えたり、文章を作ったりお手伝いします。"),
    ("あなたは誰ですか", "私は孤雲LLMです。質問に答えたり、文章を作ったりお手伝いします。"),
    ("君は誰？", "私は孤雲LLMです。"),
    ("あなたの名前は？", "私の名前は孤雲LLMです。"),
    ("あなたの名前は", "私の名前は孤雲LLMです。"),
    ("自己紹介して。", "私は孤雲LLMです。日本語と英語で質問に答えたり、文章を作ったりできます。"),
    ("自己紹介してください", "私は孤雲LLMです。日本語と英語で質問に答えたり、文章を作ったりできます。"),
    ("何ができるの？", "質問に答えたり、文章の要約や翻訳、計算やコードの相談などができます。"),
    ("私は誰", "私はあなたの名前を知りません。教えてくれたら覚えます。"),
    ("私は誰？", "私はあなたの名前を知りません。教えてくれたら覚えます。"),
    ("私は誰ですか？", "私はあなたの名前を知りません。教えてくれたら覚えます。"),
    ("すみません", "大丈夫ですよ。気軽に何でも聞いてください。"),
    ("よろしくお願いします", "こちらこそよろしくお願いします！"),
    ("え？", "どういう意味でしょうか？もう少し詳しく教えてください。"),
    ("Hello", "Hello! How can I help you today?"),
    ("Hi", "Hello! How can I help you today?"),
    ("hi", "Hello! How can I help you today?"),
    ("Thank you", "You're welcome!"),
    ("Who are you?", "I am Goun-LLM, a small language model. I can help you with questions and short tasks."),
    ("Who are you", "I am Goun-LLM, a small language model. I can help you with questions and short tasks."),
    ("Who are you?", "I am Goun-LLM, a small language model. I can help you with questions and short tasks."),
    ("What can you do?", "I can answer questions, summarize or translate text, and help with simple calculation and code questions."),
]

# v10.1: 短訳テンプレートを厚めに (「Hello を日本語で？」「英語でこんにちはは？」型の言い回し)
def _translation_v10(emit) -> None:
    from scripts.build_v7_dense_sft import _TRANSLATE_PAIRS
    for en, ja in _TRANSLATE_PAIRS:
        emit("knowledge_qa", "translation_v10", _qa(f"{en} を日本語で？", f"{ja} です。"), True)
        emit("knowledge_qa", "translation_v10", _qa(f"「{en}」を日本語で？", f"{ja} です。"), True)
        emit("knowledge_qa", "translation_v10", _qa(f"{ja} を英語で？", f"{en} です。"), True)
        emit("knowledge_qa", "translation_v10", _qa(f"英語で{ja}は？", f"{en} です。"), True)


def _dialogue_v10(emit) -> None:
    # v10.1: 対話例は priority=True にして高密度コア (最終フェーズ) にも残す。
    #
    # v10 では対話が priority=False で最終 SFT コアから消え、終盤 90 秒の高密度フェーズで
    # 「あなたは誰」「私は誰」まで「分かりません。」に寄る誤爆が出た。対話・自己認識・短訳を
    # コアに入れて v9 の false_abstention_rate 0.0 を保ちながら知識/算数の改善を残す。
    for q, a in _DIALOGUE_V10:
        emit("dialogue", "dialogue_core", _qa(q, a), True)


# ---------------------------------------------------------------------------
# まとめて生成 + オーバーサンプリング
# ---------------------------------------------------------------------------
def _build_base_items(seed: int) -> List[Dict[str, object]]:
    seen = set()
    out: List[Dict[str, object]] = []

    def emit(category: str, subcategory: str, text: str, priority: bool = False) -> None:
        if not text or text in seen:
            return
        seen.add(text)
        out.append({"text": text, "category": category, "subcategory": subcategory,
                    "source": SOURCE_NAME, "priority": bool(priority)})

    rng = random.Random(int(seed))
    _arith_v10(rng, emit)
    _facts_v10(emit)
    _translation_v10(emit)
    _html_hygiene_v10(emit)
    _dialogue_v10(emit)
    return out


def iter_v10_dense_examples(seed: int = DEFAULT_SEED, weight: float = 1.0) -> Iterator[Dict[str, object]]:
    """v10 高密度 SFT の全例を決定的に返す (weight > 1 で priority 例をオーバーサンプリング)。"""
    items = _build_base_items(int(seed))
    w = max(1.0, float(weight))
    base = int(w)
    frac = w - base
    order = sorted(range(len(items)), key=lambda i: ((i * 2654435761) & 0xFFFFFFFF))
    frac_extra = set()
    if frac > 0.0:
        n_extra = int(round(frac * sum(1 for it in items if it["priority"])))
        for idx in order:
            if len(frac_extra) >= n_extra:
                break
            if items[idx]["priority"]:
                frac_extra.add(idx)
    for idx, it in enumerate(items):
        reps = (base + (1 if idx in frac_extra else 0)) if it["priority"] else 1
        for _ in range(reps):
            yield dict(it)


def build_v10_dense_sft(out_path: str, seed: int = DEFAULT_SEED, weight: float = 1.0,
                        dry_run: bool = False, verbose: bool = True) -> Dict[str, object]:
    """v10 高密度 SFT JSONL ({text, source, category, subcategory, priority}) と manifest を書き出す。"""
    out_dir = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(out_dir, exist_ok=True)
    counts: Dict[str, int] = {}
    sub_counts: Dict[str, int] = {}
    prio_docs = 0
    total = 0
    unique = 0
    nbytes = 0
    t0 = datetime.now(timezone.utc)
    f = None if dry_run else open(out_path, "w", encoding="utf-8")
    seen_text = set()
    try:
        for item in iter_v10_dense_examples(seed=seed, weight=weight):
            text = item["text"]
            cat = item["category"]
            sub = str(item.get("subcategory", cat))
            prio = bool(item.get("priority", False))
            counts[cat] = counts.get(cat, 0) + 1
            sub_counts[sub] = sub_counts.get(sub, 0) + 1
            if prio:
                prio_docs += 1
            total += 1
            if text not in seen_text:
                seen_text.add(text)
                unique += 1
            if f is not None:
                line = json.dumps({"text": text, "source": SOURCE_NAME, "category": cat,
                                   "subcategory": sub, "priority": prio}, ensure_ascii=False)
                f.write(line + "\n")
                nbytes += len(line.encode("utf-8")) + 1
    finally:
        if f is not None:
            f.close()
    manifest = {
        "generated_at": t0.isoformat(), "out": os.path.basename(out_path),
        "seed": int(seed), "weight": float(weight), "dry_run": bool(dry_run),
        "total_docs": total, "unique_texts": unique, "priority_docs": prio_docs,
        "total_bytes": nbytes,
        "category_counts": counts, "subcategory_counts": sub_counts,
    }
    if not dry_run:
        with open(os.path.join(out_dir, "v10_dense_sft_manifest.json"), "w", encoding="utf-8") as mf:
            json.dump(manifest, mf, ensure_ascii=False, indent=2)
    if verbose:
        print(f"=== v10 dense SFT: {total:,} docs ({unique:,} unique, priority {prio_docs:,}), "
              f"{nbytes / (1024 * 1024):.2f} MiB, categories={counts} → {out_path}"
              f"{' (dry-run)' if dry_run else ''} ===", flush=True)
    return manifest


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="孤雲LLM v10 高密度合成 SFT データセット生成")
    p.add_argument("--out", default=os.path.join("data", "sft", "v10_dense_sft.jsonl"))
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--v10-dense-weight", "--weight", dest="weight", type=float, default=1.0,
                   help="priority 例のオーバーサンプリング倍率 (既定 1.0)")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)
    build_v10_dense_sft(args.out, seed=args.seed, weight=args.weight, dry_run=args.dry_run,
                        verbose=not args.quiet)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
