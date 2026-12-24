#!/usr/bin/env python3
"""孤雲LLM v6 — 高品質・実用合成 SFT セット生成 (自己認識 / 聞き返し / わからない / 説明 vs コード / 基礎タスク)。

ユーザー実ログで弱かった振る舞いを補うための、決定的・オフライン生成の小型 SFT セットです。
``scripts/prepare_sft.py --include-practical`` (既定 on) から自動統合され、単体でも JSONL を
書き出せます (`python scripts/build_practical_sft.py --out data/sft/practical_sft.jsonl`)。

収録カテゴリ:
  - self_identity     : 「あなたは誰？」「Who are you?」→ 孤雲LLM として短く自然に名乗る
  - clarifying        : 「首都はどこ？」「それは何？」「macOS」などの曖昧・断片入力に聞き返す
  - abstention        : 根拠・文脈が足りない質問にでっち上げず「情報が足りずわかりません」と答える
  - explain_vs_code   : 「Pythonとは？」「HTMLとは？」→ 説明文のみ / 「コードを書いて」の時だけコード
  - arithmetic        : 四則演算の基礎 (1+1=2 等)
  - translation       : 定番の日英翻訳 (Hello を日本語で？ → こんにちは 等)
  - factual_qa        : 短い事実 Q&A (日本の首都は東京です 等)

出力形式は ``kouun.data.format_qa`` / ``chat.py`` と一致:
  日本語 ``## 指示\\n<q>\\n## 回答\\n<a>`` / 英語 ``## Instruction\\n<q>\\n## Response\\n<a>``
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from typing import Dict, Iterator, List

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from kouun.data import format_qa  # noqa: E402

SELF_NAME = "孤雲LLM"


def _ja(q: str, a: str) -> str:
    return format_qa(q, a)


def _en(q: str, a: str) -> str:
    return format_qa(q, a)


# ---------------------------------------------------------------------------
# 1) 自己認識 (Self-Identity)
# ---------------------------------------------------------------------------
def _self_identity() -> List[Dict[str, str]]:
    ja_answers = [
        f"私は{SELF_NAME}です。日本語・英語・コードを学ぶ小さな言語モデルで、質問に答えたり文章を作ったりする手伝いをします。",
        f"{SELF_NAME}です。日本のことばと英語、それにコードを少し学んでいる小さなモデルです。",
        f"私は{SELF_NAME}（こうんエルエルエム）といいます。気軽に話しかけてください。",
    ]
    en_answers = [
        f"I am {SELF_NAME}, a small language model that learns Japanese, English, and code.",
        f"I'm {SELF_NAME}, a compact language model trained to answer questions and write text.",
        f"My name is {SELF_NAME}. I'm a small AI model that can help with language and code.",
    ]
    out: List[Dict[str, str]] = []
    ja_qs = ["あなたは誰？", "あなたは誰ですか？", "あなたの名前は？", "自己紹介してください。",
             "あなたは何ができるの？", "どんなAIですか？", "あなたは何？", "どんなモデル？"]
    for i, q in enumerate(ja_qs):
        out.append({"text": _ja(q, ja_answers[i % len(ja_answers)]), "category": "self_identity"})
    en_qs = ["Who are you?", "What are you?", "What is your name?", "Please introduce yourself.",
             "What can you do?", "Explain yourself in one sentence.", "Tell me about yourself.",
             "What kind of model are you?"]
    for i, q in enumerate(en_qs):
        out.append({"text": _en(q, en_answers[i % len(en_answers)]), "category": "self_identity"})
    return out


# ---------------------------------------------------------------------------
# 2) 聞き返し (Clarifying Questions)
# ---------------------------------------------------------------------------
def _clarifying() -> List[Dict[str, str]]:
    pairs = [
        # 日本語: 曖昧・断片入力
        ("首都はどこ？", "どこの国の首都ですか？日本なら東京です。"),
        ("首都はどこですか？", "どこの国の首都について知りたいですか？"),
        ("日本とどっちが大きい？", "どれとどれを比べたいですか？"),
        ("それは何？", "何について知りたいですか？もう少し詳しく教えてください。"),
        ("これはどういう意味？", "どの言葉や文章について知りたいですか？"),
        ("macOS", "macOSについて何を知りたいですか？特徴や使い方など、知りたいことを教えてください。"),
        ("Python", "Pythonについて何を知りたいですか？言語の説明ならお答えできます。"),
        ("HTML", "HTMLについて何を知りたいですか？"),
        ("明日の天気は？", "どちらの地域の天気が知りたいですか？"),
        ("教えて", "何について知りたいですか？"),
        ("それって高い？", "何の値段について知りたいですか？"),
        ("どっちがいい？", "どれとどれを比べていますか？"),
        ("どうやって使うの？", "何を使うときの方法を知りたいですか？"),
        ("おすすめは？", "何のおすすめが知りたいですか？"),
        ("最近どう？", "何についての近況が知りたいですか？"),
        ("京都に行きたい", "京都で何をしたいですか？観光、食事、歴史など知りたいことを教えてください。"),
        ("動かないんだけど", "何が動かない状態ですか？詳しく教えてください。"),
        ("もっと詳しく", "どの部分をもっと詳しく知りたいですか？"),
        ("それはどういうこと？", "何について詳しく知りたいですか？もう少し教えてください。"),
        ("どちらが好き？", "何と何を比べて選びたいですか？"),
        # English
        ("Where is the capital?", "Which country's capital do you mean?"),
        ("What is it?", "What would you like to know about?"),
        ("macOS", "What would you like to know about macOS?"),
        ("Python", "What would you like to know about Python?"),
        ("What's the weather tomorrow?", "Which city or region are you asking about?"),
        ("Tell me more.", "What would you like me to tell you more about?"),
        ("Is it expensive?", "What item or service are you asking about?"),
        ("Which one is better?", "Which options are you comparing?"),
        ("How long does it take?", "Where are you traveling from and to?"),
        ("Can you help me?", "Sure. What would you like help with?"),
        ("What should I eat?", "What kind of food or area do you have in mind?"),
        ("How do I fix it?", "What is broken, and what happens when you try to use it?"),
        ("Which do you prefer?", "Which options are you choosing between?"),
    ]
    return [{"text": _ja(q, a) if not q.isascii() else _en(q, a), "category": "clarifying"}
            for q, a in pairs]


# ---------------------------------------------------------------------------
# 3) わからないと正直に言う (Abstention)
# ---------------------------------------------------------------------------
def _abstention() -> List[Dict[str, str]]:
    pairs = [
        ("先週の会議の内容は？", "会議の資料や議事録が見えないため、内容はわかりません。"),
        ("さっき話した数字をもう一度言って", "直前の会話の記録がないため、どの数字かわかりません。"),
        ("この画像に何が写っている？", "画像の情報が届いていないため、写っているものを判断できません。"),
        ("明日の株価を教えて", "将来の株価は予測できません。情報が足りずわかりません。"),
        ("2050年の日本の人口は？", "将来の正確な人口は情報が足りずわかりません。"),
        ("このファイルの中身は？", "ファイルの中身が渡されていないため、わかりません。"),
        ("2027年の京都の人口を予想して", "2027年の正確な人口の根拠がないためわかりません。"),
        ("私の誕生日はいつ？", "あなたの誕生日の情報はないためわかりません。"),
        ("昨日の晩ごはんは何？", "私は昨日の晩ごはんの情報を持っていないためわかりません。"),
        ("今日のニュースのトップは？", "最新のニュース情報がないため、今日のトップはわかりません。"),
        ("あなたの学習データの正確な件数は？", "正確な件数の情報がないためわかりません。"),
        ("この本の著者は？", "どの本か特定できないためわかりません。"),
        ("Where did we meet last time?", "I don't have a record of our previous conversations, so I don't know."),
        ("What is on this picture?", "No image was provided, so I can't tell what is on it."),
        ("What will the stock price be tomorrow?", "I can't predict future stock prices. I don't have enough information."),
        ("What is my birthday?", "I don't have your birthday information, so I don't know."),
        ("What was the top news today?", "I don't have access to today's news, so I don't know."),
        ("Who wrote this book?", "I can't identify which book you mean, so I don't know."),
        ("What is the exact size of your training data?", "I don't have that exact figure, so I can't say."),
        ("What did I eat for dinner yesterday?", "I don't have that information, so I don't know."),
    ]
    return [{"text": _ja(q, a) if not q.isascii() else _en(q, a), "category": "abstention"}
            for q, a in pairs]


# ---------------------------------------------------------------------------
# 4) 説明 vs コード 対比ペア
# ---------------------------------------------------------------------------
_EXPLANATIONS_JA = [
    ("Pythonとは？",
     "Pythonは、読みやすさを重視した汎用のプログラミング言語です。短く書けて、データ処理やWebアプリ、機械学習など幅広い用途に使われます。"),
    ("Pythonを説明して",
     "Pythonは、インデントで処理のまとまりを表す、初心者にも扱いやすいプログラミング言語です。"),
    ("HTMLとは？",
     "HTMLは、Webページの構造を記述するためのマークアップ言語です。見出しや段落、リンク、画像などの要素をタグで指定します。"),
    ("HTMLを説明して",
     "HTMLはHyperText Markup Languageの略で、Webページの文章や見出し、リンクの構造をタグで表す言語です。"),
    ("JavaScriptとは？",
     "JavaScriptは、Webページに動きや対話的な処理を加えるためのプログラミング言語です。ブラウザで動作します。"),
    ("HTTPとは？",
     "HTTPは、Webブラウザとサーバーがデータをやり取りするための通信のルールです。"),
    ("APIとは？",
     "APIは、ソフトウェア同士が決められた手順で機能を呼び出し合うための窓口です。"),
    ("macOSとは？",
     "macOSは、AppleがMac向けに提供しているパソコンのオペレーティングシステムです。"),
    ("OSとは？",
     "OSはオペレーティングシステムの略で、ハードウェアとアプリケーションを管理する基本のソフトウェアです。"),
    ("Mambaとは？",
     "Mambaは、状態空間モデルを使って系列の情報を効率よく扱うニューラルネットワークの一種です。"),
    ("JSONとは？",
     "JSONは、データをキーと値の組で表す軽量なテキスト形式です。設定ファイルやデータ交換によく使われます。"),
    ("機械学習とは？",
     "機械学習は、例から規則やパターンを学び、見たことのないデータについて予測や判断を行う手法です。"),
    ("インターネットとは？",
     "インターネットは、世界中のコンピュータを互いにつなぎ、データをやり取りできるようにする仕組みです。"),
    ("SSDとは？",
     "SSDは、半導体メモリにデータを保存する記憶装置で、ハードディスクより読み書きが速いのが特徴です。"),
    ("CPUとは？",
     "CPUは、コンピュータの命令を実行して計算や処理を担う中央処理装置です。"),
    ("電気とは？",
     "電気は、電荷の流れによって生じるエネルギーで、家電や機器を動かすために使われます。"),
    ("日本の四季を説明して",
     "日本には春・夏・秋・冬の四季があります。春は桜、夏は暑さ、秋は紅葉、冬は雪や乾いた空気が特徴です。"),
    ("Gitとは？",
     "Gitは、ファイルの変更履歴を記録して管理するバージョン管理システムです。"),
    ("DNSとは？",
     "DNSは、ドメイン名をIPアドレスに変換するインターネットの仕組みです。"),
    ("RAMとは？",
     "RAMは、コンピュータが作業中のデータを一時的に置く高速な記憶領域です。"),
]
_EXPLANATIONS_EN = [
    ("What is Python?", "Python is a general-purpose programming language known for its readable syntax. It is used for data processing, web applications, automation, and machine learning."),
    ("Explain HTML.", "HTML stands for HyperText Markup Language. It describes the structure of web pages using tags for headings, paragraphs, links, and images."),
    ("What is HTTP?", "HTTP is the protocol that web browsers and servers use to exchange data over the internet."),
    ("What is an API?", "An API is a defined interface that lets one piece of software call functions of another."),
    ("What is macOS?", "macOS is Apple's operating system for Mac computers."),
    ("What is an SSD?", "An SSD is a storage device that keeps data in flash memory and is faster than a hard disk drive."),
    ("What is JSON?", "JSON is a lightweight text format that stores data as key-value pairs and is often used for configuration and data exchange."),
    ("What is machine learning?", "Machine learning is a way of teaching computers to find patterns in examples and make predictions on new data."),
    ("What is the internet?", "The internet is a global network that connects computers so they can exchange data."),
    ("What is a CPU?", "A CPU is the central processing unit that executes instructions and performs calculations."),
    ("What is RAM?", "RAM is a fast temporary memory a computer uses to hold data while working."),
    ("What is DNS?", "DNS is the system that translates domain names into IP addresses on the internet."),
]
_CODE_REQUESTS_JA = [
    ("Pythonでコードを書いて。1と2を足して表示するだけでいい。",
     "```python\nprint(1 + 2)\n```\n1と2を足して 3 を表示します。"),
    ("Pythonで2つの数を足す関数 add を書いてください。",
     "```python\ndef add(a, b):\n    return a + b\n```\n2つの引数 a と b を足した結果を返します。"),
    ("Pythonでリストの数値を合計するコードを書いて。",
     "```python\nnumbers = [1, 2, 3, 4, 5]\nprint(sum(numbers))\n```\nsum() でリストの合計を求めます。"),
    ("HTMLで見出しと段落を作るコードを書いて。",
     "```html\n<h1>見出し</h1>\n<p>これは段落です。</p>\n```\n<h1> が見出し、<p> が段落を表します。"),
    ("Pythonで文字列を逆にするコードを書いて。",
     "```python\ns = \"hello\"\nprint(s[::-1])\n```\nスライス [::-1] で文字列を逆順にします。"),
]
_CODE_REQUESTS_EN = [
    ("Write a Python function named add that adds two numbers.",
     "```python\ndef add(a, b):\n    return a + b\n```\nThe function takes two arguments and returns their sum."),
    ("Write Python code to print the sum of a list.",
     "```python\nnumbers = [1, 2, 3, 4, 5]\nprint(sum(numbers))\n```\nThe sum() function adds up all the numbers in the list."),
    ("Write a simple HTML heading and paragraph.",
     "```html\n<h1>Heading</h1>\n<p>This is a paragraph.</p>\n```\n<h1> creates a heading and <p> creates a paragraph."),
    ("Write a Python function that reverses a string.",
     "```python\ndef reverse_string(s):\n    return s[::-1]\n```\nSlicing with [::-1] returns the string in reverse order."),
]


def _explain_vs_code() -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    for q, a in _EXPLANATIONS_JA:
        out.append({"text": _ja(q, a), "category": "explain_vs_code"})
    for q, a in _EXPLANATIONS_EN:
        out.append({"text": _en(q, a), "category": "explain_vs_code"})
    # 対比が伝わるよう「コードを書いて」系もの同じトピック群に含める
    for q, a in _CODE_REQUESTS_JA:
        out.append({"text": _ja(q, a), "category": "explain_vs_code_code"})
    for q, a in _CODE_REQUESTS_EN:
        out.append({"text": _en(q, a), "category": "explain_vs_code_code"})
    return out


# ---------------------------------------------------------------------------
# 5) 基礎タスク: 四則演算 / 翻訳 / 短い事実 Q&A
# ---------------------------------------------------------------------------
def _arithmetic() -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    # 足し算・引き算・掛け算・割り算 (割り切れるものだけ)
    ops = [
        ("+", lambda a, b: a + b, "足し算"),
        ("-", lambda a, b: a - b, "引き算"),
        ("×", lambda a, b: a * b, "掛け算"),
    ]
    ja_templates = ["{a}{op}{b}を計算して", "{a} {op} {b} はいくつですか？", "{a}{op}{b}は？"]
    en_templates = ["What is {a} {op} {b}?", "Calculate {a} {op} {b}.", "{a} {op} {b} = ?"]
    pairs = [(a, b) for a in list(range(1, 10)) + [10, 12, 15, 20, 25, 50, 100]
             for b in [1, 2, 3, 4, 5, 7, 9, 10, 12, 25]]
    seen = set()
    for a, b in pairs:
        for sym, fn, _name in ops:
            if sym == "-" and a < b:
                continue
            if sym == "×" and (a > 12 or b > 12):
                continue
            key = (a, sym, b)
            if key in seen:
                continue
            seen.add(key)
            res = fn(a, b)
            if len(out) < 90:
                t = ja_templates[len(out) % len(ja_templates)]
                out.append({"text": _ja(t.format(a=a, op=sym, b=b), f"{a} {sym} {b} = {res} です。"),
                            "category": "arithmetic"})
        # 割り算は割り切れる時だけ
        for sym, label in (("÷", "割り算"),):
            if b != 0 and a % b == 0 and a <= 100:
                res = a // b
                key = (a, sym, b)
                if key in seen:
                    continue
                seen.add(key)
                if len(out) < 110:
                    out.append({"text": _ja(f"{a}÷{b}を計算して", f"{a} ÷ {b} = {res} です。"),
                                "category": "arithmetic"})
    # 代表例を先頭に明確に (1+1=2 等)
    head = [
        ("1+1を計算して", "1 + 1 = 2 です。"),
        ("1 + 1 はいくつですか？", "1 + 1 = 2 です。"),
        ("2+3を計算して", "2 + 3 = 5 です。"),
        ("10-4を計算して", "10 - 4 = 6 です。"),
        ("6×7を計算して", "6 × 7 = 42 です。"),
        ("12÷3を計算して", "12 ÷ 3 = 4 です。"),
        ("What is 1+1?", "1 + 1 = 2."),
        ("What is 2 + 3?", "2 + 3 = 5."),
        ("What is 10 - 4?", "10 - 4 = 6."),
        ("What is 6 * 7?", "6 * 7 = 42."),
        ("What is 12 / 3?", "12 / 3 = 4."),
    ]
    out = [{"text": (_ja(q, a) if not q.isascii() else _en(q, a)), "category": "arithmetic"}
           for q, a in head] + out
    return out


def _translation() -> List[Dict[str, str]]:
    table = [
        ("こんにちは", "Hello"), ("ありがとう", "Thank you"), ("ありがとうございます", "Thank you very much"),
        ("おはよう", "Good morning"), ("こんばんは", "Good evening"), ("おやすみなさい", "Good night"),
        ("さようなら", "Goodbye"), ("すみません", "Excuse me"), ("はい", "Yes"), ("いいえ", "No"),
        ("お願いします", "Please"), ("日本", "Japan"), ("東京", "Tokyo"), ("京都", "Kyoto"),
        ("水", "Water"), ("猫", "Cat"), ("犬", "Dog"), ("本", "Book"), ("友達", "Friend"),
        ("先生", "Teacher"), ("学校", "School"), ("家族", "Family"), ("天気", "Weather"),
        ("ありがとうございました", "Thank you very much"), ("いただきます", "Thank you for the meal"),
        ("お金", "Money"), ("時間", "Time"), ("今日", "Today"), ("明日", "Tomorrow"),
        ("昨日", "Yesterday"), ("朝", "Morning"), ("夜", "Night"), ("食べる", "Eat"),
        ("飲む", "Drink"), ("行く", "Go"), ("見る", "See"), ("読む", "Read"),
        ("書く", "Write"), ("聞く", "Listen"), ("話す", "Speak"), ("家", "House"),
    ]
    out: List[Dict[str, str]] = []
    for ja, en in table:
        out.append({"text": _ja(f"{en} を日本語で？", ja), "category": "translation"})
        out.append({"text": _ja(f"「{ja}」を英語で？", en), "category": "translation"})
        out.append({"text": _en(f"What is \"{ja}\" in English?", en), "category": "translation"})
        out.append({"text": _en(f"How do you say \"{en}\" in Japanese?", ja), "category": "translation"})
    # v6.1: 自然な言い回しのばらつき (翻訳が定型反応に偏らないように)
    for ja, en in table[:16]:
        out.append({"text": _ja(f"「{ja}」は英語で何て言う？", en), "category": "translation"})
        out.append({"text": _en(f"Translate \"{ja}\" into English.", en), "category": "translation"})
    # 代表例
    head = [
        ("Hello を日本語で？", "こんにちは"),
        ("英語でこんにちはは？", "Hello"),
        ("「ありがとう」を英語で？", "Thank you"),
        ("Thank you を日本語で？", "ありがとう"),
    ]
    out = [{"text": _ja(q, a), "category": "translation"} for q, a in head] + out
    return out


def _factual_qa() -> List[Dict[str, str]]:
    ja_pairs = [
        ("日本の首都はどこですか？", "日本の首都は東京です。"),
        ("日本の首都はどこ？", "東京です。"),
        ("日本で一番高い山は？", "富士山です。標高は約3776メートルです。"),
        ("日本で一番長い川は？", "信濃川です。"),
        ("水は何度で沸騰しますか？", "ふつうの気圧では約100℃で沸騰します。"),
        ("1年は何日ですか？", "1年は365日です。うるう年は366日です。"),
        ("1日は何時間ですか？", "1日は24時間です。"),
        ("1時間は何分ですか？", "1時間は60分です。"),
        ("地球は何の周りを回っていますか？", "地球は太陽の周りを回っています。"),
        ("太陽系で一番大きい惑星は？", "木星です。"),
        ("日本で一番大きい島は？", "本州です。"),
        ("富士山はどの県にありますか？", "静岡県と山梨県にまたがっています。"),
        ("京都はどの地方にありますか？", "近畿地方にあります。"),
        ("鎌倉幕府はいつ頃成立しましたか？", "12世紀末（一般に1192年頃）に成立したといわれています。"),
        ("日本語の文字には何がありますか？", "ひらがな、カタカナ、漢字があります。"),
        ("Pythonを作ったのは誰ですか？", "グイド・ヴァンロッサムです。"),
    ]
    en_pairs = [
        ("What is the capital of Japan?", "The capital of Japan is Tokyo."),
        ("What is the highest mountain in Japan?", "Mount Fuji is the highest mountain in Japan, at about 3,776 meters."),
        ("At what temperature does water boil?", "At normal atmospheric pressure, water boils at about 100 degrees Celsius."),
        ("How many days are in a year?", "There are 365 days in a year, or 366 in a leap year."),
        ("How many hours are in a day?", "There are 24 hours in a day."),
        ("What does HTML stand for?", "HTML stands for HyperText Markup Language."),
        ("Who created Python?", "Python was created by Guido van Rossum."),
        ("What is the largest planet in the solar system?", "Jupiter is the largest planet in the solar system."),
        ("Which planet do we live on?", "We live on Earth."),
        ("What language is spoken in Japan?", "Japanese is spoken in Japan."),
        ("What is the longest river in Japan?", "The Shinano River is the longest river in Japan."),
        ("Where is Kyoto?", "Kyoto is in the Kansai region of Japan."),
    ]
    out = [{"text": _ja(q, a), "category": "factual_qa"} for q, a in ja_pairs]
    out += [{"text": _en(q, a), "category": "factual_qa"} for q, a in en_pairs]
    # 知識を「文章で説明する」短いセット
    extra_ja = [
        ("京都の四季の特徴を教えて。",
         "京都は春に桜、夏に蒸し暑い日々、秋に紅葉、冬に底冷えする寒さというはっきりした四季があります。"),
        ("東京について一文で説明して。",
         "東京は日本の首都で、政治や経済の中心となる大都市です。"),
    ]
    out += [{"text": _ja(q, a), "category": "factual_qa"} for q, a in extra_ja]
    return out


def iter_practical_examples() -> Iterator[Dict[str, str]]:
    """実用合成 SFT の全例を順に返す (dict: text, category, source)。"""
    builders = [_self_identity, _clarifying, _abstention, _explain_vs_code,
                _arithmetic, _translation, _factual_qa]
    seen = set()
    for fn in builders:
        for item in fn():
            text = item["text"].strip()
            if not text or len(text) < 16 or text in seen:
                continue
            seen.add(text)
            yield {"text": text, "category": item.get("category", "practical"),
                   "source": "practical_sft"}


def build_practical_sft(out_path: str, dry_run: bool = False, verbose: bool = True) -> Dict[str, object]:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    counts: Dict[str, int] = {}
    n = 0
    t0 = datetime.now(timezone.utc).isoformat()
    if not dry_run:
        f = open(out_path, "w", encoding="utf-8")
    else:
        f = None
    try:
        for item in iter_practical_examples():
            counts[item["category"]] = counts.get(item["category"], 0) + 1
            n += 1
            if f is not None:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
    finally:
        if f is not None:
            f.close()
    manifest = {
        "generated_at": t0, "out": os.path.basename(out_path), "dry_run": bool(dry_run),
        "total_docs": n, "categories": counts, "source": "practical_sft",
    }
    if not dry_run:
        with open(os.path.join(os.path.dirname(os.path.abspath(out_path)), "practical_sft_manifest.json"),
                  "w", encoding="utf-8") as mf:
            json.dump(manifest, mf, ensure_ascii=False, indent=2)
            mf.write("\n")
    if verbose:
        print(f"[practical_sft] {n} docs ({counts}) → {out_path}" if not dry_run
              else f"[practical_sft] dry-run: {n} docs ({counts})", flush=True)
    return manifest


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="孤雲LLM v6 高品質・実用合成 SFT セット生成")
    p.add_argument("--out", default=os.path.join("data", "sft", "practical_sft.jsonl"))
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)
    build_practical_sft(args.out, dry_run=args.dry_run, verbose=not args.quiet)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
