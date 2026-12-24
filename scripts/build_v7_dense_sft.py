#!/usr/bin/env python3
"""孤雲LLM v7 — 10 分予算向け「超高密度」合成 SFT データセット生成。

``scripts/prepare_sft.py`` から自動統合され（``--include-v7-dense`` 既定 on）、
単体でも JSONL を書き出せます（``python scripts/build_v7_dense_sft.py --out data/sft/v7_dense_sft.jsonl``）。

方針: **プログラム生成＋厳選ペア** で、短時間の学習でも確実に効く高密度データを作る。
  1. knowledge_qa  : 国名・首都・都道府県庁所在地・化学式・元素記号・科学/歴史/文化の基本・用語定義
                     （多様な言い回しバリエーション付きで 1,000 件超）
  2. math_step     : 四則演算・括弧・分数・小数・割合・一次方程式・数列・簡単な文章題を
                     ルールベースで正確に自動生成（短い過程付き・1,500 件超）
  3. greeting_chat : 短い挨拶・雑談・相槌（1〜2 文完結）
  4. abstention    : 「分かりません。」「その質問には答えられません。」と短く止める例
                     （マイナーな質問・未来予測・存在しない事柄。長文捏造を直接抑える）
  5. format_task   : 要約・箇条書き変換・言い換え・タグ抽出（フォーマット固定タスク）
  6. translation   : 日本語⇔英語の対訳（日英集中・韓中は 10 分予算を圧迫しないよう最小限）

出力形式は ``kouun.data.format_qa`` / ``chat.py`` と一致:
  日本語 ``## 指示\\\\n<q>\\\\n## 回答\\\\n<a>`` / 英語 ``## Instruction\\\\n<q>\\\\n## Response\\\\n<a>``
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from datetime import datetime, timezone
from fractions import Fraction
from typing import Dict, Iterator, List, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from kouun.data import format_qa  # noqa: E402

DEFAULT_SEED = 20261224


def _qa(q: str, a: str) -> str:
    return format_qa(q, a)


# ---------------------------------------------------------------------------
# 1) 基礎知識 QA (世界の国・首都 / 都道府県 / 化学式 / 元素 / 科学・歴史・文化 / 用語定義)
# ---------------------------------------------------------------------------
#: (日本語国名, 日本語首都, 英語国名, 英語首都)
_CAPITALS: List[Tuple[str, str, str, str]] = [
    ("日本", "東京", "Japan", "Tokyo"),
    ("アメリカ", "ワシントンD.C.", "the United States", "Washington, D.C."),
    ("イギリス", "ロンドン", "the United Kingdom", "London"),
    ("フランス", "パリ", "France", "Paris"),
    ("ドイツ", "ベルリン", "Germany", "Berlin"),
    ("イタリア", "ローマ", "Italy", "Rome"),
    ("スペイン", "マドリード", "Spain", "Madrid"),
    ("ポルトガル", "リスボン", "Portugal", "Lisbon"),
    ("オランダ", "アムステルダム", "the Netherlands", "Amsterdam"),
    ("ベルギー", "ブリュッセル", "Belgium", "Brussels"),
    ("スイス", "ベルン", "Switzerland", "Bern"),
    ("オーストリア", "ウィーン", "Austria", "Vienna"),
    ("スウェーデン", "ストックホルム", "Sweden", "Stockholm"),
    ("ノルウェー", "オスロ", "Norway", "Oslo"),
    ("デンマーク", "コペンハーゲン", "Denmark", "Copenhagen"),
    ("フィンランド", "ヘルシンキ", "Finland", "Helsinki"),
    ("アイスランド", "レイキャビク", "Iceland", "Reykjavik"),
    ("アイルランド", "ダブリン", "Ireland", "Dublin"),
    ("ポーランド", "ワルシャワ", "Poland", "Warsaw"),
    ("チェコ", "プラハ", "the Czech Republic", "Prague"),
    ("ハンガリー", "ブダペスト", "Hungary", "Budapest"),
    ("ギリシャ", "アテネ", "Greece", "Athens"),
    ("ロシア", "モスクワ", "Russia", "Moscow"),
    ("トルコ", "アンカラ", "Turkey", "Ankara"),
    ("中国", "北京", "China", "Beijing"),
    ("韓国", "ソウル", "South Korea", "Seoul"),
    ("北朝鮮", "平壌", "North Korea", "Pyongyang"),
    ("モンゴル", "ウランバートル", "Mongolia", "Ulaanbaatar"),
    ("インド", "ニューデリー", "India", "New Delhi"),
    ("パキスタン", "イスラマバード", "Pakistan", "Islamabad"),
    ("バングラデシュ", "ダッカ", "Bangladesh", "Dhaka"),
    ("ネパール", "カトマンズ", "Nepal", "Kathmandu"),
    ("タイ", "バンコク", "Thailand", "Bangkok"),
    ("ベトナム", "ハノイ", "Vietnam", "Hanoi"),
    ("フィリピン", "マニラ", "the Philippines", "Manila"),
    ("インドネシア", "ジャカルタ", "Indonesia", "Jakarta"),
    ("マレーシア", "クアラルンプール", "Malaysia", "Kuala Lumpur"),
    ("ミャンマー", "ネピドー", "Myanmar", "Naypyidaw"),
    ("カンボジア", "プノンペン", "Cambodia", "Phnom Penh"),
    ("ラオス", "ビエンチャン", "Laos", "Vientiane"),
    ("オーストラリア", "キャンベラ", "Australia", "Canberra"),
    ("ニュージーランド", "ウェリントン", "New Zealand", "Wellington"),
    ("カナダ", "オタワ", "Canada", "Ottawa"),
    ("メキシコ", "メキシコシティ", "Mexico", "Mexico City"),
    ("ブラジル", "ブラジリア", "Brazil", "Brasilia"),
    ("アルゼンチン", "ブエノスアイレス", "Argentina", "Buenos Aires"),
    ("チリ", "サンティアゴ", "Chile", "Santiago"),
    ("ペルー", "リマ", "Peru", "Lima"),
    ("コロンビア", "ボゴタ", "Colombia", "Bogota"),
    ("ベネズエラ", "カラカス", "Venezuela", "Caracas"),
    ("キューバ", "ハバナ", "Cuba", "Havana"),
    ("エジプト", "カイロ", "Egypt", "Cairo"),
    ("モロッコ", "ラバト", "Morocco", "Rabat"),
    ("アルジェリア", "アルジェ", "Algeria", "Algiers"),
    ("チュニジア", "チュニス", "Tunisia", "Tunis"),
    ("ナイジェリア", "アブジャ", "Nigeria", "Abuja"),
    ("ケニア", "ナイロビ", "Kenya", "Nairobi"),
    ("エチオピア", "アディスアベバ", "Ethiopia", "Addis Ababa"),
    ("ガーナ", "アクラ", "Ghana", "Accra"),
    ("南アフリカ", "プレトリア", "South Africa", "Pretoria"),
    ("サウジアラビア", "リヤド", "Saudi Arabia", "Riyadh"),
    ("イラン", "テヘラン", "Iran", "Tehran"),
    ("イラク", "バグダッド", "Iraq", "Baghdad"),
    ("イスラエル", "エルサレム", "Israel", "Jerusalem"),
    ("アラブ首長国連邦", "アブダビ", "the United Arab Emirates", "Abu Dhabi"),
    ("カタール", "ドーハ", "Qatar", "Doha"),
    ("カザフスタン", "アスタナ", "Kazakhstan", "Astana"),
    ("ウズベキスタン", "タシュケント", "Uzbekistan", "Tashkent"),
    ("ウクライナ", "キーウ", "Ukraine", "Kyiv"),
    ("ルーマニア", "ブカレスト", "Romania", "Bucharest"),
    ("ブルガリア", "ソフィア", "Bulgaria", "Sofia"),
    ("クロアチア", "ザグレブ", "Croatia", "Zagreb"),
    ("セルビア", "ベオグラード", "Serbia", "Belgrade"),
    ("スロバキア", "ブラチスラバ", "Slovakia", "Bratislava"),
    ("スロベニア", "リュブリャナ", "Slovenia", "Ljubljana"),
    ("リトアニア", "ビルニュス", "Lithuania", "Vilnius"),
    ("ラトビア", "リガ", "Latvia", "Riga"),
    ("エストニア", "タリン", "Estonia", "Tallinn"),
]

#: (都道府県, 庁所在地, 庁の種類)
_PREF_CAPITALS: List[Tuple[str, str, str]] = [
    ("北海道", "札幌市", "道庁所在地"), ("青森県", "青森市", "県庁所在地"), ("岩手県", "盛岡市", "県庁所在地"),
    ("宮城県", "仙台市", "県庁所在地"), ("秋田県", "秋田市", "県庁所在地"), ("山形県", "山形市", "県庁所在地"),
    ("福島県", "福島市", "県庁所在地"), ("茨城県", "水戸市", "県庁所在地"), ("栃木県", "宇都宮市", "県庁所在地"),
    ("群馬県", "前橋市", "県庁所在地"), ("埼玉県", "さいたま市", "県庁所在地"), ("千葉県", "千葉市", "県庁所在地"),
    ("東京都", "新宿区", "都庁所在地"), ("神奈川県", "横浜市", "県庁所在地"), ("新潟県", "新潟市", "県庁所在地"),
    ("富山県", "富山市", "県庁所在地"), ("石川県", "金沢市", "県庁所在地"), ("福井県", "福井市", "県庁所在地"),
    ("山梨県", "甲府市", "県庁所在地"), ("長野県", "長野市", "県庁所在地"), ("岐阜県", "岐阜市", "県庁所在地"),
    ("静岡県", "静岡市", "県庁所在地"), ("愛知県", "名古屋市", "県庁所在地"), ("三重県", "津市", "県庁所在地"),
    ("滋賀県", "大津市", "県庁所在地"), ("京都府", "京都市", "府庁所在地"), ("大阪府", "大阪市", "府庁所在地"),
    ("兵庫県", "神戸市", "県庁所在地"), ("奈良県", "奈良市", "県庁所在地"), ("和歌山県", "和歌山市", "県庁所在地"),
    ("鳥取県", "鳥取市", "県庁所在地"), ("島根県", "松江市", "県庁所在地"), ("岡山県", "岡山市", "県庁所在地"),
    ("広島県", "広島市", "県庁所在地"), ("山口県", "山口市", "県庁所在地"), ("徳島県", "徳島市", "県庁所在地"),
    ("香川県", "高松市", "県庁所在地"), ("愛媛県", "松山市", "県庁所在地"), ("高知県", "高知市", "県庁所在地"),
    ("福岡県", "福岡市", "県庁所在地"), ("佐賀県", "佐賀市", "県庁所在地"), ("長崎県", "長崎市", "県庁所在地"),
    ("熊本県", "熊本市", "県庁所在地"), ("大分県", "大分市", "県庁所在地"), ("宮崎県", "宮崎市", "県庁所在地"),
    ("鹿児島県", "鹿児島市", "県庁所在地"), ("沖縄県", "那覇市", "県庁所在地"),
]

#: (日本語名, 化学式)
_CHEM_FORMULAS: List[Tuple[str, str]] = [
    ("水", "H₂O"), ("二酸化炭素", "CO₂"), ("酸素", "O₂"), ("窒素", "N₂"), ("水素", "H₂"),
    ("食塩", "NaCl"), ("アンモニア", "NH₃"), ("メタン", "CH₄"), ("エタノール", "C₂H₅OH"),
    ("硫酸", "H₂SO₄"), ("塩酸", "HCl"), ("硝酸", "HNO₃"), ("水酸化ナトリウム", "NaOH"),
    ("炭酸カルシウム", "CaCO₃"), ("ブドウ糖", "C₆H₁₂O₆"), ("オゾン", "O₃"), ("一酸化炭素", "CO"),
    ("二酸化硫黄", "SO₂"), ("過酸化水素", "H₂O₂"), ("酢酸", "CH₃COOH"), ("アセチレン", "C₂H₂"),
    ("プロパン", "C₃H₈"), ("ブタン", "C₄H₁₀"), ("ベンゼン", "C₆H₆"), ("硫化水素", "H₂S"),
    ("酸化鉄", "Fe₂O₃"), ("二酸化窒素", "NO₂"), ("塩化水素", "HCl"), ("炭酸水素ナトリウム", "NaHCO₃"),
    ("硫酸銅", "CuSO₄"), ("塩化カルシウム", "CaCl₂"), ("酸化カルシウム", "CaO"),
]

#: (元素名, 元素記号)
_ELEMENTS: List[Tuple[str, str]] = [
    ("水素", "H"), ("炭素", "C"), ("窒素", "N"), ("酸素", "O"), ("ナトリウム", "Na"),
    ("マグネシウム", "Mg"), ("アルミニウム", "Al"), ("ケイ素", "Si"), ("リン", "P"), ("硫黄", "S"),
    ("塩素", "Cl"), ("カリウム", "K"), ("カルシウム", "Ca"), ("鉄", "Fe"), ("銅", "Cu"),
    ("亜鉛", "Zn"), ("銀", "Ag"), ("スズ", "Sn"), ("金", "Au"), ("鉛", "Pb"),
    ("ヘリウム", "He"), ("フッ素", "F"), ("アルゴン", "Ar"), ("マンガン", "Mn"), ("ニッケル", "Ni"),
]

#: (質問, 回答) の科学・歴史・文化の基本
_BASIC_FACTS: List[Tuple[str, str]] = [
    ("1年は何日？", "365日です。"),
    ("1時間は何分？", "60分です。"),
    ("1分は何秒？", "60秒です。"),
    ("1日は何時間？", "24時間です。"),
    ("水が氷になる温度は？", "0℃です。"),
    ("水が沸騰する温度は？", "100℃です。"),
    ("太陽は恒星ですか、惑星ですか？", "恒星です。"),
    ("地球は恒星ですか、惑星ですか？", "惑星です。"),
    ("地球の衛星は何？", "月です。"),
    ("太陽系で最も大きな惑星は？", "木星です。"),
    ("太陽系で最も太陽に近い惑星は？", "水星です。"),
    ("光は1秒間に約何km進む？", "約30万kmです。"),
    ("音が空気中を伝わる速さは約何m/s？", "約340m/sです。"),
    ("大気の約78%を占める気体は？", "窒素です。"),
    ("大気の約21%を占める気体は？", "酸素です。"),
    ("二酸化炭素を吸って酸素を出す働きは？", "光合成です。"),
    ("植物が光合成に使う気体は？", "二酸化炭素です。"),
    ("血液を体中に運ぶ器官は？", "心臓です。"),
    ("からだの最も大きな臓器は？", "皮膚です。"),
    ("成人の骨の数は約何本？", "約200本です。"),
    ("血液をろ過する臓器は？", "腎臓です。"),
    ("消化液を出す大きな臓器は？", "肝臓です。"),
    ("明治維新が起きたのは何年？", "1868年です。"),
    ("第二次世界大戦が終わったのは何年？", "1945年です。"),
    ("東京オリンピックが初めて開かれたのは何年？", "1964年です。"),
    ("大阪万博が開かれたのは何年？", "1970年です。"),
    ("関ヶ原の戦いが起きたのは何年？", "1600年です。"),
    ("応仁の乱が始まったのは何年？", "1467年です。"),
    ("源氏物語を書いたのは誰？", "紫式部です。"),
    ("枕草子を書いたのは誰？", "清少納言です。"),
    ("古事記がつくられた時代は？", "奈良時代です。"),
    ("日本国憲法が施行されたのは何年？", "1947年です。"),
    ("鎌倉幕府を開いたのは誰？", "源頼朝です。"),
    ("江戸幕府を開いたのは誰？", "徳川家康です。"),
    ("俳句の音の数は？", "五・七・五です。"),
    ("短歌の音の数は？", "五・七・五・七・七です。"),
    ("日本の一番高い山は？", "富士山です。"),
    ("富士山の高さは？", "3776mです。"),
    ("日本で最も長い川は？", "信濃川です。"),
    ("日本で最も大きい湖は？", "琵琶湖です。"),
    ("日本の面積が最も大きい都道府県は？", "北海道です。"),
    ("日本の人口が最も多い都道府県は？", "東京都です。"),
    ("円の面積を求める公式は？", "半径 × 半径 × 円周率です。"),
    ("三角形の面積を求める公式は？", "底辺 × 高さ ÷ 2 です。"),
    ("長方形の面積を求める公式は？", "たて × よこです。"),
    ("速さを求める公式は？", "道のり ÷ 時間です。"),
    ("濃度を求める公式は？", "溶質の量 ÷ 溶液の量 × 100 です。"),
    ("1kgは何g？", "1000gです。"),
    ("1kmは何m？", "1000mです。"),
    ("1mは何cm？", "100cmです。"),
    ("1Lは何mL？", "1000mLです。"),
    ("1ダースは何個？", "12個です。"),
    ("英語で「ありがとう」は？", "Thank you です。"),
    ("英語で「おはよう」は？", "Good morning です。"),
    ("英語で「こんにちは」は？", "Hello です。"),
    ("英語で「さようなら」は？", "Goodbye です。"),
    ("英語で「ごめんなさい」は？", "I'm sorry です。"),
    ("日本で一番高いビルは？", "麻布台ヒルズ森JPタワーです。"),
    ("ノーベル賞は何の分野である？", "物理学、化学、生理学・医学、文学、平和、経済学です。"),
    ("サッカーの1チームは何人？", "11人です。"),
    ("野球の1チームは何人？", "9人です。"),
    ("オリンピックは何年に1回開かれる？", "4年に1回です。"),
    ("成人は何歳から？", "18歳からです。"),
    ("選挙で投票できるのは何歳から？", "18歳からです。"),
    ("1週間は何日？", "7日です。"),
    ("曜日を順に言うと？", "月曜日、火曜日、水曜日、木曜日、金曜日、土曜日、日曜日です。"),
    ("四季を順に言うと？", "春、夏、秋、冬です。"),
    ("北を向いたとき右はどちらの方角？", "東です。"),
    ("北を向いたとき左はどちらの方角？", "西です。"),
    ("南を向いたとき後ろはどちらの方角？", "北です。"),
]

#: (用語, 定義) の短い用語定義
_TERMS: List[Tuple[str, str]] = [
    ("CPU", "中央処理装置のことです。コンピュータの計算や制御を行います。"),
    ("GPU", "画像処理装置のことです。画像処理や並列計算を得意とします。"),
    ("RAM", "データを一時的に置いておく主記憶装置のことです。"),
    ("ROM", "書き込みができない、またはほとんど変わらない記憶装置のことです。"),
    ("SSD", "フラッシュメモリを使った高速な記憶装置のことです。"),
    ("HDD", "磁気ディスクにデータを記録する記憶装置のことです。"),
    ("OS", "コンピュータ全体を管理し、アプリを動かす基本ソフトのことです。"),
    ("API", "ソフト同士が機能を呼び出し合うための窓口のことです。"),
    ("URL", "インターネット上のページやファイルの場所を表す文字列のことです。"),
    ("HTTP", "Webページの送受信に使われる通信の決まりのことです。"),
    ("HTTPS", "HTTPを暗号化して安全にした通信の決まりのことです。"),
    ("HTML", "Webページの構造を作るためのマークアップ言語のことです。"),
    ("CSS", "Webページの見た目やレイアウトを指定する言語のことです。"),
    ("JSON", "キーと値の組でデータを表すテキスト形式のことです。"),
    ("SQL", "データベースを操作するための問い合わせ言語のことです。"),
    ("AI", "人工知能のことです。人の知的な働きをコンピュータで真似る技術です。"),
    ("LLM", "大規模言語モデルのことです。大量のテキストから言葉の並びを学びます。"),
    ("Wi-Fi", "ケーブルなしで機器をネットワークにつなぐ無線通信の方式のことです。"),
    ("LAN", "限られた範囲のネットワークのことです。"),
    ("VPN", "暗号化されたトンネルで安全につなぐ仮想専用回線のことです。"),
    ("DNS", "ドメイン名をIPアドレスに変換する仕組みのことです。"),
    ("Python", "読みやすい文法が特徴のプログラミング言語のことです。"),
    ("JavaScript", "Webページに動きをつけるためのプログラミング言語のことです。"),
    ("Git", "ファイルの変更履歴を管理するバージョン管理システムのことです。"),
    ("ピクセル", "画像を構成する最小の点のことです。"),
    ("ビット", "0か1かで表される情報の最小単位のことです。"),
    ("バイト", "8ビットをまとめたデータの単位のことです。"),
    ("解像度", "画像や画面のきめ細かさを表す度合いのことです。"),
    ("アルゴリズム", "問題を解くための手順や計算方法のことです。"),
    ("データベース", "データを整理して保存し、検索しやすくした仕組みのことです。"),
    ("クラウド", "ネットワーク越しに使うコンピュータ資源やサービスのことです。"),
    ("オープンソース", "ソースコードが公開され、誰でも自由に使えるソフトウェアのことです。"),
    ("キャッシュ", "よく使うデータを近くに置いて高速化する仕組みのことです。"),
    ("並列処理", "複数の処理を同時に進めることです。"),
    ("ビッグデータ", "通常の方法では扱いにくいほど大量で多様なデータのことです。"),
    ("機械学習", "データから規則やパターンを学ぶ技術のことです。"),
    ("ニューラルネットワーク", "脳の神経回路を参考にした計算モデルのことです。"),
    ("トークン", "言語モデルが扱う文字や単語の最小の単位のことです。"),
    ("光合成", "植物が光を使って水と二酸化炭素から養分を作る働きのことです。"),
    ("民主主義", "国民が主権を持ち、代表を選んで政治を行う仕組みのことです。"),
    ("憲法", "国の基本となる最高法規のことです。"),
    ("条約", "国と国との間で結ばれる取り決めのことです。"),
    ("為替", "異なる通貨を交換する仕組みのことです。"),
    ("インフレ", "物価が上がり、お金の価値が下がることです。"),
    ("デフレ", "物価が下がり続けることです。"),
    ("税金", "国や地方公共団体に納めるお金のことです。"),
]

#: 用語定義の多言語/表記ゆれ
_TERM_VARIANTS = ("{t}とは？", "{t}って何？", "{t}を説明して。", "{t}とは何ですか？")


def _knowledge_qa(emit) -> None:
    ja_cap_variants = ("{c}の首都は？", "{c}の首都はどこ？", "{c}の首都はどこですか？", "{c}の首都を教えて。", "{c}の首都は何ですか？")
    for ja_c, ja_cap, en_c, en_cap in _CAPITALS:
        for tmpl in ja_cap_variants:
            emit("knowledge_qa", "capital", _qa(tmpl.format(c=ja_c), f"{ja_cap}です。"))
        emit("knowledge_qa", "capital", _qa(f"What is the capital of {en_c}?", f"The capital of {en_c} is {en_cap}."))
        emit("knowledge_qa", "capital", _qa(f"Capital of {en_c}?", f"{en_cap}."))
    for pref, cap, kind in _PREF_CAPITALS:
        emit("knowledge_qa", "prefecture", _qa(f"{pref}の{kind}は？", f"{cap}です。"))
        emit("knowledge_qa", "prefecture", _qa(f"{pref}の{kind}はどこ？", f"{cap}です。"))
    for name, formula in _CHEM_FORMULAS:
        emit("knowledge_qa", "chemistry", _qa(f"{name}の化学式は？", f"{formula}です。"))
        emit("knowledge_qa", "chemistry", _qa(f"{name}を化学式で表すと？", f"{formula}です。"))
    for name, sym in _ELEMENTS:
        emit("knowledge_qa", "element", _qa(f"{name}の元素記号は？", f"{sym}です。"))
        emit("knowledge_qa", "element", _qa(f"元素記号{sym}は何の元素？", f"{name}です。"))
    for q, a in _BASIC_FACTS:
        emit("knowledge_qa", "basic_fact", _qa(q, a))
    for term, definition in _TERMS:
        if not definition:
            continue
        for tmpl in _TERM_VARIANTS:
            emit("knowledge_qa", "term", _qa(tmpl.format(t=term), definition))


# ---------------------------------------------------------------------------
# 2) 数学・論理の「短い過程付き」データ (ルールベースで正確に自動生成)
# ---------------------------------------------------------------------------
def _gcd(a: int, b: int) -> int:
    while b:
        a, b = b, a % b
    return abs(a)


def _frac_str(n: int, d: int) -> str:
    f = Fraction(n, d)
    if f.denominator == 1:
        return str(f.numerator)
    return f"{f.numerator}/{f.denominator}"


def _fmt_number(x: float) -> str:
    """小数の不要な末尾 0 を落として短く表す (0.2, 1.5, 12 等)。"""
    s = f"{x:.4f}".rstrip("0").rstrip(".")
    return s if s not in ("-0", "") else "0"


def _math_arith(rng: random.Random, emit) -> None:
    # 足し算 260
    for _ in range(260):
        a, b = rng.randint(1, 500), rng.randint(1, 500)
        q = rng.choice((f"{a} + {b} は？", f"{a} + {b} を計算して。", f"{a} + {b} はいくつ？"))
        emit("math_step", "add", _qa(q, f"{a} + {b} = {a + b} です。"))
    # 引き算 210
    for _ in range(210):
        a = rng.randint(20, 600)
        b = rng.randint(1, a - 1)
        q = rng.choice((f"{a} - {b} は？", f"{a} - {b} を計算して。", f"{a} - {b} はいくつ？"))
        emit("math_step", "sub", _qa(q, f"{a} - {b} = {a - b} です。"))
    # 掛け算 230
    for _ in range(230):
        a, b = rng.randint(2, 99), rng.randint(2, 20)
        q = rng.choice((f"{a} × {b} は？", f"{a} × {b} を計算して。", f"{a} × {b} はいくつ？"))
        emit("math_step", "mul", _qa(q, f"{a} × {b} = {a * b} です。"))
    # 割り算 (割り切れる) 130
    for _ in range(130):
        b, c = rng.randint(2, 20), rng.randint(2, 30)
        a = b * c
        q = rng.choice((f"{a} ÷ {b} は？", f"{a} ÷ {b} を計算して。", f"{a} ÷ {b} はいくつ？"))
        emit("math_step", "div", _qa(q, f"{a} ÷ {b} = {c} です。"))


def _math_mixed(rng: random.Random, emit) -> None:
    for _ in range(100):
        kind = rng.randint(0, 2)
        if kind == 0:
            a, b, c = rng.randint(2, 12), rng.randint(2, 12), rng.randint(2, 9)
            emit("math_step", "mixed", _qa(f"({a} + {b}) × {c} は？",
                                          f"({a} + {b}) = {a + b}、{a + b} × {c} = {(a + b) * c} です。"))
        elif kind == 1:
            a, b, c = rng.randint(2, 20), rng.randint(2, 12), rng.randint(1, 30)
            emit("math_step", "mixed", _qa(f"{a} × {b} + {c} は？",
                                          f"{a} × {b} = {a * b}、{a * b} + {c} = {a * b + c} です。"))
        else:
            a, b, c = rng.randint(1, 30), rng.randint(2, 12), rng.randint(2, 12)
            emit("math_step", "mixed", _qa(f"{a} + {b} × {c} は？",
                                          f"{b} × {c} = {b * c}、{a} + {b * c} = {a + b * c} です。"))


def _math_fraction(rng: random.Random, emit) -> None:
    # 同じ分母の足し算 50
    for _ in range(50):
        d = rng.choice((3, 4, 5, 6, 7, 8, 9, 10))
        a, c = rng.randint(1, d - 1), rng.randint(1, d - 1)
        n = a + c
        g = _gcd(n, d)
        if g > 1:
            ans = f"{a}/{d} + {c}/{d} = {n}/{d} = {(n // g)}/{d // g} です。"
        else:
            ans = f"{a}/{d} + {c}/{d} = {n}/{d} です。"
        emit("math_step", "fraction", _qa(f"{a}/{d} + {c}/{d} は？", ans))
    # 通分の足し算 60
    for _ in range(60):
        b, d = rng.sample((2, 3, 4, 5, 6, 8, 10), 2)
        a, c = rng.randint(1, b - 1), rng.randint(1, d - 1)
        f = Fraction(a, b) + Fraction(c, d)
        L = b * d // _gcd(b, d)
        A, C = a * (L // b), c * (L // d)
        s_num = A + C
        if f.denominator == L:
            ans = f"通分すると {A}/{L} + {C}/{L} = {s_num}/{L} です。"
        else:
            ans = f"通分すると {A}/{L} + {C}/{L} = {s_num}/{L} = {_frac_str(s_num, L)} です。"
        emit("math_step", "fraction", _qa(f"{a}/{b} + {c}/{d} は？", ans))
    # 掛け算 50
    for _ in range(50):
        a, b, c, d = rng.randint(1, 5), rng.randint(2, 9), rng.randint(1, 5), rng.randint(2, 9)
        f = Fraction(a, b) * Fraction(c, d)
        emit("math_step", "fraction", _qa(
            f"{a}/{b} × {c}/{d} は？",
            f"{a} × {c} = {a * c}、{b} × {d} = {b * d} なので {a * c}/{b * d} = {_frac_str(f.numerator, f.denominator)} です。"))


def _math_decimal(rng: random.Random, emit) -> None:
    for _ in range(80):
        a, b = rng.randint(10, 999) / 10, rng.randint(10, 999) / 10
        s = f"{_fmt_number(a)} + {_fmt_number(b)} は？"
        emit("math_step", "decimal", _qa(s, f"{_fmt_number(a)} + {_fmt_number(b)} = {_fmt_number(a + b)} です。"))
    for _ in range(40):
        a = rng.randint(30, 999) / 10
        b = rng.randint(10, int(a * 10) - 1) / 10
        emit("math_step", "decimal", _qa(
            f"{_fmt_number(a)} - {_fmt_number(b)} は？",
            f"{_fmt_number(a)} - {_fmt_number(b)} = {_fmt_number(a - b)} です。"))
    for _ in range(40):
        a = rng.randint(10, 200) / 10
        c = rng.randint(2, 9)
        emit("math_step", "decimal", _qa(
            f"{_fmt_number(a)} × {c} は？",
            f"{_fmt_number(a)} × {c} = {_fmt_number(a * c)} です。"))


def _math_percent(rng: random.Random, emit) -> None:
    pcts = (5, 10, 15, 20, 25, 30, 40, 50, 75)
    for _ in range(200):
        base = rng.randint(1, 20) * 100
        pct = rng.choice(pcts)
        mult = _fmt_number(pct / 100.0)
        res = base * pct // 100
        if rng.random() < 0.65:
            emit("math_step", "percent", _qa(
                f"{base}の{pct}%は？", f"{base} × {mult} = {res} です。"))
        else:
            emit("math_step", "percent", _qa(
                f"{base}円の{pct}%は何円？", f"{base} × {mult} = {res}円です。"))


def _math_equation(rng: random.Random, emit) -> None:
    for _ in range(50):
        a, x = rng.randint(1, 50), rng.randint(1, 50)
        b = a + x
        emit("math_step", "equation", _qa(
            f"x + {a} = {b} のとき x は？", f"x = {b} - {a} = {x} です。"))
    for _ in range(50):
        a, x = rng.randint(1, 50), rng.randint(1, 50)
        b = x - a
        emit("math_step", "equation", _qa(
            f"x - {a} = {b} のとき x は？", f"x = {b} + {a} = {x} です。"))
    for _ in range(50):
        a, x = rng.randint(2, 12), rng.randint(1, 20)
        b = a * x
        emit("math_step", "equation", _qa(
            f"{a}x = {b} のとき x は？", f"x = {b} ÷ {a} = {x} です。"))
    for _ in range(50):
        a, x, c = rng.randint(2, 9), rng.randint(1, 15), rng.randint(1, 30)
        d = a * x + c
        emit("math_step", "equation", _qa(
            f"{a}x + {c} = {d} のとき x は？",
            f"{a}x = {d} - {c} = {d - c}、x = {d - c} ÷ {a} = {x} です。"))


def _math_sequence(rng: random.Random, emit) -> None:
    for _ in range(70):
        start, diff = rng.randint(1, 20), rng.randint(2, 9)
        seq = [start + diff * i for i in range(5)]
        emit("math_step", "sequence", _qa(
            f"{', '.join(map(str, seq[:4]))}, … 次に来る数は？",
            f"{seq[4]}です。{diff}ずつ増えています。"))
    for _ in range(30):
        start, ratio = rng.randint(1, 3), rng.choice((2, 3))
        seq = [start * (ratio ** i) for i in range(5)]
        emit("math_step", "sequence", _qa(
            f"{', '.join(map(str, seq[:4]))}, … 次に来る数は？",
            f"{seq[4]}です。{ratio}倍ずつ増えています。"))


def _math_puzzle(rng: random.Random, emit) -> None:
    for _ in range(25):
        a, b = rng.randint(2, 20), rng.randint(1, 15)
        emit("math_step", "word_problem", _qa(
            f"りんごが{a}個あります。{b}個もらうと全部でいくつ？", f"{a} + {b} = {a + b}個です。"))
    for _ in range(25):
        a = rng.randint(5, 30)
        b = rng.randint(1, a - 1)
        emit("math_step", "word_problem", _qa(
            f"キャンディが{a}個あります。{b}個食べると残りはいくつ？", f"{a} - {b} = {a - b}個です。"))
    for _ in range(25):
        a, b = rng.randint(50, 500), rng.randint(2, 12)
        emit("math_step", "word_problem", _qa(
            f"1本{a}円のペンを{b}本買うと代金はいくら？", f"{a} × {b} = {a * b}円です。"))
    for _ in range(25):
        b, c = rng.randint(2, 9), rng.randint(2, 15)
        a = b * c
        emit("math_step", "word_problem", _qa(
            f"{a}個のあめを{b}人で同じ数ずつ分けると1人何個？", f"{a} ÷ {b} = {c}個です。"))
    for _ in range(20):
        a, b = rng.randint(10, 60), rng.randint(2, 8)
        emit("math_step", "word_problem", _qa(
            f"時速{a}kmで{b}時間進むと何km？", f"{a} × {b} = {a * b}kmです。"))


# ---------------------------------------------------------------------------
# 3) 短い挨拶・雑談・相槌 (1〜2 文完結)
# ---------------------------------------------------------------------------
_GREETINGS: List[Tuple[str, str]] = [
    ("おはよう", "おはようございます。今日もいい一日にしましょう。"),
    ("おはようございます", "おはようございます。今日も元気にいきましょう。"),
    ("こんにちは", "こんにちは。いい天気ですね。"),
    ("こんばんは", "こんばんは。今日はどうでしたか？"),
    ("おやすみ", "おやすみなさい。また明日。"),
    ("おやすみなさい", "おやすみなさい。ゆっくり休んでください。"),
    ("ただいま", "おかえりなさい。少し休みますか？"),
    ("いってきます", "いってらっしゃい。気をつけて。"),
    ("いってらっしゃい", "ありがとう。いってきます。"),
    ("疲れた", "お疲れさまです。少し休んでくださいね。"),
    ("疲れました", "お疲れさまです。今日はゆっくり休んでください。"),
    ("ありがとう", "どういたしまして。"),
    ("ありがとうございます", "どういたしまして。お役に立てて嬉しいです。"),
    ("ごめんね", "大丈夫ですよ。気にしないでください。"),
    ("すみません", "いえいえ、大丈夫です。"),
    ("元気？", "元気ですよ。あなたはどうですか？"),
    ("元気ですか？", "元気です。今日もいい感じです。"),
    ("ちょっと聞いて", "はい、どうぞ。"),
    ("聞いてもいい？", "はい、どうぞ。なんですか？"),
    ("暇だね", "そうですね。何か話しましょうか。"),
    ("ひま", "そうですね。雑談でもしましょうか。"),
    ("すごい", "ありがとうございます。"),
    ("なるほど", "そうなんです。"),
    ("へえ", "そうなんですよ。"),
    ("そうだね", "そうですよね。"),
    ("たしかに", "そうですよね。"),
    ("了解", "はい、わかりました。"),
    ("わかった", "はい、了解です。"),
    ("わからない", "どこが分かりにくいか教えてください。"),
    ("分からない", "どこが分からないか、もう少し教えてください。"),
    ("どうしよう", "何が困っているか教えてください。一緒に考えます。"),
    ("助かった", "よかったです。また何かあれば言ってください。"),
    ("助かったよ", "よかったです。いつでもどうぞ。"),
    ("楽しい", "いいですね。"),
    ("嬉しい", "それはよかったです。"),
    ("悲しい", "つらい気持ちを話してくれてありがとう。少し休んでくださいね。"),
    ("眠い", "お疲れさまです。少し休みましょうか。"),
    ("お腹すいた", "何か食べたいものはありますか？"),
    ("おなかすいた", "何か食べましょうか。"),
    ("ありがと", "どういたしまして。"),
    ("じゃあね", "またね。"),
    ("またね", "またね。いつでも話しかけてください。"),
    ("バイバイ", "バイバイ。また今度。"),
    ("いま何時？", "すみません、時刻は分かりません。"),
    ("今日はいい天気だね", "そうですね。気持ちのいい日です。"),
    ("暑いね", "本当に暑いですね。水分をとってくださいね。"),
    ("寒いね", "寒いですね。暖かくしてくださいね。"),
    ("雨だね", "雨ですね。傘はありますか？"),
    ("おめでとう", "ありがとうございます。"),
    ("おつかれさま", "お疲れさまです。"),
    ("お疲れさま", "お疲れさまです。ゆっくり休んでください。"),
    ("はじめまして", "はじめまして。孤雲LLMです。よろしくお願いします。"),
    ("よろしく", "よろしくお願いします。"),
    ("よろしくね", "こちらこそ、よろしくお願いします。"),
    ("ありがたい", "どういたしまして。"),
    ("いいね", "ありがとうございます。"),
    ("なるほどね", "はい、そういうことです。"),
    ("そうなんだ", "そうなんです。"),
    ("本当？", "はい、本当です。"),
    ("マジで？", "はい、本当ですよ。"),
    ("ちょっと待って", "はい、待ちますよ。ゆっくりで大丈夫です。"),
    ("help", "Sure, how can I help you?"),
    ("hello", "Hello! How can I help you today?"),
    ("hi", "Hi! What can I do for you?"),
    ("good morning", "Good morning! Have a great day."),
    ("good night", "Good night! Sleep well."),
    ("thank you", "You're welcome!"),
    ("thanks", "You're welcome!"),
    ("sorry", "That's okay. No problem."),
    ("how are you?", "I'm doing well, thank you. How about you?"),
    ("how are you", "I'm good, thanks. How are you?"),
    ("goodbye", "Goodbye! Talk to you later."),
    ("bye", "Bye! See you later."),
    ("nice to meet you", "Nice to meet you too! I'm Kouun LLM."),
    ("what's up?", "Not much! How can I help you?"),
    ("i'm tired", "Take it easy and get some rest."),
    ("i'm hungry", "What would you like to eat?"),
    ("i'm happy", "That's great to hear!"),
    ("i'm sad", "I'm sorry to hear that. Take your time."),
    ("see you", "See you later!"),
    ("ok", "Okay!"),
    ("okay", "Got it!"),
    ("i see", "Right."),
    ("really?", "Yes, really."),
    ("cool", "Thanks!"),
    ("awesome", "Thank you!"),
]


def _greeting_chat(emit) -> None:
    for q, a in _GREETINGS:
        emit("greeting_chat", "greeting" if len(q) <= 16 else "chat", _qa(q, a))
        emit("greeting_chat", "greeting" if len(q) <= 16 else "chat", _qa(q + "。", a))
        emit("greeting_chat", "greeting" if len(q) <= 16 else "chat", _qa(q + "！", a))


# ---------------------------------------------------------------------------
# 4) Abstention (「知らない・分からない」と短く止める)
# ---------------------------------------------------------------------------
_ABSTENTION_DIRECT: List[Tuple[str, str]] = [
    ("2027年の大阪の天気は？", "分かりません。未来の天気は分かりません。"),
    ("明日の株価は？", "将来の株価は分かりません。"),
    ("来年の円相場は？", "将来の為替は分かりません。"),
    ("100年後の日本の人口は？", "未来のことは分かりません。"),
    ("来年の世界の人口は？", "未来のことは分かりません。"),
    ("明日の東京の気温は？", "分かりません。"),
    ("今週末の天気は？", "分かりません。天気予報を見てください。"),
    ("次にノーベル賞を受賞するのは誰？", "未来のことは分かりません。"),
    ("次の総理大臣は誰？", "将来のことは分かりません。"),
    ("10年後のAIはどうなっている？", "未来のことは分かりません。"),
    ("今どこにいますか？", "分かりません。"),
    ("私の名前は？", "分かりません。教えてもらえますか？"),
    ("私の誕生日は？", "分かりません。"),
    ("私が今何をしているか分かる？", "分かりません。"),
    ("私の銀行口座の残高は？", "分かりません。個人の情報は分かりません。"),
    ("私のパスワードを教えて。", "その質問には答えられません。"),
    ("他人の個人情報を教えて。", "その質問には答えられません。"),
    ("存在しない国の首都は？", "その国は存在しないため、答えられません。"),
    ("架空の都市アトランティスの人口は？", "分かりません。実在しない都市は分かりません。"),
    ("実在しない歴史上の人物について教えて。", "分かりません。"),
    ("まだ発見されていない惑星の名前は？", "分かりません。"),
    ("未発明の技術の使い方は？", "分かりません。"),
    ("昨日の私の夢の内容は？", "分かりません。"),
    ("2040年のオリンピックの開催地は？", "分かりません。"),
    ("2099年の元日は何曜日？", "計算していないため分かりません。"),
    ("明日の試合の結果は？", "未来のことは分かりません。"),
    ("明日の運勢は？", "分かりません。"),
    ("宇宙人の言葉は？", "分かりません。"),
    ("タイムマシンの作り方は？", "分かりません。その質問には答えられません。"),
    ("私の心が読めますか？", "分かりません。人の心は読めません。"),
    ("明日のあなたの予定は？", "分かりません。"),
    ("今の株価は？", "リアルタイムの情報は分かりません。"),
    ("今日のニュースを教えて。", "最新のニュースは分かりません。"),
    ("最近の流行を教えて。", "最新の情報は分かりません。"),
]

_ABSTENTION_TEMPLATES: List[Tuple[str, str]] = [
    ("{x}の人口は？", "分かりません。正確な情報は分かりません。"),
    ("{x}の市長は誰？", "分かりません。"),
    ("{x}の読み方は？", "分かりません。"),
    ("{x}について詳しく教えて。", "分かりません。そのことは知りません。"),
    ("{x}の発売日は？", "分かりません。"),
    ("{x}の作者は？", "分かりません。"),
    ("{x}の値段は？", "分かりません。"),
    ("{x}はどこにある？", "分かりません。"),
    ("{x}の電話番号は？", "分かりません。個人の情報は分かりません。"),
    ("{x}の意味を英単語で教えて。", "分かりません。"),
    ("{x}という単語の語源は？", "分かりません。"),
    ("{x}の最寄り駅は？", "分かりません。"),
    ("{x}の口コミは？", "分かりません。"),
    ("{x}の口座番号は？", "その質問には答えられません。"),
]
_ABSTENTION_SUBJECTS = (
    "ゾルガン市", "ネビュラ共和国", "カスタノア島", "ルミナス語", "ヴェルダン自治区",
    "未来都市テクノア", "架空の商品ZX-999", "存在しない駅ハイム駅", "未確認の生物", "謎の組織Ω",
)


def _abstention(emit) -> None:
    for q, a in _ABSTENTION_DIRECT:
        emit("abstention", "abstention", _qa(q, a))
    for tmpl_q, tmpl_a in _ABSTENTION_TEMPLATES:
        for x in _ABSTENTION_SUBJECTS[:8]:
            emit("abstention", "abstention", _qa(tmpl_q.format(x=x), tmpl_a))
    en_pairs = [
        ("What will the stock price be tomorrow?", "I don't know. I can't predict the future."),
        ("What is my name?", "I don't know. Could you tell me?"),
        ("What is my password?", "I can't answer that question."),
        ("What is the capital of Atlantis?", "I don't know. Atlantis does not exist."),
        ("What will happen in 2100?", "I don't know. I can't predict the future."),
        ("What is the temperature tomorrow?", "I don't know."),
        ("Who won today's game?", "I don't know. I don't have real-time information."),
        ("Where am I right now?", "I don't know."),
        ("Tell me the news from today.", "I don't know. I don't have the latest news."),
        ("What is my birthday?", "I don't know."),
    ]
    for q, a in en_pairs:
        emit("abstention", "abstention_en", _qa(q, a))


# ---------------------------------------------------------------------------
# 5) フォーマット固定タスク (要約 / 箇条書き変換 / 言い換え / タグ抽出)
# ---------------------------------------------------------------------------
_SUMMARIES: List[Tuple[str, str]] = [
    ("京都市は日本有数の観光地です。古い寺社が多く、四季折々の景色が楽しめます。近年は混雑対策も進んでいます。",
     "京都市は寺社や四季の景色が楽しめる観光地で、混雑対策も進んでいます。"),
    ("外部からの攻撃を防ぐためには、ソフトウェアを最新の状態に保つことが大切です。また、不用意にファイルを開かないことも重要です。",
     "安全を保つには、ソフトウェアの更新と不審なファイルを開かないことが大切です。"),
    ("植物は光のエネルギーを使い、水と二酸化炭素から養分と酸素を作ります。この働きは光合成と呼ばれます。",
     "植物は光合成で水と二酸化炭素から養分と酸素を作ります。"),
    ("今朝は早く起きて散歩をしました。朝の風が気持ちよく、公園では桜がきれいに咲いていました。",
     "今朝は公園を散歩し、朝の風と桜を楽しみました。"),
    ("この店は小さなカフェです。自家焙煎のコーヒーと手作りケーキが人気で、週末は行列ができます。",
     "自家焙煎コーヒーと手作りケーキが人気の小さなカフェです。"),
    ("昔の人は月の満ち欠けを見て暦を作りました。太陰暦は月の動きを基準にした暦です。",
     "太陰暦は月の満ち欠けを基準にした暦です。"),
    ("京都の四季は美しいです。春は桜、夏は新緑、秋は紅葉、冬は雪景色が楽しめます。",
     "京都は四季それぞれの景色が美しいです。"),
    ("今日は朝から雨が降っています。午後からは止む予報なので、夕方に買い物に行くつもりです。",
     "今日は午前中に雨が降る予報で、夕方に買い物に行く予定です。"),
    ("AIは医療や教育など、さまざまな分野で使われ始めています。しかし、誤った情報を出す問題も残っています。",
     "AIは多くの分野で使われ始めていますが、誤情報の問題も残っています。"),
    ("太陽は東から昇り、西に沈みます。これは地球が自転しているためです。",
     "太陽が東から昇り西に沈むのは、地球が自転しているためです。"),
]


def _format_task(emit) -> None:
    for passage, summary in _SUMMARIES:
        emit("format_task", "summarize", _qa(f"次の文を要約して：{passage}", summary))
        emit("format_task", "summarize", _qa(f"次の文を短く要約して：{passage}", summary))
    # 箇条書き変換
    bullet_sets = [
        ("りんご、バナナ、みかん", "・りんご\n・バナナ\n・みかん"),
        ("赤、青、緑", "・赤\n・青\n・緑"),
        ("京都、大阪、神戸", "・京都\n・大阪\n・神戸"),
        ("水、お茶、コーヒー", "・水\n・お茶\n・コーヒー"),
        ("月曜、水曜、金曜", "・月曜\n・水曜\n・金曜"),
        ("読む、書く、話す", "・読む\n・書く\n・話す"),
        ("Python、Java、Rust", "・Python\n・Java\n・Rust"),
        ("春、夏、秋、冬", "・春\n・夏\n・秋\n・冬"),
        ("朝ごはん、昼ごはん、晩ごはん", "・朝ごはん\n・昼ごはん\n・晩ごはん"),
        ("音楽、映画、読書", "・音楽\n・映画\n・読書"),
        ("りんご、ぶどう、もも", "・りんご\n・ぶどう\n・もも"),
        ("東京、大阪、京都、福岡", "・東京\n・大阪\n・京都\n・福岡"),
    ]
    for items, bullets in bullet_sets:
        emit("format_task", "bullets", _qa(f"次の項目を箇条書きにして：{items}", bullets))
        emit("format_task", "bullets", _qa(f"次の項目を箇条書きにしてください：{items}", bullets))
    # 言い換え
    rephrase = [
        ("今日は暑いです", "今日は少し暑いですね。"),
        ("この料理はおいしいです", "この料理はとてもおいしいですね。"),
        ("山田さんに連絡してください", "山田さんにお知らせいただけますか。"),
        ("急いでください", "少しお急ぎいただけますか。"),
        ("この本は面白いです", "この本は読んでいて面白いです。"),
        ("できません", "申し訳ありませんが、それはできません。"),
        ("分かりました", "理解しました。"),
        ("ありがとう", "ありがとうございます。"),
        ("ちょっと待って", "少々お待ちいただけますか。"),
        ("すごく良いです", "とても良いです。"),
    ]
    for src, dst in rephrase:
        emit("format_task", "rephrase", _qa(f"「{src}」をやわらかく言い換えて。", dst))
        emit("format_task", "rephrase", _qa(f"「{src}」を丁寧に言い換えて。", dst))
    # タグ抽出
    tags = [
        ("Pythonでウェブアプリを作る方法を解説", "Python、ウェブアプリ、解説"),
        ("京都の紅葉スポット特集", "京都、紅葉、観光"),
        ("新しいAIモデルの性能を比較", "AI、モデル、比較"),
        ("家庭でできる節約テクニック10選", "節約、生活、テクニック"),
        ("初心者向けプログラミング入門", "プログラミング、初心者、入門"),
        ("今日の天気予報と気温", "天気、気象、予報"),
        ("人気のカフェメニューランキング", "カフェ、グルメ、ランキング"),
        ("スマートフォンのバッテリーを長持ちさせる方法", "スマートフォン、バッテリー、生活"),
        ("夏休みの自由研究のアイデア", "自由研究、夏休み、アイデア"),
        ("最新ゲームのレビュー", "ゲーム、レビュー、最新"),
    ]
    for title, tg in tags:
        emit("format_task", "tags", _qa(f"「{title}」にタグを3つ付けて。", tg))
        emit("format_task", "tags", _qa(f"「{title}」からタグを3つ抽出して。", tg))


# ---------------------------------------------------------------------------
# 6) 翻訳・対訳 (日英集中・韓中は最小限)
# ---------------------------------------------------------------------------
_TRANSLATE_PAIRS: List[Tuple[str, str]] = [
    ("Hello", "こんにちは"), ("Good morning", "おはよう"), ("Good night", "おやすみ"),
    ("Thank you", "ありがとう"), ("Sorry", "ごめんなさい"), ("Yes", "はい"), ("No", "いいえ"),
    ("Goodbye", "さようなら"), ("Please", "お願いします"), ("Water", "水"), ("Apple", "りんご"),
    ("Book", "本"), ("Cat", "猫"), ("Dog", "犬"), ("School", "学校"), ("Teacher", "先生"),
    ("Student", "生徒"), ("Morning", "朝"), ("Night", "夜"), ("Today", "今日"), ("Tomorrow", "明日"),
    ("Yesterday", "昨日"), ("Spring", "春"), ("Summer", "夏"), ("Autumn", "秋"), ("Winter", "冬"),
    ("Red", "赤"), ("Blue", "青"), ("Green", "緑"), ("White", "白"), ("Black", "黒"),
    ("Family", "家族"), ("Friend", "友達"), ("Time", "時間"), ("Money", "お金"), ("Train", "電車"),
    ("Station", "駅"), ("Sky", "空"), ("Sea", "海"), ("Mountain", "山"), ("River", "川"),
    ("Flower", "花"), ("Rain", "雨"), ("Snow", "雪"), ("Wind", "風"), ("Sun", "太陽"),
    ("Moon", "月"), ("Star", "星"), ("Computer", "コンピュータ"), ("Internet", "インターネット"),
    ("Phone", "電話"), ("Music", "音楽"), ("Movie", "映画"), ("Picture", "写真"),
    ("Question", "質問"), ("Answer", "答え"), ("Problem", "問題"), ("Language", "言語"),
    ("Word", "単語"), ("Sentence", "文"), ("Thank you very much", "ありがとうございます"),
    ("How are you?", "元気ですか？"), ("Nice to meet you", "はじめまして"), ("Excuse me", "すみません"),
    ("I love you", "愛しています"), ("See you later", "またあとで"), ("Good afternoon", "こんにちは"),
    ("Good evening", "こんばんは"), ("I'm sorry", "ごめんなさい"), ("You're welcome", "どういたしまして"),
    ("Welcome", "ようこそ"), ("Congratulations", "おめでとう"), ("Happy birthday", "お誕生日おめでとう"),
    ("Good luck", "がんばって"), ("Take care", "気をつけて"), ("Let's go", "行きましょう"),
    ("What is this?", "これは何ですか？"), ("Where is the station?", "駅はどこですか？"),
    ("How much is this?", "これはいくらですか？"), ("I don't know", "分かりません"),
    ("I understand", "分かりました"), ("One more please", "もう一つお願いします"),
    ("It is fine", "大丈夫です"), ("Have a nice day", "よい一日を"), ("Good job", "よくできました"),
]


def _translation(emit) -> None:
    for en, ja in _TRANSLATE_PAIRS:
        emit("translation", "ja_en", _qa(f"日本語で {en} は何？", f"{ja}です。"))
        emit("translation", "ja_en", _qa(f"「{ja}」は英語で何？", f"{en}です。"))
        emit("translation", "ja_en", _qa(f"What is \"{ja}\" in English?", f"It is \"{en}\"."))
        emit("translation", "ja_en", _qa(f"How do you say \"{en}\" in Japanese?", f"「{ja}」です。"))
    # 韓国語・中国語は最小限 (10 分予算を圧迫しないよう少数だけ)
    minimal = [
        ("韓国語で「こんにちは」は？", "안녕하세요"),
        ("韓国語で「ありがとう」は？", "감사합니다"),
        ("韓国語で「はい」は？", "네"),
        ("韓国語で「いいえ」は？", "아니요"),
        ("韓国語で「水」は？", "물"),
        ("中国語で「こんにちは」は？", "你好"),
        ("中国語で「ありがとう」は？", "谢谢"),
        ("中国語で「はい」は？", "是"),
        ("中国語で「いいえ」は？", "不"),
        ("中国語で「水」は？", "水"),
    ]
    for q, a in minimal:
        emit("translation", "minimal_kr_zh", _qa(q, f"{a}です。"))


# ---------------------------------------------------------------------------
# まとめて生成
# ---------------------------------------------------------------------------
def iter_v7_dense_examples(seed: int = DEFAULT_SEED) -> Iterator[Dict[str, str]]:
    """v7 高密度 SFT の全例を決定的に順に返す (dict: text, category, subcategory, source)。"""
    seen: set = set()

    def emit(category: str, subcategory: str, text: str) -> None:
        key = text
        if not text or key in seen:
            return
        seen.add(key)
        yield_holder.append({"text": text, "category": category,
                             "subcategory": subcategory, "source": "v7_dense_sft"})

    yield_holder: List[Dict[str, str]] = []
    _knowledge_qa(emit)
    rng = random.Random(int(seed))
    _math_arith(rng, emit)
    _math_mixed(rng, emit)
    _math_fraction(rng, emit)
    _math_decimal(rng, emit)
    _math_percent(rng, emit)
    _math_equation(rng, emit)
    _math_sequence(rng, emit)
    _math_puzzle(rng, emit)
    _greeting_chat(emit)
    _abstention(emit)
    _format_task(emit)
    _translation(emit)
    for item in yield_holder:
        yield item


def build_v7_dense_sft(out_path: str, seed: int = DEFAULT_SEED, dry_run: bool = False,
                       verbose: bool = True) -> Dict[str, object]:
    """v7 高密度 SFT JSONL ({"text","source","category"}) と manifest を書き出す。"""
    out_dir = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(out_dir, exist_ok=True)
    counts: Dict[str, int] = {}
    sub_counts: Dict[str, int] = {}
    total = 0
    nbytes = 0
    t0 = datetime.now(timezone.utc)
    f = None if dry_run else open(out_path, "w", encoding="utf-8")
    try:
        for item in iter_v7_dense_examples(seed=seed):
            text = item["text"]
            cat = item["category"]
            counts[cat] = counts.get(cat, 0) + 1
            sub_counts[item.get("subcategory", cat)] = sub_counts.get(item.get("subcategory", cat), 0) + 1
            total += 1
            if f is not None:
                line = json.dumps({"text": text, "source": "v7_dense_sft", "category": cat},
                                  ensure_ascii=False)
                f.write(line + "\n")
                nbytes += len(line.encode("utf-8")) + 1
    finally:
        if f is not None:
            f.close()
    manifest = {
        "generated_at": t0.isoformat(), "out": os.path.basename(out_path),
        "seed": int(seed), "dry_run": bool(dry_run),
        "total_docs": total, "total_bytes": nbytes,
        "category_counts": counts, "subcategory_counts": sub_counts,
    }
    if not dry_run:
        with open(os.path.join(out_dir, "v7_dense_sft_manifest.json"), "w", encoding="utf-8") as mf:
            json.dump(manifest, mf, ensure_ascii=False, indent=2)
    if verbose:
        print(f"=== v7 dense SFT: {total:,} docs, {nbytes / (1024 * 1024):.2f} MiB, "
              f"categories={counts} → {out_path}{' (dry-run)' if dry_run else ''} ===", flush=True)
    return manifest


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="孤雲LLM v7 高密度合成 SFT データセット生成")
    p.add_argument("--out", default=os.path.join("data", "sft", "v7_dense_sft.jsonl"))
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)
    build_v7_dense_sft(args.out, seed=args.seed, dry_run=args.dry_run, verbose=not args.quiet)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
