#!/usr/bin/env python3
"""多ソース学習データ取得パイプライン（Wikipedia 以外も積極的に・バランス良く）。

Hugging Face `datasets` のストリーミングで、非 gated の 13 ソースからテキストを集め、
`--out-dir`（既定: data/corpus）にソース別 JSONL と `manifest.json` を書き出します。

収録ソース（すべて非 gated / ライセンスは下の SOURCES に明記）:
  wiki_ja      wikimedia/wikipedia (20231101.ja)            CC-BY-SA-3.0   日本語百科事典
  wiki_en      wikimedia/wikipedia (20231101.en)            CC-BY-SA-3.0   英語百科事典
  fineweb_ja   HuggingFaceFW/fineweb-2 (jpn_Jpan)           ODC-By 1.0     高品質日本語 Web
  fineweb_edu  HuggingFaceFW/fineweb-edu (sample-10BT)      ODC-By 1.0     教育品質英語 Web
  tinystories  roneneldan/TinyStories                       CDLA-Sharing-1.0 英語の基礎・物語
  stack_python ml6team/the-stack-smol-python                permissive     Python 実コード
  code_ja      ronantakizawa/python-code-instructions-japanese  MIT        日本語コード指示→回答
  oasst_ja     llm-jp/oasst2-33k-ja                         Apache-2.0     日本語対話 (SFT)
  --- v4 で追加 (英語対話・指示の欠落を埋める。すべて HF 実在・非 gated 確認済み) ---
  dolly_ja     kunishou/databricks-dolly-15k-ja              Apache-2.0     日本語指示→回答 (多カテゴリ)
  oasst_en     OpenAssistant/oasst1 (lang=en)               Apache-2.0     英語対話 (木構造を会話に再構成)
  dolly_en     databricks/databricks-dolly-15k                Apache-2.0     英語指示→回答 (多カテゴリ)
  alpaca_en    yahma/alpaca-cleaned                         Apache-2.0     英語指示→回答
  code_en      sahil2801/CodeAlpaca-20k                     Apache-2.0     英語コード指示→回答

v4 フォーマット整合:
  - 日本語の指示→回答は ``## 指示\n...\n## 回答\n...``、英語は ``## Instruction\n...\n## Response\n...``
    (`kouun.data.format_qa` で統一。`chat.py` の qa_ja / qa_en / qa_code と完全に一致する)。
  - v3 まで英語の指示→回答が実質ゼロ (oasst_ja は日本語だけ、code_ja は日本語指示、
    英語は wiki/fineweb/tinystories/stack_python の生テキストのみ) だったため、
    ``## Instruction ... ## Response`` を学習できず英語 QA がコードに崩れていた。
    v4 で dolly_en / oasst_en / alpaca_en / code_en を追加し、英語テンプレートを学習可能にする。

プロファイル（目標テキスト量の目安）:
  starter   ~150MB  (Mac / 短時間 T4×2 向け)
  standard  ~750MB  (本格 0.05B〜0.1B 向け, 目安 500MB〜1GB)
  large     ~2200MB (Kaggle 長時間向け, 2GB+)

比率は「日本語・英語の会話・指示・知識・Web 主役」にリバランス済み。
starter (150 MiB) の内訳 (重み合計 190):
  fineweb_ja 48 / wiki_ja 40 / oasst_ja 32 / fineweb_edu 14 /
  wiki_en 8 / tinystories 2 / code_ja 3 / stack_python 3 /
  dolly_ja 10 / oasst_en 14 / dolly_en 6 / alpaca_en 8 / code_en 2
（旧 8 ソースの重みは不変。`--weights` で上書き可、`--sources` で任意のサブセットを選べる）

使い方（コピペ用）:
  # まず計画だけ確認（ネットワーク不要）
  python scripts/prepare_corpus.py --profile starter --dry-run

  # starter (~150MB) を取得 → data/corpus/{source}.jsonl + manifest.json
  python scripts/prepare_corpus.py --profile starter --out-dir data/corpus

  # ソースを選んで・量を抑えて取得
  python scripts/prepare_corpus.py --profile starter \\
      --sources wiki_ja,fineweb_ja,fineweb_edu,tinystories,stack_python,code_ja,oasst_ja \\
      --scale 0.5 --max-docs 20000

  # 取得後はそのまま学習に渡せる（data/ は .gitignore 済み）
  python scripts/train_tokenizer.py --data data/corpus --out outputs/kouun-0.05b/tokenizer.json --vocab-size 32768
  python scripts/train.py --data data/corpus --tokenizer outputs/kouun-0.05b/tokenizer.json \\
      --out outputs/kouun-0.05b --preset 0.05b --steps 600

堅牢性: 1 ソースが回線・設定ミス等で失敗しても、エラーを manifest.json に記録して
残りのソースは続行します。`--sources` で任意のサブセットだけ取得できます。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# ---------------------------------------------------------------------------
# ソース定義（すべて非 gated）
# ---------------------------------------------------------------------------
SOURCES: Dict[str, Dict[str, Any]] = {
    "wiki_ja": {
        "dataset": "wikimedia/wikipedia",
        "config": "20231101.ja",
        "split": "train",
        "text_field": "text",
        "extractor": "text",
        "license": "CC-BY-SA-3.0",
        "url": "https://huggingface.co/datasets/wikimedia/wikipedia",
        "description": "日本語 Wikipedia 全文 (20231101.ja)",
        "weight": 40.0,
    },
    "wiki_en": {
        "dataset": "wikimedia/wikipedia",
        "config": "20231101.en",
        "split": "train",
        "text_field": "text",
        "extractor": "text",
        "license": "CC-BY-SA-3.0",
        "url": "https://huggingface.co/datasets/wikimedia/wikipedia",
        "description": "英語 Wikipedia 全文 (20231101.en)",
        "weight": 8.0,
    },
    "fineweb_ja": {
        "dataset": "HuggingFaceFW/fineweb-2",
        "config": "jpn_Jpan",
        "split": "train",
        "text_field": "text",
        "extractor": "text",
        "license": "ODC-By 1.0",
        "url": "https://huggingface.co/datasets/HuggingFaceFW/fineweb-2",
        "description": "高品質な日本語 Web テキスト (fineweb-2 jpn_Jpan)",
        "weight": 48.0,
    },
    "fineweb_edu": {
        "dataset": "HuggingFaceFW/fineweb-edu",
        "config": "sample-10BT",
        "split": "train",
        "text_field": "text",
        "extractor": "text",
        "license": "ODC-By 1.0",
        "url": "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu",
        "description": "教育品質の高い英語 Web テキスト (fineweb-edu sample-10BT)",
        "weight": 14.0,
    },
    "tinystories": {
        "dataset": "roneneldan/TinyStories",
        "config": None,
        "split": "train",
        "text_field": "text",
        "extractor": "text",
        "license": "CDLA-Sharing-1.0",
        "url": "https://huggingface.co/datasets/roneneldan/TinyStories",
        "description": "英語の短い物語（基礎的な語彙・文法・会話力）",
        "weight": 2.0,
    },
    "stack_python": {
        "dataset": "ml6team/the-stack-smol-python",
        "config": None,
        "split": "train",
        "text_field": "content",
        "extractor": "text",
        "license": "permissive (The Stack; リポジトリ毎のライセンスは licenses 列を参照)",
        "url": "https://huggingface.co/datasets/ml6team/the-stack-smol-python",
        "description": "Python の実コード (the-stack-smol-python)",
        "weight": 3.0,
        "clean_code": True,
    },
    "code_ja": {
        "dataset": "ronantakizawa/python-code-instructions-japanese",
        "config": None,
        "split": "train",
        "text_field": None,
        "extractor": "qa",
        "license": "MIT",
        "url": "https://huggingface.co/datasets/ronantakizawa/python-code-instructions-japanese",
        "description": "日本語のコード指示→回答ペア（## 指示 … ## 回答 に整形）",
        "weight": 3.0,
        "clean_code": True,
    },
    "oasst_ja": {
        "dataset": "llm-jp/oasst2-33k-ja",
        "config": None,
        "split": "train",
        "text_field": None,
        "extractor": "oasst_ja",
        "license": "Apache-2.0",
        "url": "https://huggingface.co/datasets/llm-jp/oasst2-33k-ja",
        "description": "日本語の対話データ (OASST2-33k-ja, SFT 向け)",
        "weight": 32.0,
    },
    # --- v4: 英語対話・指示データ (非 gated を HF datasets-server で実在確認済み) ---
    "dolly_ja": {
        "dataset": "kunishou/databricks-dolly-15k-ja",
        "config": None,
        "split": "train",
        "text_field": None,
        "extractor": "qa",
        "license": "Apache-2.0",
        "url": "https://huggingface.co/datasets/kunishou/databricks-dolly-15k-ja",
        "description": "日本語の指示→回答 (databricks-dolly-15k の日本語版)",
        "weight": 10.0,
    },
    "oasst_en": {
        "dataset": "OpenAssistant/oasst1",
        "config": None,
        "split": "train",
        "text_field": None,
        "extractor": "oasst1_en",
        "license": "Apache-2.0",
        "url": "https://huggingface.co/datasets/OpenAssistant/oasst1",
        "description": "英語の対話 (OASST1, lang=en の木構造を会話に再構成して ## Instruction/## Response)",
        "weight": 14.0,
    },
    "dolly_en": {
        "dataset": "databricks/databricks-dolly-15k",
        "config": None,
        "split": "train",
        "text_field": None,
        "extractor": "qa",
        "license": "Apache-2.0",
        "url": "https://huggingface.co/datasets/databricks/databricks-dolly-15k",
        "description": "英語の指示→回答 (多カテゴリの指示データ)",
        "weight": 6.0,
    },
    "alpaca_en": {
        "dataset": "yahma/alpaca-cleaned",
        "config": None,
        "split": "train",
        "text_field": None,
        "extractor": "qa",
        "license": "Apache-2.0",
        "url": "https://huggingface.co/datasets/yahma/alpaca-cleaned",
        "description": "英語の指示→回答 (Alpaca cleaned)",
        "weight": 8.0,
    },
    "code_en": {
        "dataset": "sahil2801/CodeAlpaca-20k",
        "config": None,
        "split": "train",
        "text_field": None,
        "extractor": "qa",
        "license": "Apache-2.0",
        "url": "https://huggingface.co/datasets/sahil2801/CodeAlpaca-20k",
        "description": "英語のコード指示→回答 (CodeAlpaca-20k)",
        "weight": 2.0,
        "clean_code": True,
    },
    # ---- v6: 外部の高品質 JA/EN データセット (非 gated / 配布向きライセンスを HF API・datasets-server で実在確認済み 2026-12-24) ----
    "jp_qa_reasoning": {
        "dataset": "hotchpotch/japanese-qa-reasoning-100k",
        "config": None,
        "split": "train",
        "text_field": None,
        "extractor": "qa",
        "license": "ODC-By 1.0",
        "url": "https://huggingface.co/datasets/hotchpotch/japanese-qa-reasoning-100k",
        "description": "自然な日本語 Q&A 100k (question/answer; ODC-By, gated=false)",
        "weight": 8.0,
    },
    "jp_curated_chat": {
        "dataset": "Takenoko12345678/Japanese-SFT-Tengentoppa-Curated-12K",
        "config": None,
        "split": "train",
        "text_field": None,
        "extractor": "messages_pairs",
        "license": "CC-BY-4.0",
        "url": "https://huggingface.co/datasets/Takenoko12345678/Japanese-SFT-Tengentoppa-Curated-12K",
        "description": "厳選された自然な日本語チャット (messages; CC-BY-4.0, gated=false)",
        "weight": 5.0,
    },
    "smol_smoltalk": {
        "dataset": "HuggingFaceTB/smol-smoltalk",
        "config": None,
        "split": "train",
        "text_field": None,
        "extractor": "messages_pairs",
        "license": "Apache-2.0",
        "url": "https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk",
        "description": "高品質英語対話 484k (messages; Apache-2.0, gated=false)",
        "weight": 6.0,
    },
    "gsm8k_en": {
        "dataset": "openai/gsm8k",
        "config": "main",
        "split": "train",
        "text_field": None,
        "extractor": "gsm8k",
        "license": "MIT",
        "url": "https://huggingface.co/datasets/openai/gsm8k",
        "description": "英語の短い数学文章題 (GSM8K main; MIT, gated=false)",
        "weight": 1.5,
    },
}

# プロファイルごとの目標テキスト量（MiB 目安）
PROFILES: Dict[str, Dict[str, Any]] = {
    "starter": {"target_mib": 150.0, "note": "Mac / 短時間 T4×2 向け (~150MB)"},
    "standard": {"target_mib": 750.0, "note": "本格 0.05B〜0.1B 向け (~500MB〜1GB)"},
    "large": {"target_mib": 2200.0, "note": "Kaggle 長時間向け (2GB+)"},
    "scale30g": {"target_mib": 30.0 * 1024.0,
                 "note": "v8: 30GB 級。ストリーミング/ローリングシャード (scripts/stream_shards.py) 推奨"},
}

#: v8: 0.25B/0.5B の性能重視の高品質バランス (ノイズの多い Web を減らし、wiki_ja・QA・厳選対話・数学を厚く)
V8_QUALITY_WEIGHTS: Dict[str, float] = {
    "wiki_ja": 30.0, "fineweb_ja": 12.0, "fineweb_edu": 12.0, "wiki_en": 10.0,
    "tinystories": 1.0, "stack_python": 4.0, "code_ja": 5.0, "oasst_ja": 14.0,
    "dolly_ja": 8.0, "oasst_en": 4.0, "dolly_en": 3.0, "alpaca_en": 4.0, "code_en": 2.0,
    "jp_qa_reasoning": 14.0, "jp_curated_chat": 14.0, "smol_smoltalk": 12.0, "gsm8k_en": 4.0,
}
V8_QUALITY_WEIGHTS_STR = "wiki_ja=30,fineweb_ja=12,fineweb_edu=12,wiki_en=10,tinystories=1,stack_python=4,code_ja=5,oasst_ja=14,dolly_ja=8,oasst_en=4,dolly_en=3,alpaca_en=4,code_en=2,jp_qa_reasoning=14,jp_curated_chat=14,smol_smoltalk=12,gsm8k_en=4"

#: v8.1: 知識密度をさらに強化したバランス (Wikipedia JA/EN・教育・高品質 QA を増量し、
#: Web ノイズとコード単体を削減。実在する既存 17 ソースのみ、gated 追加なし)。
#: 内訳: 知識/QA/教育系 = 132/167 (79.0%)、コード系 = 7/167 (4.2%)、Web 雑多 = 8/167 (4.8%)。
V8_1_QUALITY_WEIGHTS: Dict[str, float] = {
    "wiki_ja": 40.0, "fineweb_ja": 8.0, "fineweb_edu": 18.0, "wiki_en": 16.0,
    "tinystories": 1.0, "stack_python": 3.0, "code_ja": 3.0, "oasst_ja": 10.0,
    "dolly_ja": 8.0, "oasst_en": 3.0, "dolly_en": 3.0, "alpaca_en": 3.0, "code_en": 1.0,
    "jp_qa_reasoning": 18.0, "jp_curated_chat": 16.0, "smol_smoltalk": 10.0, "gsm8k_en": 6.0,
}
V8_1_QUALITY_WEIGHTS_STR = ("wiki_ja=40,fineweb_ja=8,fineweb_edu=18,wiki_en=16,tinystories=1,"
                            "stack_python=3,code_ja=3,oasst_ja=10,dolly_ja=8,oasst_en=3,dolly_en=3,"
                            "alpaca_en=3,code_en=1,jp_qa_reasoning=18,jp_curated_chat=16,"
                            "smol_smoltalk=10,gsm8k_en=6")
MIB = 1024 * 1024


# ---------------------------------------------------------------------------
# テキスト抽出
# ---------------------------------------------------------------------------
def _extract_qa(record: Any, text_field: Optional[str] = None) -> Optional[str]:
    """kouun.data.extract_text（instruction+output → ## 指示/## 回答 等）を使う。"""
    from kouun.data import extract_text
    return extract_text(record, text_field)


def _format_oasst_ja(record: Any, text_field: Optional[str] = None) -> Optional[str]:
    """llm-jp/oasst2-33k-ja の conversations (role/content) を ## 指示/## 回答 の連続に整形。"""
    if not isinstance(record, dict):
        return None
    conv = record.get("conversations") or record.get("messages") or []
    if not isinstance(conv, list):
        return None
    blocks: List[str] = []
    pending_user: Optional[str] = None
    for turn in conv:
        if not isinstance(turn, dict):
            continue
        role = str(turn.get("role", turn.get("from", ""))).lower()
        content = turn.get("content", turn.get("value", ""))
        if not isinstance(content, str):
            continue
        content = content.strip()
        if not content:
            continue
        if role in ("user", "human", "prompter"):
            pending_user = content
        elif role in ("assistant", "gpt", "bot") and pending_user:
            blocks.append(f"## 指示\n{pending_user}\n## 回答\n{content}")
            pending_user = None
    return "\n\n".join(blocks) if blocks else None


def _format_messages_pairs_text(record: Any, text_field: Optional[str] = None) -> Optional[str]:
    """messages / conversations (user→assistant) を ## 指示/## 回答 の連続に整形する。

    v6.1: ``text_field`` は extractor 共通シグネチャ (record, text_field) を満たすためだけの引数
    (未使用)。v6 ではこの引数が無く、extract_record_text の 2 引数呼び出しが TypeError になって
    ``exhausted: 0 docs`` になっていた。
    """
    from kouun.data import format_qa

    if not isinstance(record, dict):
        return None
    conv = record.get("messages") or record.get("conversations") or []
    if not isinstance(conv, list):
        return None
    blocks: List[str] = []
    pending: Optional[str] = None
    for turn in conv:
        if not isinstance(turn, dict):
            continue
        role = str(turn.get("role", turn.get("from", ""))).lower()
        content = turn.get("content", turn.get("value", ""))
        if isinstance(content, list):
            content = "\n".join(c.get("text", "") if isinstance(c, dict) else str(c) for c in content)
        if not isinstance(content, str):
            continue
        content = content.strip()
        if not content:
            continue
        if role in ("user", "human", "prompter"):
            pending = content
        elif role in ("assistant", "gpt", "bot") and pending:
            blocks.append(format_qa(pending, content))
            pending = None
            if len(blocks) >= 4:
                break
    return "\n\n".join(blocks) if blocks else None


_GSM_ANNOT_RE = re.compile(r"<<([^<>]+)>>(\d[\d.,]*)?")


def _gsm_inner(inner: str) -> str:
    if "=" in inner:
        expr, val = inner.rsplit("=", 1)
        return f"{expr.strip()} = {val.strip()}"
    return inner.strip()


def _gsm_annot_sub(m) -> str:
    """v6.1: GSM8K の <<式=値>>値 注釈を読みやすい形にする。

    標準 GSM8K は ``48/2 = <<48/2=24>>24 clips`` のように注釈の直後に同じ値が続く。
    ``<<...>>`` を単純に ``式 = 値`` に置換すると ``48/2 = 2424`` と値が重複するため、
    直後の値が注釈内の値と一致するときは値だけ残す。
    """
    inner = m.group(1)
    tail = m.group(2)
    if "=" in inner:
        expr, val = inner.rsplit("=", 1)
        val_s = val.strip()
        if tail is not None and tail.strip() == val_s:
            return val_s
        return f"{expr.strip()} = {val_s}"
    return inner.strip()


def _format_gsm8k_text(record: Any, text_field: Optional[str] = None) -> Optional[str]:
    """GSM8K の question/answer を整形 (<<...>> 注釈と #### を読みやすく)。

    v6.1: ``text_field`` は共通シグネチャ (record, text_field) 用の未使用引数
    (v6 では不足していて prepare_corpus 側だけ 0 docs になっていた)。
    """
    from kouun.data import format_qa

    if not isinstance(record, dict):
        return None
    q = record.get("question")
    a = record.get("answer")
    if not isinstance(q, str) or not isinstance(a, str) or not q.strip() or not a.strip():
        return None
    a = _GSM_ANNOT_RE.sub(_gsm_annot_sub, a)
    a = a.replace("####", "The answer is").strip()
    return format_qa(q.strip(), a)


EXTRACTORS: Dict[str, Callable[[Any, Optional[str]], Optional[str]]] = {
    "text": _extract_qa,
    "qa": _extract_qa,
    "oasst_ja": _format_oasst_ja,
    "messages_pairs": _format_messages_pairs_text,
    "gsm8k": _format_gsm8k_text,
}


def build_oasst1_conversations(records: Any, lang: str = "en", max_turns: int = 6) -> List[str]:
    """OpenAssistant/oasst1 のメッセージ列 (木構造) を会話テキストのリストに再構成する。

    oasst1 は 1 行 1 メッセージ形式 (message_id / parent_id / role / text / lang) なので、
    同じメッセージ木の prompter → assistant → ... をたどり、
    ``## Instruction ... ## Response ...`` (英語) または ``## 指示 ... ## 回答 ...`` (日本語)
    形式の会話にまとめる。assistant で終わる連鎖ごとに 1 会話を出力する。
    """
    from kouun.data import format_qa

    msgs: Dict[str, tuple] = {}
    for rec in records:
        if not isinstance(rec, dict):
            continue
        if rec.get("deleted"):
            continue
        if str(rec.get("lang", "")).lower() != str(lang).lower():
            continue
        role = str(rec.get("role", "")).lower()
        text = rec.get("text")
        mid = rec.get("message_id")
        if role not in ("prompter", "assistant") or not isinstance(text, str) or not mid:
            continue
        text = text.strip()
        if not text:
            continue
        msgs[str(mid)] = (rec.get("parent_id"), role, text)

    out: List[str] = []
    seen_texts = set()
    for mid, (_pid, role, _text) in msgs.items():
        if role != "assistant":
            continue
        chain = []
        cur = mid
        visited = set()
        ok = True
        while cur is not None:
            if cur in visited or cur not in msgs:
                ok = False
                break
            visited.add(cur)
            pid, r, t = msgs[cur]
            chain.append((r, t))
            cur = pid if pid is not None else None
        if not ok:
            continue
        chain.reverse()
        if len(chain) < 2 or chain[0][0] != "prompter":
            continue
        blocks: List[str] = []
        i = 0
        while i + 1 < len(chain) and len(blocks) < max_turns:
            if chain[i][0] == "prompter" and chain[i + 1][0] == "assistant":
                blocks.append(format_qa(chain[i][1], chain[i + 1][1]))
                i += 2
            else:
                i += 1
        if not blocks:
            continue
        text_out = "\n\n".join(blocks)
        if text_out not in seen_texts:
            seen_texts.add(text_out)
            out.append(text_out)
    return out


def iter_source_texts(ds: Any, item: Dict[str, Any]) -> Iterator[str]:
    """1 ソースのストリームから学習用テキストを順に返す。

    通常は 1 レコード = 1 テキスト。oasst1_en だけは木構造を会話に再構成するため
    全メッセージを読んでから会話単位で返す。
    """
    if item.get("extractor") == "oasst1_en":
        for text in build_oasst1_conversations(ds, lang="en"):
            yield text
        return
    for rec in ds:
        text = extract_record_text(rec, item)
        if text:
            yield text


def extract_record_text(record: Any, spec: Dict[str, Any]) -> Optional[str]:
    """1 レコードから学習用テキストを取り出す。"""
    fn = EXTRACTORS.get(spec.get("extractor", "text"), _extract_qa)
    try:
        text = fn(record, spec.get("text_field"))
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(text, str):
        return None
    text = text.strip()
    return text if text else None


# ---------------------------------------------------------------------------
# HF ストリーミング（テストで差し替えられるよう関数にしておく）
# ---------------------------------------------------------------------------
def load_hf_dataset(name: str, config: Optional[str], split: str) -> Iterator[Any]:
    """Hugging Face datasets をストリーミングで開く（非 gated）。"""
    try:
        from datasets import load_dataset
    except ImportError as e:  # noqa: BLE001
        raise ImportError(
            "Hugging Face datasets を使うには `pip install datasets` が必要です"
        ) from e
    if config:
        return load_dataset(name, config, split=split, streaming=True)
    return load_dataset(name, split=split, streaming=True)


# ---------------------------------------------------------------------------
# 計画・取得
# ---------------------------------------------------------------------------
def parse_sources(sources_arg: Optional[str]) -> List[str]:
    if not sources_arg:
        return list(SOURCES.keys())
    names = [s.strip() for s in str(sources_arg).split(",") if s.strip()]
    unknown = [n for n in names if n not in SOURCES]
    if unknown:
        raise SystemExit(f"エラー: 未知のソース: {unknown}。利用可能: {list(SOURCES.keys())}")
    return names


def parse_weights(weights_arg: Optional[str]) -> Dict[str, float]:
    """--weights "wiki_ja=30,fineweb_ja=40" のような上書きを解析。"""
    out: Dict[str, float] = {}
    if not weights_arg:
        return out
    for item in str(weights_arg).split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise SystemExit(f"エラー: --weights の書式が不正です: {item!r} (name=value)")
        name, val = item.split("=", 1)
        name = name.strip()
        if name not in SOURCES:
            raise SystemExit(f"エラー: --weights に未知のソース: {name!r}")
        out[name] = float(val)
    return out


def parse_max_docs(max_docs_arg: Optional[str]) -> Tuple[Optional[int], Dict[str, int]]:
    """--max-docs は全ソース共通の int、または "wiki_ja=1000,code_ja=500" 形式。

    戻り値: (全ソース上限 or None, ソース別上限 dict)
    """
    if max_docs_arg is None:
        return None, {}
    s = str(max_docs_arg).strip()
    if not s:
        return None, {}
    if "=" not in s:
        return int(s), {}
    per: Dict[str, int] = {}
    for item in s.split(","):
        item = item.strip()
        if not item:
            continue
        name, val = item.split("=", 1)
        name = name.strip()
        if name not in SOURCES:
            raise SystemExit(f"エラー: --max-docs に未知のソース: {name!r}")
        per[name] = int(val)
    return None, per


def build_plan(profile: str, selected: List[str], scale: float = 1.0,
               weights_override: Optional[Dict[str, float]] = None,
               weights_profile: Optional[str] = None) -> List[Dict[str, Any]]:
    """選択ソースごとの目標バイト数（予算）を比率から計算する。

    v8: weights_profile="v8" で V8_QUALITY_WEIGHTS。
    v8.1: weights_profile="v8_1" または (未指定で) profile="scale30g" のとき V8_1_QUALITY_WEIGHTS
    (知識系・Wikipedia・高品質 QA を厚くし、コード単体・Web ノイズを下げたバランス)。
    weights_override (--weights) は常に最優先。
    """
    if profile not in PROFILES:
        raise SystemExit(f"エラー: 未知の profile: {profile!r} (利用可能: {list(PROFILES)})")
    total_bytes = int(PROFILES[profile]["target_mib"] * MIB * float(scale))
    if weights_profile == "v8_1" or (weights_profile is None and profile == "scale30g"):
        weights = {name: float(V8_1_QUALITY_WEIGHTS.get(name, SOURCES[name]["weight"])) for name in selected}
    elif weights_profile == "v8":
        weights = {name: float(V8_QUALITY_WEIGHTS.get(name, SOURCES[name]["weight"])) for name in selected}
    else:
        weights = {name: float(SOURCES[name]["weight"]) for name in selected}
    if weights_override:
        for k, v in weights_override.items():
            if k in weights:
                weights[k] = v
    wsum = sum(max(w, 0.0) for w in weights.values())
    if wsum <= 0:
        raise SystemExit("エラー: ソースの重み合計が 0 です")
    plan: List[Dict[str, Any]] = []
    for name in selected:
        spec = SOURCES[name]
        target = int(total_bytes * max(weights[name], 0.0) / wsum)
        item = dict(spec)
        item.update({
            "name": name,
            "weight": weights[name],
            "target_bytes": target,
        })
        plan.append(item)
    return plan


_MARKUP_TAG_RE = re.compile(r"<[A-Za-z!/][^>\n]{0,60}>")


def _is_markup_dump(text: str, max_tags: int = 6, max_ratio: float = 0.12) -> bool:
    """v10: HTML/XML タグが多すぎる文書 (タグ反復ループの学習源) を弾く。"""
    s = str(text or "")
    if "<" not in s or ">" not in s:
        return False
    tags = _MARKUP_TAG_RE.findall(s)
    if len(tags) >= max_tags:
        return True
    if tags and sum(len(t) for t in tags) / max(1, len(s)) > max_ratio:
        return True
    return False


def fetch_source(item: Dict[str, Any], out_dir: str, max_docs: Optional[int] = None,
                 min_chars: int = 20, dry_run: bool = False, retries: int = 1,
                 verbose: bool = True, dedup_filter: Any = None,
                 v7_clean: bool = True, v7_max_chars: int = 12000) -> Dict[str, Any]:
    """1 ソースをストリーミング取得して {name}.jsonl に書く。例外は dict で返す。

    ``dedup_filter`` (kouun.dedup.NearDuplicateFilter) を渡すと、完全重複・
    MinHash 近重複・壊れ文をまとめて除外する (v5 データ純化。既定で有効)。
    """
    name = item["name"]
    out_jsonl = os.path.join(out_dir, f"{name}.jsonl")
    result: Dict[str, Any] = {
        "name": name,
        "dataset": item["dataset"],
        "config": item.get("config"),
        "split": item.get("split", "train"),
        "license": item["license"],
        "url": item["url"],
        "description": item["description"],
        "weight": item["weight"],
        "target_bytes": item["target_bytes"],
        "output": os.path.basename(out_jsonl),
        "docs": 0,
        "bytes": 0,
        "chars": 0,
        "status": "dry_run" if dry_run else "pending",
        "error": None,
        "duration_s": 0.0,
        "dedup_skipped": {"short_or_noise": 0, "exact_duplicates": 0, "near_duplicates": 0},
        "v7_cleaned": {"enabled": bool(v7_clean), "dropped": 0, "reasons": {},
                       "cut_long": 0, "noise_lines": 0, "repeat_lines": 0},
    }
    if dry_run:
        return result

    t0 = time.time()
    docs = 0
    skipped_short = 0
    skipped_exact = 0
    skipped_near = 0
    nbytes = 0
    nchars = 0
    v7_stats = {"enabled": bool(v7_clean), "dropped": 0, "reasons": {},
                "cut_long": 0, "noise_lines": 0, "repeat_lines": 0}
    status = "exhausted"      # データセットを最後まで読み切った
    err: Optional[str] = None
    ds = None
    attempt = 0
    while True:
        try:
            ds = load_hf_dataset(item["dataset"], item.get("config"), item.get("split", "train"))
            break
        except Exception as e:  # noqa: BLE001
            attempt += 1
            if attempt > retries:
                err = f"{type(e).__name__}: {e}"
                status = "error"
                break
            if verbose:
                print(f"[{name}] 読込失敗 ({e}); {attempt} 回目を再試行します ...", flush=True)
            time.sleep(2.0)
    if ds is not None:
        try:
            with open(out_jsonl, "w", encoding="utf-8") as f:
                last_log = time.time()
                from kouun.dedup import clean_code_text, strip_filler_prefix
                clean_code = bool(item.get("clean_code", False))
                for text in iter_source_texts(ds, item):
                    if clean_code:
                        text = clean_code_text(text)
                    # v6.1: 「もちろんです。」等の低情報量な定型先頭句を整える (本文が続く場合だけ)
                    text = strip_filler_prefix(text)
                    # v7: 徹底掃除 (超長文カット / 記号羅列 / 文字化け / 反復行 / 硬すぎる文語の抑制)
                    if v7_clean and text:
                        from kouun.dedup import v7_clean_document
                        text, v7_info = v7_clean_document(text, max_chars=int(v7_max_chars), min_chars=0)
                        v7_stats["cut_long"] += int(bool(v7_info.cut_long))
                        v7_stats["noise_lines"] += int(v7_info.noise_lines)
                        v7_stats["repeat_lines"] += int(v7_info.repeat_lines)
                        if v7_info.dropped:
                            v7_stats["dropped"] += 1
                            r = str(v7_info.reason or "dropped")
                            v7_stats["reasons"][r] = int(v7_stats["reasons"].get(r, 0)) + 1
                            continue
                    if not text or len(text) < min_chars:
                        skipped_short += 1
                        continue
                    # v10: HTML/XML タグだらけの Web 文書を除外 (タグ反復ループの学習源を減らす)
                    if not clean_code and _is_markup_dump(text):
                        skipped_short += 1
                        continue
                    if dedup_filter is not None:
                        keep, reason = dedup_filter.accept(text)
                        if not keep:
                            if reason == "noise":
                                skipped_short += 1
                            elif reason == "exact":
                                skipped_exact += 1
                            else:
                                skipped_near += 1
                            continue
                    line = json.dumps({"text": text, "source": name}, ensure_ascii=False)
                    f.write(line + "\n")
                    docs += 1
                    nbytes += len(line.encode("utf-8")) + 1
                    nchars += len(text)
                    if max_docs is not None and docs >= max_docs:
                        status = "max_docs"
                        break
                    if nbytes >= item["target_bytes"]:
                        status = "target_reached"
                        break
                    if verbose and time.time() - last_log >= 5.0:
                        print(f"[{name}] {docs:,} docs  {nbytes / MIB:.1f}/{item['target_bytes'] / MIB:.1f} MiB",
                              flush=True)
                        last_log = time.time()
        except KeyboardInterrupt:
            status = "interrupted"
            raise
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"
            status = "partial_error" if docs > 0 else "error"
    result.update({
        "docs": docs,
        "bytes": nbytes,
        "chars": nchars,
        "status": status,
        "error": err,
        "duration_s": round(time.time() - t0, 2),
        "dedup_skipped": {"short_or_noise": skipped_short, "exact_duplicates": skipped_exact,
                          "near_duplicates": skipped_near},
        "v7_cleaned": v7_stats,
    })
    if verbose:
        msg = f"[{name}] {status}: {docs:,} docs, {nbytes / MIB:.2f} MiB, {result['duration_s']}s"
        if skipped_short or skipped_exact or skipped_near:
            msg += f"  (dedup: noise={skipped_short:,} exact={skipped_exact:,} near={skipped_near:,})"
        if err:
            msg += f"  ({err})"
        print(msg, flush=True)
    return result


def prepare_corpus(profile: str, out_dir: str, sources: Optional[str] = None,
                   scale: float = 1.0, max_docs: Optional[str] = None,
                   weights: Optional[str] = None, min_chars: int = 20,
                   dry_run: bool = False, retries: int = 1, verbose: bool = True,
                   dedup: bool = True, near_dup: bool = True,
                   v7_clean: bool = True, v7_max_chars: int = 12000,
                   weights_profile: Optional[str] = None) -> Dict[str, Any]:
    """多ソースコーパスを取得して manifest.json を書く。manifest dict を返す。

    v5: ``dedup=True`` (既定) で全ソース共通の完全重複 + MinHash 近重複 + 壊れ文フィルタを通す。
    v8.1: profile="scale30g" 既定または weights_profile="v8_1" で V8_1_QUALITY_WEIGHTS、
    weights_profile="v8" で従来の V8_QUALITY_WEIGHTS を使う。
    """
    selected = parse_sources(sources)
    plan = build_plan(profile, selected, scale=scale, weights_override=parse_weights(weights),
                      weights_profile=weights_profile)
    max_docs_all, max_docs_per = parse_max_docs(max_docs)
    os.makedirs(out_dir, exist_ok=True)

    dedup_filter = None
    if dedup and not dry_run:
        from kouun.dedup import NearDuplicateFilter
        dedup_filter = NearDuplicateFilter(enabled=True, near_dup=near_dup, min_chars=min_chars)

    if verbose:
        print(f"プロファイル: {profile} ({PROFILES[profile]['note']})  scale={scale}  "
              f"目標合計={sum(p['target_bytes'] for p in plan) / MIB:.1f} MiB  min_chars={min_chars}  "
              f"dedup={'on' if dedup else 'off'}  dry_run={dry_run}", flush=True)
        for p in plan:
            print(f"  - {p['name']:<12} {p['target_bytes'] / MIB:7.1f} MiB  "
                  f"{p['dataset']}"
                  + (f" [{p['config']}]" if p.get('config') else "")
                  + f"  license={p['license']}  {p['url']}", flush=True)

    sources_out: List[Dict[str, Any]] = []
    errors: List[Dict[str, str]] = []
    for p in plan:
        per_cap = max_docs_per.get(p["name"], max_docs_all)
        try:
            res = fetch_source(p, out_dir, max_docs=per_cap, min_chars=min_chars,
                               dry_run=dry_run, retries=retries, verbose=verbose,
                               dedup_filter=dedup_filter,
                               v7_clean=v7_clean, v7_max_chars=v7_max_chars)
        except Exception as e:  # noqa: BLE001  (想定外の例外でも残りソースを続行)
            res = {
                "name": p["name"], "dataset": p["dataset"], "config": p.get("config"),
                "split": p.get("split", "train"), "license": p["license"], "url": p["url"],
                "description": p["description"], "weight": p["weight"],
                "target_bytes": p["target_bytes"], "output": f"{p['name']}.jsonl",
                "docs": 0, "bytes": 0, "chars": 0, "status": "error",
                "error": f"{type(e).__name__}: {e}", "duration_s": 0.0,
                "dedup_skipped": {"short_or_noise": 0, "exact_duplicates": 0, "near_duplicates": 0},
            }
        sources_out.append(res)
        if res.get("error") or res.get("status") in ("error", "partial_error"):
            errors.append({"name": res["name"], "status": res["status"], "error": str(res.get("error"))})

    manifest: Dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "profile": profile,
        "profile_target_mib": PROFILES[profile]["target_mib"],
        "weights_profile": weights_profile or ("v8_1" if profile == "scale30g" else "default"),
        "scale": scale,
        "min_chars": min_chars,
        "max_docs": max_docs,
        "dry_run": dry_run,
        "dedup": {
            "enabled": bool(dedup), "near_dup": bool(near_dup and dedup),
            "stats": (dedup_filter.stats.as_dict() if dedup_filter is not None else None),
        },
        "v7_clean": {"enabled": bool(v7_clean), "max_chars": int(v7_max_chars)},
        "total_target_bytes": sum(p["target_bytes"] for p in plan),
        "total_docs": sum(s["docs"] for s in sources_out),
        "total_bytes": sum(s["bytes"] for s in sources_out),
        "total_chars": sum(s["chars"] for s in sources_out),
        "sources": sources_out,
        "errors": errors,
    }
    manifest_path = os.path.join(out_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    if verbose:
        print(f"\n=== 完了: {manifest['total_docs']:,} docs, {manifest['total_bytes'] / MIB:.2f} MiB "
              f"→ {out_dir}/manifest.json ===", flush=True)
        ok = [s for s in sources_out if s["status"] not in ("error", "partial_error")]
        print(f"OK: {len(ok)}/{len(sources_out)} ソース, エラー: {len(errors)}", flush=True)
        for e in errors:
            print(f"  ! {e['name']}: {e['status']} - {e['error']}", flush=True)
    return manifest


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description="多ソース学習データ取得（HF datasets streaming, 非 gated 13 ソース）")
    p.add_argument("--profile", default="starter", choices=list(PROFILES.keys()),
                   help="starter (~150MB) | standard (~750MB) | large (~2200MB) | scale30g (30GB, rolling shards)")
    p.add_argument("--weights-profile", default=None, choices=["default", "v8", "v8_1"],
                   help="v8.1: 知識密度重視バランス (v8_1; scale30g の既定) / v8: 従来バランス")
    p.add_argument("--out-dir", default=os.path.join("data", "corpus"),
                   help="出力先ディレクトリ (既定: data/corpus)")
    p.add_argument("--sources", default=None,
                   help="取得するソースをカンマ区切りで指定 (既定: 全 13 ソース)。例: wiki_ja,fineweb_ja,tinystories,code_ja,oasst_ja,dolly_en,oasst_en")
    p.add_argument("--scale", type=float, default=1.0,
                   help="プロファイルの目標量に掛ける係数 (例: 0.5 で半分, 2.0 で倍)")
    p.add_argument("--max-docs", default=None,
                   help="各ソースの最大文書数。整数 (全ソース共通) または 'wiki_ja=5000,code_ja=1000' 形式")
    p.add_argument("--weights", default=None,
                   help="ソース比率(重み)の上書き。例: 'wiki_ja=30,fineweb_ja=40'")
    p.add_argument("--min-chars", type=int, default=20, help="これより短い文書は除外 (既定 20)")
    p.add_argument("--dedup", action=argparse.BooleanOptionalAction, default=True,
                   help="v5 データ純化: 正規化テキスト完全重複 + Shingle 近重複 + 壊れ文ノイズを除外 (既定 on)")
    p.add_argument("--near-dup", action=argparse.BooleanOptionalAction, default=True,
                   help="Shingle (n-gram ハッシュ) MinHash の近重複排除も行う (既定 on)")
    p.add_argument("--v7-clean", action=argparse.BooleanOptionalAction, default=True,
                   help="v7 徹底掃除: 超長文カット・記号羅列/文字化け/反復行除去・硬すぎる文語比率の抑制 (既定 on)")
    p.add_argument("--v7-max-chars", type=int, default=12000,
                   help="v7 徹底掃除の 1 文書あたり最大文字数 (超長文はここでカット, 既定 12000)")
    p.add_argument("--dry-run", action="store_true",
                   help="取得せずに計画（ソース・ライセンス・予算）と manifest だけ出力")
    p.add_argument("--retries", type=int, default=1, help="ソース読込失敗時の再試行回数 (既定 1)")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)

    prepare_corpus(
        profile=args.profile, out_dir=args.out_dir, sources=args.sources, scale=args.scale,
        max_docs=args.max_docs, weights=args.weights, min_chars=args.min_chars,
        dry_run=args.dry_run, retries=args.retries, verbose=not args.quiet,
        dedup=args.dedup, near_dup=args.near_dup,
        v7_clean=args.v7_clean, v7_max_chars=args.v7_max_chars,
        weights_profile=args.weights_profile,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
