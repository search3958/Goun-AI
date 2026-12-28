#!/usr/bin/env python3
"""孤雲LLM v4 — クリーン SFT データセット生成 (日本語 + 英語の指示→回答を統一形式で)。

`train.py --sft-data <この出力> --sft-frac 0.15` (または `--sft-dir <出力先ディレクトリ>`)
で、学習のラスト区間だけ高品質な指示→回答データへ重み付けして仕上げるためのデータを作ります。

出力形式 (`kouun.data.format_qa` と `chat.py` のプロンプト形式に完全一致):
  - 日本語: ``## 指示\\n<question>\\n## 回答\\n<answer>``
  - 英語  : ``## Instruction\\n<question>\\n## Response\\n<answer>``
  - 入力コンテキストがある場合は ``## 入力`` / ``## Input`` を挟む。

収録ソース (すべて非 gated・HF datasets-server で実在確認済み):
  oasst_ja   llm-jp/oasst2-33k-ja                     Apache-2.0  日本語対話 (1 ターンずつ)
  dolly_ja   kunishou/databricks-dolly-15k-ja         Apache-2.0  日本語指示→回答
  code_ja    ronantakizawa/python-code-instructions-japanese  MIT 日本語コード指示→回答
  oasst_en   OpenAssistant/oasst1 (lang=en)           Apache-2.0  英語対話 (木構造を会話に再構成)
  dolly_en   databricks/databricks-dolly-15k          Apache-2.0  英語指示→回答
  alpaca_en  yahma/alpaca-cleaned                     Apache-2.0  英語指示→回答
  code_en    sahil2801/CodeAlpaca-20k                 Apache-2.0  英語コード指示→回答

使い方:
  # 計画だけ確認 (ネットワーク不要)
  python scripts/prepare_sft.py --dry-run

  # 生成 (既定: data/sft/sft.jsonl + data/sft/sft_manifest.json)
  python scripts/prepare_sft.py --out data/sft/sft.jsonl --max-per-source 12000

  # 学習 (ラスト 15% を SFT フェーズに)
  python scripts/train.py --data data/corpus,... --sft-data data/sft/sft.jsonl --sft-frac 0.15 --sft-ratio 0.7 ...

※ テスト問の答えを直接書くようなカンニングは一切しない。汎用の多言語指示→回答のみ。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

MIB = 1024 * 1024

SFT_SOURCES: Dict[str, Dict[str, Any]] = {
    "oasst_ja": {
        "dataset": "llm-jp/oasst2-33k-ja",
        "config": None,
        "split": "train",
        "extractor": "oasst_ja_pairs",
        "license": "Apache-2.0",
        "url": "https://huggingface.co/datasets/llm-jp/oasst2-33k-ja",
        "description": "日本語対話 (OASST2-33k-ja): user/assistant ターンを 1 問 1 答に整形",
    },
    "dolly_ja": {
        "dataset": "kunishou/databricks-dolly-15k-ja",
        "config": None,
        "split": "train",
        "extractor": "qa",
        "license": "Apache-2.0",
        "url": "https://huggingface.co/datasets/kunishou/databricks-dolly-15k-ja",
        "description": "日本語指示→回答 (dolly-15k 日本語版)",
    },
    "code_ja": {
        "dataset": "ronantakizawa/python-code-instructions-japanese",
        "config": None,
        "split": "train",
        "extractor": "qa",
        "license": "MIT",
        "url": "https://huggingface.co/datasets/ronantakizawa/python-code-instructions-japanese",
        "description": "日本語コード指示→回答 (input があれば ## 入力 へ)",
    },
    "oasst_en": {
        "dataset": "OpenAssistant/oasst1",
        "config": None,
        "split": "train",
        "extractor": "oasst1_en",
        "license": "Apache-2.0",
        "url": "https://huggingface.co/datasets/OpenAssistant/oasst1",
        "description": "英語対話 (OASST1): メッセージ木を会話に再構成",
    },
    "dolly_en": {
        "dataset": "databricks/databricks-dolly-15k",
        "config": None,
        "split": "train",
        "extractor": "qa",
        "license": "Apache-2.0",
        "url": "https://huggingface.co/datasets/databricks/databricks-dolly-15k",
        "description": "英語指示→回答 (多カテゴリ)",
    },
    "alpaca_en": {
        "dataset": "yahma/alpaca-cleaned",
        "config": None,
        "split": "train",
        "extractor": "qa",
        "license": "Apache-2.0",
        "url": "https://huggingface.co/datasets/yahma/alpaca-cleaned",
        "description": "英語指示→回答 (Alpaca cleaned)",
    },
    "code_en": {
        "dataset": "sahil2801/CodeAlpaca-20k",
        "config": None,
        "split": "train",
        "extractor": "qa",
        "license": "Apache-2.0",
        "url": "https://huggingface.co/datasets/sahil2801/CodeAlpaca-20k",
        "description": "英語コード指示→回答 (CodeAlpaca-20k)",
    },
    # ---- v6: 外部の高品質 JA/EN データセット (非 gated / 配布向きライセンスを HF API・datasets-server で実在確認済み) ----
    "jp_qa_reasoning": {
        "dataset": "hotchpotch/japanese-qa-reasoning-100k",
        "config": None,
        "split": "train",
        "extractor": "qa",
        "license": "ODC-By 1.0",
        "url": "https://huggingface.co/datasets/hotchpotch/japanese-qa-reasoning-100k",
        "description": "自然な日本語 Q&A + reasoning 100k (columns: question, answer, reasoning; ODC-By, gated=false 確認済み 2026-12-24)",
    },
    "jp_curated_chat": {
        "dataset": "Takenoko12345678/Japanese-SFT-Tengentoppa-Curated-12K",
        "config": None,
        "split": "train",
        "extractor": "messages_pairs",
        "license": "CC-BY-4.0",
        "url": "https://huggingface.co/datasets/Takenoko12345678/Japanese-SFT-Tengentoppa-Curated-12K",
        "description": "厳選された自然な日本語チャット (messages; CC-BY-4.0, gated=false 確認済み 2026-12-24)",
    },
    "smol_smoltalk": {
        "dataset": "HuggingFaceTB/smol-smoltalk",
        "config": None,
        "split": "train",
        "extractor": "messages_pairs",
        "license": "Apache-2.0",
        "url": "https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk",
        "description": "高品質英語対話 484k (messages; openhermes/smol-magpie/rewrite 等; Apache-2.0, gated=false 確認済み 2026-12-24)",
    },
    "gsm8k_en": {
        "dataset": "openai/gsm8k",
        "config": "main",
        "split": "train",
        "extractor": "gsm8k",
        "license": "MIT",
        "url": "https://huggingface.co/datasets/openai/gsm8k",
        "description": "英語の短い数学文章題 GSM8K main (MIT, gated=false 確認済み 2026-12-24)",
    },
}
#: v6: 生ヘッダ/ライセンス行を除去するコード系 SFT ソース
_CODE_SFT_SOURCES = {"code_ja", "code_en"}

#: 1 テキストあたりの上限 (seq_len 256〜512 の学習で 1 窓に収まりやすくする)
DEFAULT_MAX_CHARS = 6000
DEFAULT_MIN_CHARS = 16


def parse_source_names(sources_arg: Optional[str]) -> List[str]:
    if not sources_arg:
        return list(SFT_SOURCES.keys())
    names = [s.strip() for s in str(sources_arg).split(",") if s.strip()]
    unknown = [n for n in names if n not in SFT_SOURCES]
    if unknown:
        raise SystemExit(f"エラー: 未知の SFT ソース: {unknown}。利用可能: {list(SFT_SOURCES.keys())}")
    return names


def default_loader(name: str, config: Optional[str], split: str) -> Iterable[Any]:
    """Hugging Face datasets をストリーミングで開く (非 gated)。"""
    try:
        from datasets import load_dataset
    except ImportError as e:  # noqa: BLE001
        raise ImportError("Hugging Face datasets を使うには `pip install datasets` が必要です") from e
    if config:
        return load_dataset(name, config, split=split, streaming=True)
    return load_dataset(name, split=split, streaming=True)


def _format_oasst_ja_pairs(record: Any) -> List[str]:
    """oasst2-33k-ja の conversations を 1 問 1 答ずつの ## 指示/## 回答 に整形。"""
    from kouun.data import format_qa

    if not isinstance(record, dict):
        return []
    conv = record.get("conversations") or record.get("messages") or []
    if not isinstance(conv, list):
        return []
    out: List[str] = []
    pending: Optional[str] = None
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
            pending = content
        elif role in ("assistant", "gpt", "bot") and pending:
            out.append(format_qa(pending, content))
            pending = None
    return out


def _format_messages_pairs(record: Any, max_pairs: int = 4) -> List[str]:
    """messages / conversations (user→assistant) を 1 問 1 答の ## 指示/## 回答 に整形する。"""
    from kouun.data import format_qa

    if not isinstance(record, dict):
        return []
    conv = record.get("messages") or record.get("conversations") or []
    if not isinstance(conv, list):
        return []
    out: List[str] = []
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
            out.append(format_qa(pending, content))
            pending = None
            if len(out) >= int(max_pairs):
                break
    return out


_GSM_ANNOT_RE = re.compile(r"<<([^<>]+)>>(\d[\d.,]*)?")


def _gsm_annot(inner: str) -> str:
    if "=" in inner:
        expr, val = inner.rsplit("=", 1)
        return f"{expr.strip()} = {val.strip()}"
    return inner.strip()


def _gsm_annot_sub(m) -> str:
    """v6.1: ``<<式=値>>値`` の値を重複させない (prepare_corpus と共通の整形)。"""
    inner = m.group(1)
    tail = m.group(2)
    if "=" in inner:
        expr, val = inner.rsplit("=", 1)
        val_s = val.strip()
        if tail is not None and tail.strip() == val_s:
            return val_s
        return f"{expr.strip()} = {val_s}"
    return inner.strip()


def _format_gsm8k(record: Any) -> List[str]:
    """GSM8K の question/answer を ## Instruction/## Response に整形 (<<...>> 注釈を読みやすく)。"""
    from kouun.data import format_qa

    if not isinstance(record, dict):
        return []
    q = record.get("question")
    a = record.get("answer")
    if not isinstance(q, str) or not isinstance(a, str) or not q.strip() or not a.strip():
        return []
    a = _GSM_ANNOT_RE.sub(_gsm_annot_sub, a)
    a = a.replace("####", "The answer is").strip()
    return [format_qa(q.strip(), a)]


def sft_texts_from_record(record: Any, extractor: str) -> List[str]:
    """1 レコードから SFT テキスト (複数の場合あり) を取り出す。"""
    if extractor == "oasst_ja_pairs":
        return _format_oasst_ja_pairs(record)
    if extractor == "messages_pairs":
        return _format_messages_pairs(record)
    if extractor == "gsm8k":
        return _format_gsm8k(record)
    if extractor == "qa":
        from kouun.data import format_qa, QA_PAIR_KEYS, CONTEXT_KEYS, extract_text

        if isinstance(record, dict):
            lower = {str(k).lower(): k for k in record.keys()}
            for qk, ak in QA_PAIR_KEYS:
                if qk in lower and ak in lower:
                    q = record[lower[qk]]
                    a = record[lower[ak]]
                    if isinstance(q, str) and isinstance(a, str) and (q.strip() or a.strip()):
                        ctx = ""
                        for ck in CONTEXT_KEYS:
                            if ck in lower and ck != qk:
                                cv = record[lower[ck]]
                                if isinstance(cv, str) and cv.strip():
                                    ctx = cv.strip()
                                    break
                        return [format_qa(q.strip(), a.strip(), ctx)]
        t = extract_text(record)
        return [t] if t else []
    raise ValueError(f"unknown SFT extractor: {extractor!r}")


def iter_sft_texts(records: Iterable[Any], extractor: str) -> Iterator[str]:
    """レコード列から SFT テキストを順に返す (oasst1_en は木構造を会話に再構成)。"""
    if extractor == "oasst1_en":
        from scripts.prepare_corpus import build_oasst1_conversations

        for text in build_oasst1_conversations(records, lang="en"):
            yield text
        return
    for rec in records:
        for text in sft_texts_from_record(rec, extractor):
            if text:
                yield text


def _template_kind(text: str) -> str:
    has_ja = ("## 指示\n" in text) and ("## 回答\n" in text)
    has_en = ("## Instruction\n" in text) and ("## Response\n" in text)
    if has_ja and not has_en:
        return "ja"
    if has_en and not has_ja:
        return "en"
    if has_ja and has_en:
        return "mixed"
    return "raw"


_MARKUP_TAG_RE = re.compile(r"<[A-Za-z!/][^>\n]{0,60}>")


def is_markup_noisy_text(text: str, max_tags: int = 3, max_ratio: float = 0.10) -> bool:
    """v10: HTML/XML タグが多すぎる文書を弾く (タグ反復ループの学習源を減らす)。

    タグが max_tags 個以上、または文字数に占めるタグ文字の割合が max_ratio を超えたら True。
    コード系ソースには使わない。
    """
    s = str(text or "")
    if "<" not in s or ">" not in s:
        return False
    tags = _MARKUP_TAG_RE.findall(s)
    if len(tags) >= max_tags:
        return True
    if tags and sum(len(t) for t in tags) / max(1, len(s)) > max_ratio:
        return True
    return False


def prepare_sft(out_path: str, sources: Optional[str] = None, profile: str = "default",
                max_per_source: Optional[int] = 12000, min_chars: int = DEFAULT_MIN_CHARS,
                max_chars: int = DEFAULT_MAX_CHARS, dry_run: bool = False,
                loader: Optional[Callable[[str, Optional[str], str], Iterable[Any]]] = None,
                verbose: bool = True, dedup: bool = True, near_dup: bool = True,
                include_practical: Optional[bool] = None,
                include_v7_dense: Optional[bool] = None,
                include_v8_dense: Optional[bool] = None,
                include_v10_dense: Optional[bool] = None,
                v8_dense_weight: float = 1.0,
                v10_dense_weight: float = 1.0,
                max_synthetic_per_source: Optional[int] = None) -> Dict[str, Any]:
    """SFT データセット (JSONL: {"text": ..., "source": ...}) と manifest を作る。

    v5: ``dedup=True`` (既定) で正規化テキスト完全重複 + Shingle MinHash 近重複 + 壊れ文フィルタを通す。
    v6: ``include_practical`` (既定: 実運用 loader では True / 差し替え loader では False) で
        高品質・実用合成 SFT (scripts/build_practical_sft.py) を自動統合する。
    v7: ``include_v7_dense`` (既定: 実運用 loader では True / 差し替え loader では False) で
        10 分予算向け超高密度 SFT (scripts/build_v7_dense_sft.py) を自動統合する。
    v8.1: 合成 SFT (practical / v7_dense / v8_dense) には ``max_per_source`` を掛けず、
        ``max_synthetic_per_source`` (既定 None = 無制限) で別枠に制御する
        (以前は --max-per-source 4000 で v8_dense が途中で打ち切られていたバグを修正)。
    """
    if include_practical is None:
        include_practical = (loader is None)
    if include_v7_dense is None:
        include_v7_dense = (loader is None)
    if include_v8_dense is None:
        include_v8_dense = (loader is None)
    if include_v10_dense is None:
        include_v10_dense = (loader is None)
    names = parse_source_names(sources)
    load = loader or default_loader
    out_dir = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(out_dir, exist_ok=True)
    manifest_path = os.path.join(out_dir, "sft_manifest.json")

    from kouun.dedup import NearDuplicateFilter, clean_code_text, is_filler_only_answer, strip_filler_prefix
    dedup_filter = NearDuplicateFilter(enabled=bool(dedup), near_dup=bool(near_dup),
                                       min_chars=min_chars)
    stats_rows: List[Dict[str, Any]] = []
    total_docs = 0
    total_bytes = 0
    template_counts = {"ja": 0, "en": 0, "mixed": 0, "raw": 0}
    seen_hashes = set()
    t0 = time.time()

    if verbose:
        print(f"=== prepare_sft: {len(names)} ソース → {out_path} "
              f"(max_per_source={max_per_source}, max_synthetic_per_source={max_synthetic_per_source}, "
              f"min_chars={min_chars}, max_chars={max_chars}, "
              f"dedup={'on' if dedup else 'off'}, dry_run={dry_run}) ===", flush=True)
        for n in names:
            sp = SFT_SOURCES[n]
            print(f"  - {n:<10} {sp['dataset']}  [{sp['license']}]  {sp['description']}", flush=True)

    f_out = None
    if not dry_run:
        f_out = open(out_path, "w", encoding="utf-8")
    try:
        for n in names:
            spec = SFT_SOURCES[n]
            row: Dict[str, Any] = {
                "name": n, "dataset": spec["dataset"], "license": spec["license"],
                "url": spec["url"], "docs": 0, "skipped": 0, "bytes": 0,
                "template_counts": {"ja": 0, "en": 0, "mixed": 0, "raw": 0},
                "status": "dry_run" if dry_run else "ok", "error": None,
            }
            if dry_run:
                stats_rows.append(row)
                continue
            try:
                records = load(spec["dataset"], spec.get("config"), spec.get("split", "train"))
                for text in iter_sft_texts(records, spec["extractor"]):
                    text = (text or "").strip()
                    if n in _CODE_SFT_SOURCES:
                        text = clean_code_text(text)
                    # v6.1: 「もちろんです。」等の定型先頭句は外し、定型句だけの回答は除外
                    text = strip_filler_prefix(text)
                    if is_filler_only_answer(text):
                        row["skipped"] += 1
                        continue
                    if len(text) < min_chars or len(text) > max_chars:
                        row["skipped"] += 1
                        continue
                    # v10: HTML/XML タグだらけの文書 (タグ反復ループの学習源) を除外 (コード系は対象外)
                    if n not in _CODE_SFT_SOURCES and is_markup_noisy_text(text):
                        row["skipped"] += 1
                        continue
                    if dedup:
                        keep, _reason = dedup_filter.accept(text)
                        if not keep:
                            row["skipped"] += 1
                            continue
                    else:
                        h = hashlib.blake2b(text.encode("utf-8"), digest_size=12).hexdigest()
                        if h in seen_hashes:
                            row["skipped"] += 1
                            continue
                        seen_hashes.add(h)
                    line = json.dumps({"text": text, "source": n}, ensure_ascii=False)
                    f_out.write(line + "\n")
                    row["docs"] += 1
                    total_docs += 1
                    nb = len(line.encode("utf-8")) + 1
                    row["bytes"] += nb
                    total_bytes += nb
                    kind = _template_kind(text)
                    row["template_counts"][kind] += 1
                    template_counts[kind] += 1
                    if max_per_source is not None and row["docs"] >= int(max_per_source):
                        row["status"] = "max_per_source"
                        break
            except Exception as e:  # noqa: BLE001
                row["status"] = "partial_error" if row["docs"] > 0 else "error"
                row["error"] = f"{type(e).__name__}: {e}"
            stats_rows.append(row)
            if verbose:
                print(f"  [{n}] {row['status']}: {row['docs']:,} docs, "
                      f"{row['bytes'] / MIB:.2f} MiB, skipped={row['skipped']:,}, "
                      f"templates={row['template_counts']}"
                      + (f"  ({row['error']})" if row["error"] else ""), flush=True)
        # ---- v6: 高品質・実用合成 SFT (自己認識/聞き返し/わからない/説明vsコード/基礎タスク) ----
        practical_docs = 0
        if include_practical:
            from scripts.build_practical_sft import iter_practical_examples
            pro_w = {"name": "practical_sft", "dataset": "synthetic (scripts/build_practical_sft.py)",
                     "license": "project-origin (MIT 相当)", "url": None, "docs": 0, "skipped": 0,
                     "bytes": 0, "template_counts": {"ja": 0, "en": 0, "mixed": 0, "raw": 0},
                     "status": "dry_run", "error": None}
            for item in iter_practical_examples():
                text = (item.get("text") or "").strip()
                if not text:
                    continue
                kind = _template_kind(text)
                if dry_run:
                    pro_w["docs"] += 1
                    pro_w["template_counts"][kind] += 1
                    continue
                line = json.dumps({"text": text, "source": "practical_sft",
                                   "category": item.get("category")}, ensure_ascii=False)
                f_out.write(line + "\n")
                pro_w["docs"] += 1
                practical_docs += 1
                total_docs += 1
                nb = len(line.encode("utf-8")) + 1
                pro_w["bytes"] += nb
                total_bytes += nb
                pro_w["template_counts"][kind] += 1
                template_counts[kind] += 1
                if max_synthetic_per_source is not None and pro_w["docs"] >= int(max_synthetic_per_source):
                    pro_w["status"] = "max_synthetic_per_source"
                    break
            if pro_w["status"] not in ("max_synthetic_per_source",):
                pro_w["status"] = "dry_run" if dry_run else "ok"
            stats_rows.append(pro_w)
            if verbose:
                print(f"  [practical_sft] {pro_w['status']}: {pro_w['docs']:,} docs, "
                      f"templates={pro_w['template_counts']}", flush=True)
        # ---- v7: 超高密度 SFT (基礎知識 QA / 数学過程 / 挨拶 / Abstention / 形式タスク / 対訳) ----
        v7_dense_docs = 0
        if include_v7_dense:
            from scripts.build_v7_dense_sft import iter_v7_dense_examples
            v7_w = {"name": "v7_dense_sft", "dataset": "synthetic (scripts/build_v7_dense_sft.py)",
                    "license": "project-origin (MIT 相当)", "url": None, "docs": 0, "skipped": 0,
                    "bytes": 0, "template_counts": {"ja": 0, "en": 0, "mixed": 0, "raw": 0},
                    "status": "dry_run", "error": None}
            v7_cat_counts: Dict[str, int] = {}
            for item in iter_v7_dense_examples():
                text = (item.get("text") or "").strip()
                if not text:
                    continue
                kind = _template_kind(text)
                cat = str(item.get("category", "dense"))
                if dry_run:
                    v7_w["docs"] += 1
                    v7_w["template_counts"][kind] += 1
                    v7_cat_counts[cat] = v7_cat_counts.get(cat, 0) + 1
                    continue
                line = json.dumps({"text": text, "source": "v7_dense_sft", "category": cat},
                                  ensure_ascii=False)
                f_out.write(line + "\n")
                v7_w["docs"] += 1
                v7_dense_docs += 1
                total_docs += 1
                nb = len(line.encode("utf-8")) + 1
                v7_w["bytes"] += nb
                total_bytes += nb
                v7_w["template_counts"][kind] += 1
                template_counts[kind] += 1
                v7_cat_counts[cat] = v7_cat_counts.get(cat, 0) + 1
                if max_synthetic_per_source is not None and v7_w["docs"] >= int(max_synthetic_per_source):
                    v7_w["status"] = "max_synthetic_per_source"
                    break
            if v7_w["status"] not in ("max_synthetic_per_source",):
                v7_w["status"] = "dry_run" if dry_run else "ok"
            v7_w["categories"] = v7_cat_counts
            stats_rows.append(v7_w)
            if verbose:
                print(f"  [v7_dense_sft] {v7_w['status']}: {v7_w['docs']:,} docs, "
                      f"categories={v7_cat_counts}, templates={v7_w['template_counts']}", flush=True)
        # ---- v8: 超高密度 SFT (知識拡充 / 短い式 1+2= / 論理 / コードvs説明 / Abstention 増量) ----
        v8_dense_docs = 0
        if include_v8_dense:
            from scripts.build_v8_dense_sft import iter_v8_dense_examples
            v8_w = {"name": "v8_dense_sft", "dataset": "synthetic (scripts/build_v8_dense_sft.py)",
                    "license": "project-origin (MIT 相当)", "url": None, "docs": 0, "skipped": 0,
                    "bytes": 0, "template_counts": {"ja": 0, "en": 0, "mixed": 0, "raw": 0},
                    "status": "dry_run", "error": None}
            v8_cat_counts: Dict[str, int] = {}
            v8_prio = 0
            for item in iter_v8_dense_examples(weight=float(v8_dense_weight)):
                text = (item.get("text") or "").strip()
                if not text:
                    continue
                kind = _template_kind(text)
                cat = str(item.get("category", "dense"))
                prio = bool(item.get("priority", False))
                if dry_run:
                    v8_w["docs"] += 1
                    v8_w["template_counts"][kind] += 1
                    v8_cat_counts[cat] = v8_cat_counts.get(cat, 0) + 1
                    if prio:
                        v8_prio += 1
                    continue
                line = json.dumps({"text": text, "source": "v8_dense_sft", "category": cat,
                                   "subcategory": item.get("subcategory"), "priority": prio},
                                  ensure_ascii=False)
                f_out.write(line + "\n")
                v8_w["docs"] += 1
                v8_dense_docs += 1
                total_docs += 1
                nb = len(line.encode("utf-8")) + 1
                v8_w["bytes"] += nb
                total_bytes += nb
                v8_w["template_counts"][kind] += 1
                template_counts[kind] += 1
                v8_cat_counts[cat] = v8_cat_counts.get(cat, 0) + 1
                if prio:
                    v8_prio += 1
                if max_synthetic_per_source is not None and v8_w["docs"] >= int(max_synthetic_per_source):
                    v8_w["status"] = "max_synthetic_per_source"
                    break
            if v8_w["status"] not in ("max_synthetic_per_source",):
                v8_w["status"] = "dry_run" if dry_run else "ok"
            v8_w["categories"] = v8_cat_counts
            v8_w["priority_docs"] = v8_prio
            stats_rows.append(v8_w)
            if verbose:
                print(f"  [v8_dense_sft] {v8_w['status']}: {v8_w['docs']:,} docs "
                      f"(priority {v8_prio:,}, weight={v8_dense_weight}), "
                      f"categories={v8_cat_counts}, templates={v8_w['template_counts']}", flush=True)
        # ---- v10: 位取り算数 + 基礎事実 + HTML 衛生の超高密度 SFT ----
        v10_dense_docs = 0
        if include_v10_dense:
            from scripts.build_v10_dense_sft import iter_v10_dense_examples
            v10_w = {"name": "v10_dense_sft", "dataset": "synthetic (scripts/build_v10_dense_sft.py)",
                     "license": "project-origin (MIT 相当)", "url": None, "docs": 0, "skipped": 0,
                     "bytes": 0, "template_counts": {"ja": 0, "en": 0, "mixed": 0, "raw": 0},
                     "status": "dry_run", "error": None}
            v10_cat_counts: Dict[str, int] = {}
            v10_prio = 0
            for item in iter_v10_dense_examples(weight=float(v10_dense_weight)):
                text = (item.get("text") or "").strip()
                if not text:
                    continue
                kind = _template_kind(text)
                cat = str(item.get("category", "dense"))
                prio = bool(item.get("priority", False))
                if dry_run:
                    v10_w["docs"] += 1
                    v10_w["template_counts"][kind] += 1
                    v10_cat_counts[cat] = v10_cat_counts.get(cat, 0) + 1
                    if prio:
                        v10_prio += 1
                    continue
                line = json.dumps({"text": text, "source": "v10_dense_sft", "category": cat,
                                   "subcategory": item.get("subcategory"), "priority": prio},
                                  ensure_ascii=False)
                f_out.write(line + "\n")
                v10_w["docs"] += 1
                v10_dense_docs += 1
                total_docs += 1
                nb = len(line.encode("utf-8")) + 1
                v10_w["bytes"] += nb
                total_bytes += nb
                v10_w["template_counts"][kind] += 1
                template_counts[kind] += 1
                v10_cat_counts[cat] = v10_cat_counts.get(cat, 0) + 1
                if prio:
                    v10_prio += 1
                if max_synthetic_per_source is not None and v10_w["docs"] >= int(max_synthetic_per_source):
                    v10_w["status"] = "max_synthetic_per_source"
                    break
            if v10_w["status"] not in ("max_synthetic_per_source",):
                v10_w["status"] = "dry_run" if dry_run else "ok"
            v10_w["categories"] = v10_cat_counts
            v10_w["priority_docs"] = v10_prio
            stats_rows.append(v10_w)
            if verbose:
                print(f"  [v10_dense_sft] {v10_w['status']}: {v10_w['docs']:,} docs "
                      f"(priority {v10_prio:,}, weight={v10_dense_weight}), "
                      f"categories={v10_cat_counts}, templates={v10_w['template_counts']}", flush=True)
    finally:
        if f_out is not None:
            f_out.close()

    manifest: Dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "format": "JSONL {\"text\": str, \"source\": str} / 日本語=## 指示..## 回答, 英語=## Instruction..## Response",
        "out": os.path.basename(out_path),
        "profile": profile,
        "sources": names,
        "max_per_source": max_per_source,
        "max_synthetic_per_source": max_synthetic_per_source,
        "min_chars": min_chars,
        "max_chars": max_chars,
        "dedup": {
            "enabled": bool(dedup), "near_dup": bool(near_dup and dedup),
            "stats": dedup_filter.stats.as_dict(),
        },
        "dry_run": dry_run,
        "include_practical": bool(include_practical),
        "practical_docs": practical_docs,
        "include_v7_dense": bool(include_v7_dense),
        "v7_dense_docs": v7_dense_docs,
        "include_v8_dense": bool(include_v8_dense),
        "v8_dense_docs": v8_dense_docs,
        "v8_dense_weight": float(v8_dense_weight),
        "include_v10_dense": bool(include_v10_dense),
        "v10_dense_docs": v10_dense_docs,
        "v10_dense_weight": float(v10_dense_weight),
        "total_docs": total_docs,
        "total_bytes": total_bytes,
        "template_counts": template_counts,
        "source_stats": stats_rows,
        "duration_s": round(time.time() - t0, 2),
    }
    if not dry_run:
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)
    if verbose:
        print(f"=== 完了: {total_docs:,} docs, {total_bytes / MIB:.2f} MiB, "
              f"templates={template_counts}, {manifest['duration_s']}s → {out_path} ===", flush=True)
        if not dry_run and (template_counts["ja"] == 0 or template_counts["en"] == 0):
            print("  [注意] 日本語か英語のテンプレートが 0 件です。ソース指定を確認してください。", flush=True)
    return manifest


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="孤雲LLM v4 SFT データセット生成 (多言語 指示→回答)")
    p.add_argument("--out", default=os.path.join("data", "sft", "sft.jsonl"),
                   help="出力 JSONL (既定: data/sft/sft.jsonl)")
    p.add_argument("--sources", default=None,
                   help="使うソースをカンマ区切りで指定 (既定: 全 7 ソース)")
    p.add_argument("--max-per-source", type=int, default=12000,
                   help="1 ソースあたりの最大件数 (既定 12000, 0 以下で無制限。HF ソースだけに適用)")
    p.add_argument("--max-synthetic-per-source", type=int, default=0,
                   help="v8.1: 合成 SFT (practical/v7_dense/v8_dense) の 1 ソースあたり上限 (既定 0=無制限。"
                        "--max-per-source では打ち切らない)")
    p.add_argument("--min-chars", type=int, default=DEFAULT_MIN_CHARS)
    p.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS)
    p.add_argument("--profile", default="default")
    p.add_argument("--dedup", action=argparse.BooleanOptionalAction, default=True,
                   help="v5 データ純化: 完全重複 + Shingle MinHash 近重複 + 壊れ文ノイズを除外 (既定 on)")
    p.add_argument("--near-dup", action=argparse.BooleanOptionalAction, default=True,
                   help="Shingle (n-gram ハッシュ) MinHash の近重複排除も行う (既定 on)")
    p.add_argument("--dry-run", action="store_true", help="取得せず対象ソースだけ表示")
    p.add_argument("--include-practical", action=argparse.BooleanOptionalAction, default=True,
                   help="v6: 高品質・実用合成 SFT (scripts/build_practical_sft.py) を自動統合 (既定 on)")
    p.add_argument("--include-v7-dense", action=argparse.BooleanOptionalAction, default=True,
                   help="v7: 超高密度合成 SFT (scripts/build_v7_dense_sft.py) を自動統合 (既定 on)")
    p.add_argument("--include-v8-dense", action=argparse.BooleanOptionalAction, default=True,
                   help="v8: 超高密度合成 SFT (scripts/build_v8_dense_sft.py) を自動統合 (既定 on)")
    p.add_argument("--v8-dense-weight", type=float, default=1.0,
                   help="v8: priority 例のオーバーサンプリング倍率 (既定 1.0、例 2.0)")
    p.add_argument("--include-v10-dense", action=argparse.BooleanOptionalAction, default=True,
                   help="v10: 位取り算数+基礎事実+HTML衛生の超高密度合成 SFT (scripts/build_v10_dense_sft.py) を自動統合 (既定 on)")
    p.add_argument("--v10-dense-weight", type=float, default=1.0,
                   help="v10: priority 例のオーバーサンプリング倍率 (既定 1.0)")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args(argv)

    caps = args.max_per_source if (args.max_per_source is not None and args.max_per_source > 0) else None
    syn_caps = (args.max_synthetic_per_source
                if (args.max_synthetic_per_source is not None and args.max_synthetic_per_source > 0) else None)
    prepare_sft(
        out_path=args.out, sources=args.sources, profile=args.profile,
        max_per_source=caps, min_chars=args.min_chars, max_chars=args.max_chars,
        dry_run=args.dry_run, verbose=not args.quiet,
        dedup=args.dedup, near_dup=args.near_dup,
        include_practical=args.include_practical,
        include_v7_dense=args.include_v7_dense,
        include_v8_dense=args.include_v8_dense,
        include_v10_dense=args.include_v10_dense,
        v8_dense_weight=args.v8_dense_weight,
        v10_dense_weight=args.v10_dense_weight,
        max_synthetic_per_source=syn_caps,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
