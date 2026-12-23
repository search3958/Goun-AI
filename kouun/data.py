"""柔軟な学習データローダー。

対応入力:
  - ローカル: .txt / .md / .jsonl / .ndjson / .json / .csv / .tsv / .parquet
              ディレクトリを渡すと中を再帰的に読む（隠しファイル・非対応拡張子は無視）
  - Hugging Face datasets: ``load_dataset(name, config, split=split, streaming=True)``
              （``datasets`` パッケージが必要。インターネット接続がある環境で使える）

テキストの自動抽出:
  - 文字列そのもの
  - dict の "text" / "content" / "document" / "passage" / "sentence" / "article" など
  - "instruction" + "output" / "prompt" + "completion" / "question" + "answer" など
    → 会話形式（"## 指示 ... ## 回答 ..." または "## Instruction ... ## Response ..."）に整形
  - "messages" (OpenAI 形式) / "conversations" (ShareGPT 形式)
"""
from __future__ import annotations

import csv
import glob
import json
import os
import warnings
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence

import numpy as np

TEXT_EXTENSIONS = {".txt", ".md", ".markdown", ".text"}
JSONL_EXTENSIONS = {".jsonl", ".ndjson"}
JSON_EXTENSIONS = {".json"}
CSV_EXTENSIONS = {".csv", ".tsv"}
PARQUET_EXTENSIONS = {".parquet"}
SUPPORTED_EXTENSIONS = TEXT_EXTENSIONS | JSONL_EXTENSIONS | JSON_EXTENSIONS | CSV_EXTENSIONS | PARQUET_EXTENSIONS

# dict からそのまま本文として取り出すキー（優先順）
TEXT_KEYS = (
    "text", "content", "document", "passage", "sentence", "article", "body",
    "input_text", "output_text", "raw_content", "completion", "response", "output",
)
# (入力, 出力) のペアキー
QA_PAIR_KEYS = (
    ("instruction", "output"), ("instruction", "response"), ("instruction", "answer"),
    ("prompt", "completion"), ("prompt", "response"), ("prompt", "answer"), ("prompt", "output"),
    ("question", "answer"), ("question", "response"), ("question", "output"),
    ("input", "output"), ("query", "response"), ("query", "answer"),
    ("q", "a"),
)
# 入力を前置きするキー（例: "input" + "output" ではなく instruction + input + output の形）
CONTEXT_KEYS = ("input", "context", "system")


def _has_kana_or_cjk(s: str) -> bool:
    for ch in s:
        o = ord(ch)
        if 0x3040 <= o <= 0x30FF or 0x4E00 <= o <= 0x9FFF:
            return True
    return False


def format_qa(instruction: str, response: str, context: str = "") -> str:
    """指示→回答を学習用テキストに整形する（日本語なら「指示/回答」、それ以外は英語ラベル）。"""
    if _has_kana_or_cjk(instruction + response):
        head = f"## 指示\n{instruction}"
        if context:
            head += f"\n## 入力\n{context}"
        return f"{head}\n## 回答\n{response}"
    head = f"## Instruction\n{instruction}"
    if context:
        head += f"\n## Input\n{context}"
    return f"{head}\n## Response\n{response}"


def _messages_to_text(messages: Any) -> Optional[str]:
    if not isinstance(messages, list) or not messages:
        return None
    parts: List[str] = []
    for m in messages:
        if isinstance(m, str):
            parts.append(m)
        elif isinstance(m, dict):
            role = m.get("role", m.get("from", ""))
            content = m.get("content", m.get("value", ""))
            if isinstance(content, list):  # OpenAI content parts
                content = "\n".join(
                    c.get("text", "") if isinstance(c, dict) else str(c) for c in content
                )
            if content is None:
                continue
            parts.append(f"{role}: {content}" if role else str(content))
    text = "\n".join(parts).strip()
    return text or None


def extract_text(record: Any, text_field: Optional[str] = None) -> Optional[str]:
    """レコードから学習用テキストを 1 本取り出す。取れなければ None。"""
    if record is None:
        return None
    if isinstance(record, str):
        return record if record.strip() else None
    if isinstance(record, (int, float, bool)):
        return None
    if isinstance(record, list):
        parts = [t for t in (extract_text(r, text_field) for r in record) if t]
        return "\n".join(parts) if parts else None
    if not isinstance(record, dict):
        return None

    if text_field:
        v = record.get(text_field)
        if isinstance(v, str) and v.strip():
            return v
        if v is not None:
            t = extract_text(v)
            if t:
                return t

    # 会話形式
    for key in ("messages", "conversations", "conversation"):
        if key in record:
            t = _messages_to_text(record[key])
            if t:
                return t
    for key in ("texts", "passages", "sentences"):
        v = record.get(key)
        if isinstance(v, list):
            parts = [str(x.get("text", x) if isinstance(x, dict) else x) for x in v]
            t = "\n".join(p for p in parts if p).strip()
            if t:
                return t

    # 指示→回答ペア
    lower_map = {str(k).lower(): k for k in record.keys()}
    for qk, ak in QA_PAIR_KEYS:
        if qk in lower_map and ak in lower_map:
            q = record[lower_map[qk]]
            a = record[lower_map[ak]]
            if isinstance(q, str) and isinstance(a, str) and (q.strip() or a.strip()):
                ctx = ""
                for ck in CONTEXT_KEYS:
                    if ck in lower_map and ck != qk:
                        cv = record[lower_map[ck]]
                        if isinstance(cv, str) and cv.strip():
                            ctx = cv
                            break
                return format_qa(q, a, ctx)

    # 本文キー
    for k in TEXT_KEYS:
        if k in lower_map:
            v = record[lower_map[k]]
            if isinstance(v, str) and v.strip():
                return v
            if v is not None and not isinstance(v, (dict, list)):
                s = str(v).strip()
                if s:
                    return s

    # 最後の手段: dict 内の文字列値を連結
    parts = [str(v) for v in record.values() if isinstance(v, str) and v.strip()]
    if parts:
        return "\n".join(parts)
    return None


# ---------------------------------------------------------------------------
# ファイル読み込み
# ---------------------------------------------------------------------------
def _expand_paths(paths: Sequence[str], verbose: bool = True) -> List[str]:
    files: List[str] = []
    for raw in paths:
        p = os.path.expanduser(raw.strip())
        if not p:
            continue
        if os.path.isdir(p):
            for root, dirs, names in os.walk(p, followlinks=True):
                dirs[:] = sorted(d for d in dirs if not d.startswith("."))
                for name in sorted(names):
                    if name.startswith("."):
                        continue
                    ext = os.path.splitext(name)[1].lower()
                    if ext in SUPPORTED_EXTENSIONS:
                        files.append(os.path.join(root, name))
        elif any(ch in p for ch in "*?["):
            for f in sorted(glob.glob(p, recursive=True)):
                if os.path.isfile(f):
                    files.append(f)
        elif os.path.isfile(p):
            ext = os.path.splitext(p)[1].lower()
            if ext not in SUPPORTED_EXTENSIONS:
                warnings.warn(f"非対応の拡張子のため読み飛ばします: {p}")
                continue
            files.append(p)
        else:
            raise FileNotFoundError(f"データパスが見つかりません: {raw}")
    # 重複除去（順序維持）
    seen = set()
    uniq = []
    for f in files:
        af = os.path.abspath(f)
        if af not in seen:
            seen.add(af)
            uniq.append(f)
    if verbose:
        print(f"[data] {len(uniq)} ファイルを読み込み対象にしました")
    return uniq


def _iter_text_file(path: str) -> Iterator[str]:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()
    if text.strip():
        yield text


def _iter_jsonl_file(path: str) -> Iterator[str]:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            yield from _iter_record(obj)


def _iter_record(obj: Any, text_field: Optional[str] = None) -> Iterator[str]:
    if isinstance(obj, list):
        for o in obj:
            yield from _iter_record(o, text_field)
        return
    t = extract_text(obj, text_field)
    if t:
        yield t


def _iter_json_file(path: str, text_field: Optional[str] = None) -> Iterator[str]:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        obj = json.load(f)
    if isinstance(obj, dict):
        # よくあるラッパー: {"data": [...]}, {"documents": [...]}, {"rows": [...]} など
        for key in ("data", "documents", "docs", "rows", "records", "items", "examples", "train"):
            v = obj.get(key)
            if isinstance(v, list):
                yield from _iter_record(v, text_field)
                return
        yield from _iter_record(obj, text_field)
    else:
        yield from _iter_record(obj, text_field)


def _iter_csv_file(path: str, text_field: Optional[str] = None) -> Iterator[str]:
    ext = os.path.splitext(path)[1].lower()
    with open(path, "r", encoding="utf-8-sig", errors="replace", newline="") as f:
        if ext == ".tsv":
            reader = csv.DictReader(f, delimiter="\t")
        else:
            try:
                sample = f.read(4096)
                f.seek(0)
                dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
                reader = csv.DictReader(f, dialect=dialect)
            except csv.Error:
                reader = csv.DictReader(f)
        for row in reader:
            t = extract_text(row, text_field)
            if t:
                yield t


def _iter_parquet_file(path: str, text_field: Optional[str] = None) -> Iterator[str]:
    try:
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches():
            for row in batch.to_pylist():
                t = extract_text(row, text_field)
                if t:
                    yield t
    except ImportError:
        # pyarrow が無ければ pandas で読む
        import pandas as pd
        df = pd.read_parquet(path)
        for row in df.to_dict(orient="records"):
            t = extract_text(row, text_field)
            if t:
                yield t


def _iter_file(path: str, text_field: Optional[str] = None) -> Iterator[str]:
    ext = os.path.splitext(path)[1].lower()
    if ext in TEXT_EXTENSIONS:
        yield from _iter_text_file(path)
    elif ext in JSONL_EXTENSIONS:
        yield from _iter_jsonl_file(path)
    elif ext in JSON_EXTENSIONS:
        yield from _iter_json_file(path, text_field)
    elif ext in CSV_EXTENSIONS:
        yield from _iter_csv_file(path, text_field)
    elif ext in PARQUET_EXTENSIONS:
        yield from _iter_parquet_file(path, text_field)
    else:
        warnings.warn(f"非対応の拡張子のため読み飛ばします: {path}")


def _iter_hf_dataset(name: str, config: Optional[str] = None, split: str = "train",
                     streaming: bool = True, text_field: Optional[str] = None) -> Iterator[str]:
    try:
        from datasets import load_dataset
    except ImportError as e:  # noqa: BLE001
        raise ImportError(
            "Hugging Face datasets を使うには `pip install datasets` が必要です"
        ) from e
    ds = load_dataset(name, config, split=split, streaming=streaming)
    for rec in ds:
        t = extract_text(rec, text_field)
        if t:
            yield t


# ---------------------------------------------------------------------------
# まとめて読み込む
# ---------------------------------------------------------------------------
def iter_documents(paths: Optional[Sequence[str]] = None, *,
                   hf_dataset: Optional[str] = None, hf_config: Optional[str] = None,
                   hf_split: str = "train", hf_streaming: bool = True,
                   text_field: Optional[str] = None,
                   max_docs: Optional[int] = None, min_chars: int = 1,
                   verbose: bool = True) -> Iterator[str]:
    """ローカルパス / Hugging Face datasets から文書テキストを順に返すジェネレーター。"""
    if not paths and not hf_dataset:
        raise ValueError("データの指定がありません (--data または --hf-dataset)")

    count = 0

    def _emit(gen: Iterator[str]):
        nonlocal count
        for t in gen:
            if t is None:
                continue
            t = t.strip("\n")
            if len(t.strip()) < min_chars:
                continue
            yield t
            count += 1
            if max_docs is not None and count >= max_docs:
                return

    if paths:
        files = _expand_paths(paths, verbose=verbose)
        if not files:
            raise FileNotFoundError(f"読み込めるデータファイルが見つかりません: {paths}")
        for f in files:
            yield from _emit(_iter_file(f, text_field))
            if max_docs is not None and count >= max_docs:
                return
    if hf_dataset:
        if verbose:
            print(f"[data] Hugging Face datasets から取得: {hf_dataset} "
                  f"(config={hf_config}, split={hf_split}, streaming={hf_streaming})")
        yield from _emit(_iter_hf_dataset(hf_dataset, hf_config, hf_split, hf_streaming, text_field))


def add_data_args(parser) -> None:
    """train_tokenizer.py / train.py 用の共通データ引数を追加する。"""
    g = parser.add_argument_group("data")
    g.add_argument("--data", type=str, default=None,
                   help="ローカルのファイル/ディレクトリ（カンマ区切りで複数可）。"
                        "例: data/corpus.txt または /kaggle/input/xxx,data/more.txt")
    g.add_argument("--hf-dataset", type=str, default=None,
                   help="Hugging Face datasets の名前 (例: wikitext, tinystories)")
    g.add_argument("--hf-config", type=str, default=None, help="HF dataset の config 名 (例: wikitext-2-raw-v1)")
    g.add_argument("--hf-split", type=str, default="train", help="HF dataset の split (既定: train)")
    g.add_argument("--hf-no-streaming", action="store_true", help="HF dataset を streaming ではなくダウンロードして使う")
    g.add_argument("--text-field", type=str, default=None, help="dict レコードから本文として使うキー名")
    g.add_argument("--max-docs", type=int, default=None, help="読み込む文書の最大数")
    g.add_argument("--min-chars", type=int, default=1, help="これより短い文書は捨てる")


def documents_from_args(args, verbose: bool = True) -> Iterator[str]:
    paths = None
    if getattr(args, "data", None):
        paths = [p for p in str(args.data).split(",") if p.strip()]
    return iter_documents(
        paths,
        hf_dataset=getattr(args, "hf_dataset", None),
        hf_config=getattr(args, "hf_config", None),
        hf_split=getattr(args, "hf_split", "train"),
        hf_streaming=not getattr(args, "hf_no_streaming", False),
        text_field=getattr(args, "text_field", None),
        max_docs=getattr(args, "max_docs", None),
        min_chars=getattr(args, "min_chars", 1),
        verbose=verbose,
    )


# ---------------------------------------------------------------------------
# トークナイザ → フラットなトークン列
# ---------------------------------------------------------------------------
def build_token_stream(docs: Iterable[str], tokenizer, bos_id: int = 0, eos_id: int = 1,
                       batch_docs: int = 256, show_progress: bool = True) -> np.ndarray:
    """文書ジェネレーターを [BOS] + tokens + [EOS] の 1 本のトークン列 (int32 numpy) にする。"""
    chunks: List[np.ndarray] = []
    batch: List[str] = []
    n_docs = 0
    n_tokens = 0

    try:
        from tqdm.auto import tqdm
    except Exception:  # noqa: BLE001
        tqdm = None

    def _flush():
        nonlocal batch, n_docs, n_tokens
        if not batch:
            return
        encs = tokenizer.encode_batch(batch, add_special_tokens=False)
        flat: List[int] = []
        for enc in encs:
            flat.append(bos_id)
            flat.extend(enc.ids)
            flat.append(eos_id)
        arr = np.asarray(flat, dtype=np.int32)
        chunks.append(arr)
        n_tokens += arr.size
        n_docs += len(batch)
        batch = []

    pbar = tqdm(desc="tokenize", unit=" doc", disable=not show_progress)
    for d in docs:
        batch.append(d)
        if len(batch) >= batch_docs:
            _flush()
            if pbar is not None:
                pbar.update(batch_docs)
    _flush()
    if pbar is not None:
        pbar.update(len(batch))
        pbar.close()

    if not chunks:
        raise ValueError("データが空でした（テキストを 1 件も読み込めませんでした）")
    out = np.concatenate(chunks) if len(chunks) > 1 else chunks[0]
    return out


def token_stream_from_args(args, tokenizer, bos_id: int = 0, eos_id: int = 1,
                           verbose: bool = True) -> np.ndarray:
    return build_token_stream(
        documents_from_args(args, verbose=verbose), tokenizer,
        bos_id=bos_id, eos_id=eos_id, show_progress=verbose,
    )
