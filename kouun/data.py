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
import math
import os
import queue
import threading
import warnings
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence

import numpy as np
import torch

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


def token_shards_from_paths(paths: Sequence[str]) -> Optional[np.ndarray]:
    """v8: ``--data`` が .npy トークンシャード（または .npy だけのディレクトリ）なら連結して返す。

    stream_shards.py が書き出したシャードを train.py に直接渡すためのローダー。
    対象外のパスが混ざっている・.npy が見つからない場合は None を返す。
    """
    files: List[str] = []
    for raw in paths or []:
        p = os.path.expanduser(str(raw).strip())
        if not p:
            continue
        if os.path.isdir(p):
            npy = sorted(os.path.join(p, n) for n in os.listdir(p) if n.lower().endswith(".npy"))
            if not npy:
                return None
            files.extend(npy)
        elif os.path.isfile(p) and p.lower().endswith(".npy"):
            files.append(p)
        else:
            return None
    if not files:
        return None
    arrays = []
    for f in files:
        arr = np.load(f)
        arrays.append(np.asarray(arr).reshape(-1).astype(np.int32, copy=False))
    return np.concatenate(arrays) if len(arrays) > 1 else arrays[0]


# ---------------------------------------------------------------------------
# データ比率キャップ (--mix) とブロックサブサンプリング
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# SFT データ (--sft-data / --sft-dir) のパス展開
# ---------------------------------------------------------------------------
def resolve_sft_paths(specs: Sequence[str]) -> List[str]:
    """``--sft-data`` / ``--sft-dir`` のファイル・ディレクトリ・glob を SFT ファイル一覧に展開する。

    - ディレクトリは再帰的に読み、``*manifest*.json`` などの管理ファイルは除外する。
    - 対応拡張子 (jsonl/json/txt/csv/tsv/parquet) のみを対象にする。
    """
    out: List[str] = []
    for raw in specs:
        p = os.path.expanduser(str(raw).strip())
        if not p:
            continue
        if os.path.isdir(p):
            for root, dirs, names in os.walk(p):
                dirs[:] = sorted(d for d in dirs if not d.startswith("."))
                for name in sorted(names):
                    if name.startswith(".") or "manifest" in name.lower():
                        continue
                    if os.path.splitext(name)[1].lower() in SUPPORTED_EXTENSIONS:
                        out.append(os.path.join(root, name))
        elif any(ch in p for ch in "*?["):
            for f in sorted(glob.glob(p, recursive=True)):
                if os.path.isfile(f) and "manifest" not in os.path.basename(f).lower():
                    out.append(f)
        elif os.path.isfile(p):
            out.append(p)
        else:
            raise FileNotFoundError(f"SFT データが見つかりません: {raw}")
    seen = set()
    uniq: List[str] = []
    for f in out:
        af = os.path.abspath(f)
        if af not in seen:
            seen.add(af)
            uniq.append(f)
    return uniq


def parse_mix_spec(mix: Optional[str]) -> List[Tuple[str, float]]:
    """``--mix "xuexi=0.12,pattern=0.2"`` → ``[("xuexi", 0.12), ...]``。

    各エントリは「パス文字列に含まれる部分文字列=最終コーパス全体に対する比率上限」。
    """
    if not mix:
        return []
    specs: List[Tuple[str, float]] = []
    for item in str(mix).split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"--mix の書式が不正です: {item!r} (pattern=ratio 形式)")
        pattern, val = item.split("=", 1)
        pattern = pattern.strip()
        if not pattern:
            raise ValueError(f"--mix のパターンが空です: {item!r}")
        ratio = float(val)
        if not (0.0 <= ratio < 1.0):
            raise ValueError(f"--mix の比率は 0 <= ratio < 1 です: {item!r}")
        specs.append((pattern, ratio))
    return specs


def subsample_tokens_by_blocks(flat: np.ndarray, max_tokens: int, seed: int = 0,
                               block_tokens: int = 65536, eos_id: Optional[int] = None) -> np.ndarray:
    """トークン列から全体に散らばる固定長ブロックをランダムに選び、max_tokens 以内に抑える。

    - ドキュメントの前半だけ残すなどの偏りを避けるため、全体を block_tokens ごとに区切り、
      シード付きでランダムにブロックを選んで結合する。
    - max_tokens が block_tokens より小さい場合はランダムな連続区間を切り出す。
    - ``eos_id`` を渡すと、各ブロックの端を文書境界（BOS/EOS）に寄せる：先頭は最初の EOS の直後から、
      末尾は最後の EOS までにトリミングする。ブロックの継ぎ目で文書が途中で切れて無関係な
      文章同士が連結されるノイズを減らす（トリミングできない場合はそのまま）。
    """
    flat = np.asarray(flat)
    if max_tokens <= 0:
        return flat[:0].copy()
    if flat.size <= max_tokens:
        return flat
    rng = np.random.default_rng(int(seed))
    block = max(1, int(block_tokens))
    if max_tokens < block:
        start = int(rng.integers(0, flat.size - max_tokens + 1))
        return flat[start:start + max_tokens].copy()
    n_blocks = int(np.ceil(flat.size / block))
    take = max(1, int(max_tokens // block))
    if take >= n_blocks:
        return flat[:max_tokens].copy()
    chosen = np.sort(rng.choice(n_blocks, size=take, replace=False))
    parts = []
    for bi, b in enumerate(chosen):
        s = int(b * block)
        e = min((int(b) + 1) * block, flat.size)
        seg = flat[s:e]
        if eos_id is not None and seg.size > 1:
            edge = min(1024, seg.size)
            head = np.nonzero(seg[:edge] == eos_id)[0]
            if head.size > 0:
                seg = seg[int(head[0]) + 1:]
            tail = np.nonzero(seg[-edge:] == eos_id)[0] if seg.size > 0 else np.zeros(0, dtype=np.int64)
            if tail.size > 0:
                seg = seg[: seg.size - edge + int(tail[-1]) + 1] if seg.size > edge else seg[: int(tail[-1]) + 1]
            if seg.size > 0:
                seg = np.ascontiguousarray(seg, dtype=flat.dtype)
        parts.append(seg)
    out = np.concatenate(parts) if parts else flat[:0]
    if out.size > max_tokens:
        out = out[:max_tokens]
    return np.ascontiguousarray(out, dtype=flat.dtype)


def build_mixed_token_stream(paths: Sequence[str], tokenizer, mix_spec: Sequence[Tuple[str, float]],
                             *, bos_id: int = 0, eos_id: Optional[int] = 1,
                             text_field: Optional[str] = None, min_chars: int = 1,
                             seed: int = 0, block_tokens: int = 65536,
                             verbose: bool = True) -> Tuple[np.ndarray, Dict[str, Any]]:
    """``--data`` の各パスを個別にトークン化し、mix_spec の比率上限を適用して結合する。

    例: paths=["data/corpus", "data/xuexi_clean.jsonl"], mix_spec=[("xuexi", 0.12)]
      → xuexi のトークン数を「それ以外のトークンの 12/(100-12) 倍」以下に抑える
        (= 最終コーパス全体の 12% 以下)。超える分はブロック単位でサブサンプリング。

    同じパスに複数のパターンが一致した場合は最初のパターンを適用する。
    戻り値: (flat int32 tokens, info dict)
    """
    specs = [(str(p), float(r)) for p, r in mix_spec]
    raw_arrays: List[np.ndarray] = []
    labels: List[str] = [str(p) for p in paths]
    for path in paths:
        docs = iter_documents([str(path)], text_field=text_field, min_chars=min_chars, verbose=False)
        arr = build_token_stream(docs, tokenizer, bos_id=bos_id, eos_id=(1 if eos_id is None else eos_id),
                                 show_progress=False)
        raw_arrays.append(np.asarray(arr, dtype=np.int32))

    n = len(raw_arrays)
    path_spec: List[Optional[int]] = []
    for lab in labels:
        hit: Optional[int] = None
        for si, (pat, _ratio) in enumerate(specs):
            if pat in lab:
                hit = si
                break
        path_spec.append(hit)

    final_arrays: List[np.ndarray] = [a for a in raw_arrays]
    free_total = sum(int(raw_arrays[i].size) for i in range(n) if path_spec[i] is None)
    total_all = sum(int(a.size) for a in raw_arrays)
    for si, (pat, ratio) in enumerate(specs):
        idxs = [i for i in range(n) if path_spec[i] == si]
        if not idxs:
            if verbose:
                print(f"[mix] パターン {pat!r} に一致するデータパスがありません（無視）", flush=True)
            continue
        group_total = sum(int(raw_arrays[i].size) for i in idxs)
        others = free_total if free_total > 0 else max(0, total_all - group_total)
        cap = 0 if ratio <= 0.0 else int(others * ratio / max(1e-12, 1.0 - ratio))
        if group_total <= cap:
            continue
        if len(idxs) == 1:
            final_arrays[idxs[0]] = subsample_tokens_by_blocks(
                raw_arrays[idxs[0]], cap, seed=seed + si, block_tokens=block_tokens, eos_id=eos_id)
        else:
            cat = np.concatenate([raw_arrays[i] for i in idxs])
            sub = subsample_tokens_by_blocks(cat, cap, seed=seed + si, block_tokens=block_tokens,
                                             eos_id=eos_id)
            final_arrays[idxs[0]] = sub
            for i in idxs[1:]:
                final_arrays[i] = raw_arrays[i][:0]

    flat = np.concatenate(final_arrays) if final_arrays else np.zeros(0, dtype=np.int32)
    flat = np.asarray(flat, dtype=np.int32)
    final_total = max(1, int(flat.size))
    entries: List[Dict[str, Any]] = []
    for i, lab in enumerate(labels):
        orig = int(raw_arrays[i].size)
        fin = int(final_arrays[i].size)
        entries.append({"path": lab, "original_tokens": orig, "final_tokens": fin,
                        "share": round(fin / final_total, 4)})
        if verbose and orig != fin:
            print(f"[mix] {lab}: {orig:,} → {fin:,} tokens ({fin / final_total * 100:.1f}%)", flush=True)
    if verbose:
        print(f"[mix] 合計 {flat.size:,} tokens", flush=True)
    return flat, {"sources": entries, "total_tokens": int(flat.size)}


# ---------------------------------------------------------------------------
# トークン窓サンプラー (GPU 常駐 / pinned CPU fallback)
# ---------------------------------------------------------------------------
def doc_ids_from_tokens(input_ids: torch.Tensor, bos_id: int = 0) -> torch.Tensor:
    """v5 ⑥ Sequence Packing + Boundary Masking 用の文書境界 ID をトークン列から作る。

    各文書は [BOS] ... [EOS] で連続するので、BOS ごとに文書 ID を +1 する cumsum で
    「同じ文書かどうか」を判定できる（追加メモリ・キャッシュ不要）。
    input_ids: [B, T] → [B, T] int32。
    """
    return (input_ids == int(bos_id)).to(torch.int32).cumsum(dim=1)


def gather_windows(flat: torch.Tensor, starts: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    """flat:[N] int tensor, starts:[B], offsets:[T] → [B,T] の 2D gather。"""
    idx = starts.unsqueeze(1) + offsets.unsqueeze(0)
    return flat[idx]


class CorpusSampler:
    """連続トークン列 (flat_ids) からランダムな長さ seq_len の窓を切り出す言語モデル用サンプラー。

    - CUDA で VRAM に余裕があるとき (``gpu_sampler="auto"/"on"``): コーパス全体 (int32) を
      GPU に常駐させ、``torch.randint`` (GPU generator) + 2D gather だけでバッチを切り出す。
      CPU→GPU 転送ゼロ、Python ループゼロ。
    - それ以外 (大きすぎる / CPU / MPS / ``gpu_sampler="off"``): CPU フォールバック。
      CUDA なら ``pin_memory=True`` + ``non_blocking=True`` で非同期転送する。
    """

    def __init__(self, flat_ids, seq_len: int, seed: int = 0, device=None,
                 gpu_sampler: str = "auto", resident_reserve_bytes: Optional[int] = None,
                 repetition_aware: bool = False):
        self.data_np = np.asarray(flat_ids, dtype=np.int32)
        self.seq_len = int(seq_len)
        if self.data_np.size < self.seq_len + 3:
            raise ValueError(
                f"データのトークン数 ({self.data_np.size}) が seq_len ({self.seq_len}) + 3 より少ないです。"
                " seq_len を小さくするかデータを増やしてください。"
            )
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        self.max_start = int(self.data_np.size - self.seq_len)
        want = str(gpu_sampler or "auto").lower()
        if want not in ("auto", "on", "off"):
            raise ValueError(f"unknown gpu_sampler: {gpu_sampler!r} (auto|on|off)")
        self.mode = "cpu_fallback"
        self.gpu_data: Optional[torch.Tensor] = None
        self.pin = False
        self._nbytes = int(self.data_np.nbytes)

        # v5: ⓧ Repetition-Aware Sampling — コーパスを seq_len ごとのブロックに分け、
        # エポックごとのシャッフル順に 1 回ずつ抽出する（同じ窓の連続抽出を押制）。
        # 各抽出にはブロック内オフセットを加える。
        self.repetition_aware = bool(repetition_aware)
        if self.repetition_aware:
            self._ra_rng = np.random.default_rng(int(seed) + 7919)
            self._ra_blocks = np.arange(self.max_start // self.seq_len + 1, dtype=np.int64)
            self._ra_order: Optional[np.ndarray] = None
            self._ra_ptr = 0
            self._ra_epoch = 0

        if self.device.type == "cuda" and want != "off":
            decide = (want == "on")
            if want == "auto":
                reserve = int(resident_reserve_bytes if resident_reserve_bytes is not None
                              else 2 * (1024 ** 3))
                try:
                    free, _total = torch.cuda.mem_get_info(self.device)
                    decide = (self._nbytes + reserve) <= free
                except Exception:  # noqa: BLE001
                    decide = False
            if decide:
                self.gpu_data = torch.from_numpy(self.data_np).to(device=self.device, dtype=torch.int32)
                self.gen = torch.Generator(device=self.device).manual_seed(int(seed))
                self.offsets = torch.arange(self.seq_len, dtype=torch.int64, device=self.device)
                self.mode = "cuda_resident"
                return

        # ---- CPU fallback (CUDA なら pinned memory + non_blocking) ----
        self.gen = torch.Generator().manual_seed(int(seed))
        self.offsets = torch.arange(self.seq_len, dtype=torch.int64)
        self.data_t = torch.from_numpy(self.data_np)
        if self.device.type == "cuda":
            try:
                self.data_t = self.data_t.pin_memory()
                self.pin = True
                self.mode = "cuda_pinned_fallback"
            except Exception:  # noqa: BLE001
                self.pin = False
                self.mode = "cuda_cpu_fallback"

    # ------------------------------------------------------------ repetition-aware
    def _ra_next_starts(self, batch_size: int) -> np.ndarray:
        """エポックシャッフル順で block を取り、ブロック内オフセットを加えた開始位置 [batch_size] を返す。"""
        starts = np.empty(int(batch_size), dtype=np.int64)
        filled = 0
        while filled < batch_size:
            if self._ra_order is None or self._ra_ptr >= self._ra_order.size:
                self._ra_order = self._ra_rng.permutation(self._ra_blocks)
                self._ra_ptr = 0
                self._ra_epoch += 1
            take = min(batch_size - filled, self._ra_order.size - self._ra_ptr)
            blocks = self._ra_order[self._ra_ptr:self._ra_ptr + take]
            self._ra_ptr += take
            offs = self._ra_rng.integers(0, self.seq_len, size=take, dtype=np.int64)
            s = blocks * self.seq_len + offs
            starts[filled:filled + take] = np.minimum(s, self.max_start)
            filled += take
        return starts

    def sample(self, batch_size: int, device: Optional[torch.device] = None):
        target = torch.device(device) if device is not None else self.device
        if self.repetition_aware:
            starts_np = self._ra_next_starts(batch_size)
            starts = torch.from_numpy(starts_np)
            if target.type == "cpu":
                starts = starts.to(torch.int64)
                idx = starts.unsqueeze(1) + self.offsets.unsqueeze(0)
                ids = self.data_t[idx].to(torch.int64)
                return ids, ids.clone()
            starts = starts.to(target, non_blocking=False)
            idx = starts.unsqueeze(1) + self.offsets.to(target).unsqueeze(0)
            if self.mode == "cuda_resident" and self.gpu_data is not None:
                ids = self.gpu_data[idx].to(torch.int64)
            else:
                ids = self.data_t[idx.cpu()].to(target, non_blocking=self.pin).to(torch.int64)
            return ids, ids.clone()
        if self.mode == "cuda_resident":
            starts = torch.randint(0, self.max_start + 1, (batch_size,),
                                   generator=self.gen, device=self.device)
            ids = gather_windows(self.gpu_data, starts, self.offsets).to(torch.int64)
            if target != self.device:
                ids = ids.to(target)
            return ids, ids.clone()
        starts = torch.randint(0, self.max_start + 1, (batch_size,), generator=self.gen)
        idx = starts.unsqueeze(1) + self.offsets.unsqueeze(0)      # [B,T] int64 on CPU
        ids32 = self.data_t[idx]                                   # [B,T] int32 on CPU
        if target.type == "cpu":
            ids = ids32.to(torch.int64)
        else:
            ids = ids32.to(target, non_blocking=self.pin).to(torch.int64)
        return ids, ids.clone()

    def describe(self) -> str:
        mib = self._nbytes / (1024 ** 2)
        ra = " repetition_aware(epoch_shuffle)" if self.repetition_aware else ""
        if self.mode == "cuda_resident":
            return f"cuda_resident (flat {self.data_np.size:,} tokens / {mib:.1f} MiB on {self.device}){ra}"
        if self.mode == "cuda_pinned_fallback":
            return f"cuda_pinned_fallback (flat {mib:.1f} MiB pinned CPU → {self.device}, non_blocking){ra}"
        if self.mode == "cuda_cpu_fallback":
            return f"cuda_cpu_fallback (flat {mib:.1f} MiB CPU → {self.device}){ra}"
        return f"cpu_fallback (flat {self.data_np.size:,} tokens){ra}"

    def set_seq_len(self, seq_len: int) -> None:
        """v6 Progressive SeqLen 用: 窓長を差し替える (offsets / max_start / repetition ブロックを再構築)。"""
        seq_len = int(seq_len)
        if seq_len == self.seq_len:
            return
        if self.data_np.size < seq_len + 3:
            raise ValueError(
                f"seq_len ({seq_len}) + 3 よりデータ ({self.data_np.size}) が少ないです")
        self.seq_len = seq_len
        self.max_start = int(self.data_np.size - self.seq_len)
        if self.mode == "cuda_resident":
            self.offsets = torch.arange(seq_len, dtype=torch.int64, device=self.device)
        else:
            self.offsets = torch.arange(seq_len, dtype=torch.int64)
        if self.repetition_aware:
            self._ra_blocks = np.arange(self.max_start // self.seq_len + 1, dtype=np.int64)
            self._ra_order = None
            self._ra_ptr = 0
            self._ra_epoch = 0


# ---------------------------------------------------------------------------
# v6: オンライン難度ベース・ブロックサンプラー (per-block loss EMA)
# ---------------------------------------------------------------------------
def _dist_world_size() -> int:
    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            return dist.get_world_size()
    except Exception:  # noqa: BLE001
        pass
    return 1


class DifficultyBlockSampler:
    """v6 オンライン難度ベース・サンプラー。

    コーパスを seq_len ごとのブロックに分け、ブロックごとの loss EMA (観測平均由来) を
    持つ。抽出確率は難度の高いブロックに傾ける (``exp(gamma * z)``, z は標準化 EMA)。
    未観測ブロックは重み 1 として探索する。

    - ``repetition_aware=True``: 重み付き非復元抽出 (Gumbel-top-k) で 1 エポックに
      1 ブロックずつ回す → v5 ⑧ と両立。
    - ``update(row_losses)``: 直前に ``sample()`` した行の loss で統計を更新。
    - ``sync_dist()``: DDP 全 rank の (sum, count) を all_reduce(SUM) して同じ EMA を共有。
    """

    def __init__(self, flat_ids, seq_len: int, seed: int = 0, device=None,
                 repetition_aware: bool = True, gamma: float = 0.5, ema_decay: float = 0.9,
                 update_every: int = 1):
        self.data_np = np.asarray(flat_ids, dtype=np.int32)
        self.seq_len = int(seq_len)
        if self.data_np.size < self.seq_len + 3:
            raise ValueError(
                f"データのトークン数 ({self.data_np.size}) が seq_len ({self.seq_len}) + 3 より少ないです")
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        self.repetition_aware = bool(repetition_aware)
        self.gamma = float(gamma)
        self.ema_decay = float(ema_decay)
        # v9: update 呼び出し N 回 (≒ N step) 分をデバイス上にため、1 回だけ CPU へ転送する。
        self.update_every = max(1, int(update_every))
        self._pending_rows: list = []
        self._pending_losses: list = []
        self._pending_updates = 0
        self.rng = np.random.default_rng(int(seed) + 4242)
        self.data_t = torch.from_numpy(self.data_np)
        self.last_rows = []
        self.syncs = 0
        self._setup_blocks()

    def _setup_blocks(self) -> None:
        self.max_start = int(self.data_np.size - self.seq_len)
        self.n_blocks = int(self.max_start // self.seq_len + 1)
        self.offsets = torch.arange(self.seq_len, dtype=torch.int64)
        self.loss_ema = np.zeros(self.n_blocks, dtype=np.float64)
        self.obs_count = np.zeros(self.n_blocks, dtype=np.int64)
        self._sum = np.zeros(self.n_blocks, dtype=np.float64)
        self._cnt = np.zeros(self.n_blocks, dtype=np.float64)
        self._prev_sum = np.zeros(self.n_blocks, dtype=np.float64)
        self._prev_cnt = np.zeros(self.n_blocks, dtype=np.float64)
        self._order = None
        self._ptr = 0
        self._epochs = 0
        self._weights = np.full(self.n_blocks, 1.0 / max(1, self.n_blocks), dtype=np.float64)
        self._pending_rows = []
        self._pending_losses = []
        self._pending_updates = 0

    def set_seq_len(self, seq_len: int) -> None:
        seq_len = int(seq_len)
        if seq_len == self.seq_len:
            return
        if self.data_np.size < seq_len + 3:
            raise ValueError(f"seq_len ({seq_len}) + 3 よりデータが少ないです")
        self.seq_len = seq_len
        self._setup_blocks()

    def _compute_weights(self) -> np.ndarray:
        w = np.ones(self.n_blocks, dtype=np.float64)
        seen = self.obs_count > 0
        if seen.any():
            vals = self.loss_ema[seen]
            mean = float(vals.mean())
            std = float(vals.std()) + 1e-6
            z = np.clip((vals - mean) / std, -2.5, 2.5)
            w[seen] = np.exp(self.gamma * z)
        w = w / w.sum()
        self._weights = w
        return w

    def _new_order(self) -> None:
        w = self._compute_weights()
        u = self.rng.random(self.n_blocks)
        g = -np.log(-np.log(np.clip(u, 1e-12, 1.0 - 1e-12)))
        keys = np.log(np.maximum(w, 1e-12)) + g
        self._order = np.argsort(-keys)
        self._ptr = 0
        self._epochs += 1

    def _take_blocks(self, batch_size: int) -> np.ndarray:
        out = np.empty(int(batch_size), dtype=np.int64)
        filled = 0
        if self.repetition_aware:
            while filled < batch_size:
                if self._order is None or self._ptr >= self._order.size:
                    self._new_order()
                take = min(batch_size - filled, self._order.size - self._ptr)
                out[filled:filled + take] = self._order[self._ptr:self._ptr + take]
                self._ptr += take
                filled += take
        else:
            w = self._weights if bool((self.obs_count > 0).any()) else self._compute_weights()
            out[:] = self.rng.choice(self.n_blocks, size=int(batch_size), replace=True, p=w)
        return out

    def sample(self, batch_size: int, device=None):
        target = torch.device(device) if device is not None else self.device
        blocks = self._take_blocks(int(batch_size))
        offs = self.rng.integers(0, self.seq_len, size=int(batch_size), dtype=np.int64)
        starts = np.minimum(blocks * self.seq_len + offs, self.max_start)
        starts_t = torch.from_numpy(starts.astype(np.int64))
        idx = starts_t.unsqueeze(1) + self.offsets.unsqueeze(0)
        ids = self.data_t[idx].to(torch.int64)
        if target.type != "cpu":
            ids = ids.to(target, non_blocking=False)
        self.last_rows = blocks.tolist()
        return ids, ids.clone()

    def update(self, row_losses, rows=None) -> int:
        """最後にサンプルした行の loss (list / テンソル) でブロック難度 EMA を更新する。

        v9: ``update_every > 1`` のときは loss テンソルをデバイス上にため、update 呼び出し
        N 回 (≒ N step) 分たまったら 1 回だけ CPU へ転送する (戻り値はフラッシュした行数。
        未フラッシュなら 0)。``rows`` を渡すとそのブロック番号列を使う (mixer 経由のときは必須)。
        """
        if self.update_every <= 1:
            return self._apply_rows(row_losses, rows)
        if hasattr(row_losses, "detach"):
            vals = row_losses.detach().float().reshape(-1)
        else:
            vals = torch.tensor([float(x) for x in row_losses], dtype=torch.float32)
        nv = int(vals.numel())
        if rows is None:
            rows = self.last_rows[:nv]
        self._pending_losses.append(vals)
        self._pending_rows.extend([int(r) for r in list(rows)[:nv]])
        self._pending_updates += 1
        if self._pending_updates < self.update_every:
            return 0
        return self.flush()

    def _apply_rows(self, row_losses, rows=None) -> int:
        if hasattr(row_losses, "detach"):
            vals = row_losses.detach().float().cpu().tolist()
        else:
            vals = [float(x) for x in row_losses]
        if rows is None:
            rows = self.last_rows
        n = min(len(vals), len(rows))
        for i in range(n):
            v = float(vals[i])
            if not math.isfinite(v):
                continue
            b = int(rows[i])
            self._sum[b] += v
            self._cnt[b] += 1.0
        self._apply_deltas()
        return n

    def flush(self) -> int:
        """update_every でためた loss をまとめて反映する (残りが無ければ no-op)。"""
        if not self._pending_rows:
            return 0
        rows = self._pending_rows
        losses = self._pending_losses
        self._pending_rows = []
        self._pending_losses = []
        self._pending_updates = 0
        if losses:
            try:
                vals = torch.cat([c.reshape(-1) for c in losses]).detach().float().cpu().tolist()
            except Exception:  # noqa: BLE001  (デバイス混在など)
                vals = []
                for c in losses:
                    vals.extend(c.detach().float().cpu().reshape(-1).tolist())
        else:
            vals = []
        n = min(len(vals), len(rows))
        for i in range(n):
            v = float(vals[i])
            if not math.isfinite(v):
                continue
            b = int(rows[i])
            self._sum[b] += v
            self._cnt[b] += 1.0
        self._apply_deltas()
        return n

    def _apply_deltas(self) -> None:
        d_sum = self._sum - self._prev_sum
        d_cnt = self._cnt - self._prev_cnt
        touched = d_cnt > 0
        if not bool(touched.any()):
            return
        step_mean = np.zeros(self.n_blocks, dtype=np.float64)
        step_mean[touched] = d_sum[touched] / d_cnt[touched]
        d = self.ema_decay
        # v9: Python ループをやめ numpy のベクトル演算で一括更新
        touched_idx = np.nonzero(touched)[0]
        fresh = touched_idx[self.obs_count[touched_idx] == 0]
        seen = touched_idx[self.obs_count[touched_idx] > 0]
        if fresh.size:
            self.loss_ema[fresh] = step_mean[fresh]
        if seen.size:
            self.loss_ema[seen] = d * self.loss_ema[seen] + (1.0 - d) * step_mean[seen]
        self.obs_count[touched] += d_cnt[touched].astype(np.int64)
        self._prev_sum = self._sum.copy()
        self._prev_cnt = self._cnt.copy()
        self._compute_weights()

    def sync_dist(self, device=None) -> int:
        """DDP 全 rank の難度統計を all_reduce(SUM) で同期し、同じ EMA を持つ。"""
        if _dist_world_size() <= 1:
            return 0
        import torch.distributed as dist
        dev = torch.device(device) if device is not None else self.device
        try:
            if dist.get_backend() == "nccl" and dev.type != "cuda":
                dev = torch.device("cuda")
        except Exception:  # noqa: BLE001
            pass
        pack = torch.from_numpy(np.stack([self._sum, self._cnt]).astype(np.float32)).to(dev)
        dist.all_reduce(pack, op=dist.ReduceOp.SUM)
        arr = pack.cpu().numpy().astype(np.float64)
        self._sum = arr[0].copy()
        self._cnt = arr[1].copy()
        self._apply_deltas()
        self.syncs += 1
        return self.syncs

    def state_dict(self) -> dict:
        return {"seq_len": self.seq_len, "loss_ema": self.loss_ema.copy(),
                "obs_count": self.obs_count.copy(), "sum": self._sum.copy(), "cnt": self._cnt.copy(),
                "prev_sum": self._prev_sum.copy(), "prev_cnt": self._prev_cnt.copy()}

    def load_state_dict(self, sd: dict) -> None:
        if not sd:
            return
        self.loss_ema = np.asarray(sd.get("loss_ema", self.loss_ema), dtype=np.float64)
        self.obs_count = np.asarray(sd.get("obs_count", self.obs_count), dtype=np.int64)
        self._sum = np.asarray(sd.get("sum", self._sum), dtype=np.float64)
        self._cnt = np.asarray(sd.get("cnt", self._cnt), dtype=np.float64)
        self._prev_sum = np.asarray(sd.get("prev_sum", self._prev_sum), dtype=np.float64)
        self._prev_cnt = np.asarray(sd.get("prev_cnt", self._prev_cnt), dtype=np.float64)
        self._compute_weights()

    def describe(self) -> str:
        obs = int((self.obs_count > 0).sum())
        return (f"difficulty_sampling (blocks={self.n_blocks}, observed={obs}, gamma={self.gamma}, "
                f"ema_decay={self.ema_decay}, repetition_aware={self.repetition_aware})")


class PrefetchSampler:
    """v6 データ読み込み非同期先読み: バックグラウンドスレッドで次バッチを準備する。

    CUDA では CorpusSampler が pinned memory + non_blocking で転送するので、
    サンプリングと H2D 転送がモデルの計算と重なる。``sample()`` はキューから取り出すだけ。
    """

    def __init__(self, sampler, batch_size: int, device, depth: int = 2):
        self.sampler = sampler
        self.batch_size = int(batch_size)
        self.device = device
        self._q: "queue.Queue" = queue.Queue(maxsize=max(1, int(depth)))
        self._stop = threading.Event()
        self.error: Optional[BaseException] = None
        self._thread = threading.Thread(target=self._run, name="kouun-prefetch", daemon=True)
        self._thread.start()

    def _put(self, item) -> bool:
        while not self._stop.is_set():
            try:
                self._q.put(item, timeout=0.2)
                return True
            except queue.Full:
                continue
        return False

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                ids, labels = self.sampler.sample(self.batch_size, self.device)
                if not self._put((ids, labels)):
                    break
        except BaseException as e:  # noqa: BLE001
            self.error = e
            self._put(None)

    def sample(self, batch_size: Optional[int] = None, device=None):
        if batch_size is not None and int(batch_size) != self.batch_size:
            return self.sampler.sample(int(batch_size), device if device is not None else self.device)
        item = self._q.get()
        if item is None:
            raise RuntimeError(f"prefetch sampler failed: {self.error}")
        return item

    def close(self) -> None:
        self._stop.set()
        try:
            while True:
                self._q.get_nowait()
        except queue.Empty:
            pass
        self._thread.join(timeout=2.0)

    def describe(self) -> str:
        return f"prefetch(depth={self._q.maxsize}) -> {self.sampler.describe()}"
