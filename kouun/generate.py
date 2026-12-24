"""自己回帰生成ユーティリティ。

- 語彙外 ID と特殊トークン (bos/pad/unk) は生成時に -inf マスク（eos は終了条件）
- greedy (temperature=0) / temperature + top_p + top_k サンプリング
- repetition_penalty は HuggingFace 準拠（プロンプト＋生成済みの全トークンの logit を
  正なら割り、負なら掛ける）
- stop_strings: 生成テキスト内に停止文字列が現れたら、その手前で切り捨てて停止
  (stop_reason = "stop_string")
- Byte-level BPE の途中バイトで末尾に出る孤立 U+FFFD (``) だけを停止時に軽く整える
  （途中の文字や本来のトークンは消さない）
"""
from __future__ import annotations

from typing import Callable, List, Optional, Sequence, Tuple

import torch
from tokenizers import Tokenizer

from .accel import PromptLookupIndex, SpeedOptions

BOS_ID, EOS_ID, PAD_ID, UNK_ID = 0, 1, 2, 3
REPLACEMENT_CHAR = "\ufffd"


def _make_generator(seed: Optional[int], device: Optional[torch.device]):
    """v6.1: サンプリング用 Generator。CUDA ではデバイス上の Generator を作って
    トークン毎の CPU⇄GPU 往復 (probs.cpu()/order.cpu()) を省く。CPU/MPS は従来通り CPU。"""
    if seed is None:
        return None
    try:
        if device is not None and getattr(device, "type", "cpu") == "cuda":
            return torch.Generator(device=device).manual_seed(int(seed))
    except Exception:  # noqa: BLE001
        pass
    return torch.Generator(device="cpu").manual_seed(int(seed))


class _StreamEmitter:
    """v6.1: ストリーミング表示用の増分デコーダ。

    毎 step 全トークン列をデコードし直さず、未確定のトークン (末尾の不完全 UTF-8 や
    停止文字列になりうる断片) だけを保留し、確定した差分テキストだけを返す。
    生成終了時の ``finalize(final_text)`` が残りを返すので、連結結果は
    ``generated_text`` と完全に一致する。
    """

    def __init__(self, tok: Tokenizer, stops: Sequence[str]):
        self.tok = tok
        self.stops: List[str] = list(stops or [])
        self.pending: List[int] = []
        self.carry: str = ""
        self.emitted: str = ""
        self.stopped = False

    def _safe(self, piece: str):
        full = self.carry + piece
        if self.stops:
            hit = _find_stop(full, self.stops)
            if hit is not None:
                return hit[0], hit
            hold = 0
            for s in self.stops:
                for k in range(min(len(s) - 1, len(full)), hold, -1):
                    if full.endswith(s[:k]):
                        hold = k
                        break
            if hold:
                return full[:-hold], None
        return full, None

    def push(self, token_id: int) -> Tuple[str, Optional[Tuple[str, str]]]:
        """1 トークン追加。戻り値: (確定差分テキスト, 停止文字列に一致したら (手前テキスト, 停止文字列))"""
        if self.stopped:
            return "", None
        self.pending.append(int(token_id))
        piece = self.tok.decode(self.pending, skip_special_tokens=False)
        if piece.endswith(REPLACEMENT_CHAR) and len(self.pending) < 4:
            return "", None   # 不完全 UTF-8: 次のトークンを待ってから確定する
        self.pending = []
        if piece.endswith(REPLACEMENT_CHAR):
            piece = piece.rstrip(REPLACEMENT_CHAR)
        target, hit = self._safe(piece)
        if hit is not None:
            self.stopped = True
            self.carry = ""
        else:
            self.carry = (self.carry + piece)[len(target):]
        self.emitted += target
        return target, hit

    def finalize(self, final_text: str) -> str:
        """生成終了時に残りテキストを返す (連結結果が final_text と一致するように)。"""
        if final_text.startswith(self.emitted):
            tail = final_text[len(self.emitted):]
            self.emitted = final_text
            self.pending = []
            self.carry = ""
            return tail
        return ""


def load_tokenizer(path: str) -> Tokenizer:
    return Tokenizer.from_file(path)


def build_allowed_mask(tokenizer: Tokenizer, vocab_size: int, device: torch.device,
                       bos_id: int = BOS_ID, eos_id: int = EOS_ID,
                       pad_id: int = PAD_ID, unk_id: int = UNK_ID) -> torch.Tensor:
    """生成してよいトークン ID の bool マスク [vocab_size]。

    トークナイザ語彙内の ID のうち bos / pad / unk を除く（eos は生成して終了に使うので許可）。
    """
    mask = torch.zeros(vocab_size, dtype=torch.bool)
    for _tok, tid in tokenizer.get_vocab().items():
        if tid in (bos_id, pad_id, unk_id):
            continue
        if 0 <= tid < vocab_size:
            mask[tid] = True
    return mask.to(device)


def format_prompt(text: str, mode: str = "qa_ja") -> str:
    """対話の入力文を学習時と同じフォーマットに整える。

    - qa_ja : 「## 指示 ... ## 回答」形式
    - qa_en / qa_code : 「## Instruction ... ## Response」形式
    - raw   : そのまま（続きを生成）
    """
    if mode in ("raw", "none", ""):
        return text
    if mode == "qa_ja":
        return f"## 指示\n{text}\n## 回答\n"
    if mode in ("qa_en", "qa_code", "qa"):
        return f"## Instruction\n{text}\n## Response\n"
    raise ValueError(f"unknown mode: {mode!r} (qa_ja | qa_en | raw)")


def _normalize_stop_strings(stop_strings) -> List[str]:
    """停止文字列を空文字なしの list[str] に整える。"""
    if not stop_strings:
        return []
    if isinstance(stop_strings, str):
        stop_strings = [stop_strings]
    return [s for s in stop_strings if isinstance(s, str) and len(s) > 0]


def _find_stop(text: str, stop_strings: Sequence[str]) -> Optional[Tuple[str, str]]:
    """生成テキストに最も早く現れた停止文字列を探す。

    見つかれば (停止文字列より手前のテキスト, 一致した停止文字列) を返す。無ければ None。
    """
    best_pos: Optional[int] = None
    best_stop: Optional[str] = None
    for stop in stop_strings:
        pos = text.find(stop)
        if pos != -1 and (best_pos is None or pos < best_pos):
            best_pos = pos
            best_stop = stop
    if best_pos is None or best_stop is None:
        return None
    return text[:best_pos], best_stop


def _decode_clean(tok: Tokenizer, ids: List[int]) -> Tuple[str, List[int], int]:
    """decode して、末尾に残った孤立 replacement char (不完全 UTF-8) だけを落とす。

    Byte-level BPE では生成が途中で止まるとマルチバイト文字の途中バイトだけが残り、
    末尾が U+FFFD になることがある。末尾が U+FFFD のあいだだけ末尾トークンを 1 つずつ
    削って再 decode する（最大 4 トークン = UTF-8 1 文字分）。
    途中の U+FFFD や、正常にデコードできるトークンには触れない。

    戻り値: (整えたテキスト, 整えた ID 列, 削ったトークン数)
    """
    text = tok.decode(ids, skip_special_tokens=False)
    trimmed = list(ids)
    dropped = 0
    while trimmed and dropped < 4 and text.endswith(REPLACEMENT_CHAR):
        trimmed = trimmed[:-1]
        text = tok.decode(trimmed, skip_special_tokens=False)
        dropped += 1
    return text, trimmed, dropped


def _select_next_token(step_logits: torch.Tensor, seen_ids: Optional[torch.Tensor], rep_pen: float,
                       allowed_mask: Optional[torch.Tensor], top_k: int, temperature: float,
                       top_p: float, gen: Optional[torch.Generator]) -> int:
    """1 ステップ分の logit 補正 (repetition_penalty / allowed_mask / top_k) とサンプリング。

    generate() と generate_cached() で完全に共有する (両経路のサンプリング挙動を一致させる)。
    v3: top_k > 0 のときは top_k 個の logits だけで softmax / top_p / multinomial を行う
        (語彙全体 V の CPU 転送・ソートを廃止)。
    v6.1: greedy (temperature<=0) は top_k / softmax / top_p を全スキップして即 argmax
          (top_k の先頭 == argmax なので結果は従来と同一)。
          サンプリングも CUDA では device 上の Generator で multinomial し、CPU 往復を省く。
    """
    if rep_pen != 1.0 and seen_ids is not None:
        uniq = torch.unique(seen_ids)
        selected = step_logits.index_select(0, uniq)
        selected = torch.where(selected > 0, selected / rep_pen, selected * rep_pen)
        step_logits = step_logits.clone()
        step_logits.index_copy_(0, uniq, selected)
    if allowed_mask is not None:
        step_logits = step_logits.masked_fill(~allowed_mask, float("-inf"))
    greedy = temperature is None or float(temperature) <= 0
    if greedy:
        return int(torch.argmax(step_logits).item())
    n = step_logits.numel()
    base_idx: Optional[torch.Tensor] = None
    logits_k = step_logits
    if 0 < top_k < n:
        vals, idx = torch.topk(step_logits, top_k)
        logits_k = vals
        base_idx = idx
    probs = torch.softmax(logits_k / float(temperature), dim=-1)
    gen_dev = getattr(gen, "device", None) if gen is not None else None
    same_dev = (gen_dev is not None and str(gen_dev).split(":")[0] == str(probs.device).split(":")[0])
    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_probs, order = torch.sort(probs, descending=True)
        cum = torch.cumsum(sorted_probs, dim=-1)
        keep = (cum - sorted_probs) < float(top_p)
        keep[0] = True
        sorted_probs = torch.where(keep, sorted_probs, torch.zeros_like(sorted_probs))
        sorted_probs = sorted_probs / sorted_probs.sum()
        if same_dev or gen is None:
            choice = int(torch.multinomial(sorted_probs, num_samples=1, generator=gen).item())
            picked = int(order[choice].item())
        else:
            choice = torch.multinomial(sorted_probs.cpu(), num_samples=1, generator=gen).item()
            picked = int(order.cpu()[choice].item())
    else:
        if same_dev or gen is None:
            picked = int(torch.multinomial(probs, num_samples=1, generator=gen).item())
        else:
            picked = int(torch.multinomial(probs.cpu(), num_samples=1, generator=gen).item())
    if base_idx is not None:
        return int(base_idx[picked].item())
    return picked


@torch.inference_mode()
def generate(model, tok: Tokenizer, prompt: str, *, max_new_tokens: int = 64,
             temperature: float = 0.0, top_p: float = 0.9, top_k: int = 0,
             repetition_penalty: float = 1.0,
             stop_strings: Optional[Sequence[str]] = None,
             seed: Optional[int] = None,
             allowed_mask: Optional[torch.Tensor] = None, device: Optional[torch.device] = None,
             bos_id: int = BOS_ID, eos_id: int = EOS_ID,
             on_text: Optional[Callable[[str], None]] = None,
             prompt_lookup: bool = False, prompt_lookup_max: int = 4,
             prompt_lookup_min: int = 2,
             speed: Optional[SpeedOptions] = None) -> dict:
    """自己回帰生成。戻り値: generated_ids / generated_text / stop_reason などの dict。

    追加パラメータ（すべて既定値で従来と同一動作）:
      repetition_penalty : 1.0 で無効。>1.0 で HF 準拠の penalty
                           (プロンプト＋生成済みトークン: logit>0 なら割り、<=0 なら掛ける)
      top_k              : 0 で無効。>0 なら上位 k トークン以外を -inf に
      stop_strings       : 生成テキスト内に現れたらその手前で切り捨てて停止する文字列のリスト
      on_text            : v6.1 ストリーミング用コールバック。確定した差分テキストを逐次受け取る
                           (連結結果は generated_text と完全一致。不確定 UTF-8 / 停止文字列断片は保留)
    v6.1: inference_mode + 事前確保バッファ (毎 step の torch.cat を廃止) + device 側 Generator。
    v7: ``prompt_lookup`` / ``speed`` は cached decode (``generate_cached``) 専用。
        この非キャッシュ経路では互換のため受け取るだけ（無視）。
    """
    device = device or next(model.parameters()).device
    prompt_ids: List[int] = tok.encode(prompt, add_special_tokens=False).ids
    ids = [bos_id] + prompt_ids
    max_len = getattr(getattr(model, "cfg", None), "max_seq_len", None)
    max_steps = int(max_new_tokens)
    if max_len is not None:
        max_steps = min(max_steps, max(0, int(max_len) - len(ids)))
    capped_by_len = (max_len is not None and max_steps < int(max_new_tokens))
    # v6.1: 事前確保バッファに次トークンを書く (毎 step の torch.cat による再確保・コピーを無くす)
    x = torch.empty((1, len(ids) + max(0, max_steps)), dtype=torch.long, device=device)
    x[0, :len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
    cur_len = len(ids)
    gen = _make_generator(seed, device)
    out_ids: List[int] = []
    stop_reason = "max_new_tokens"
    rep_pen = float(repetition_penalty) if repetition_penalty is not None else 1.0
    if rep_pen <= 0.0:
        rep_pen = 1.0
    top_k = int(top_k) if top_k is not None else 0
    stops = _normalize_stop_strings(stop_strings)
    matched_stop: Optional[str] = None
    emitter = _StreamEmitter(tok, stops) if on_text is not None else None

    was_training = model.training
    model.eval()
    for _ in range(max_steps):
        logits, _mtp = model(x[:, :cur_len], logits_to_keep=1)
        step_logits = logits[0, -1].float()
        seen_ids = x[0, :cur_len] if rep_pen != 1.0 else None
        next_id = _select_next_token(step_logits, seen_ids, rep_pen, allowed_mask, top_k,
                                     temperature, top_p, gen)
        if next_id == eos_id:
            stop_reason = "eos"
            break
        out_ids.append(next_id)
        x[0, cur_len] = next_id
        cur_len += 1
        hit = None
        if emitter is not None:
            delta, hit = emitter.push(next_id)
            if delta:
                on_text(delta)
        elif stops:
            hit = _find_stop(tok.decode(out_ids, skip_special_tokens=False), stops)
        if hit is not None:
            stop_reason = "stop_string"
            matched_stop = hit[1]
            break
    else:
        if capped_by_len:
            stop_reason = "max_seq_len"
    if was_training:
        model.train()

    text = tok.decode(out_ids, skip_special_tokens=False)
    if stops:
        hit = _find_stop(text, stops)
        if hit is not None:
            text, matched_stop = hit
            stop_reason = "stop_string"
            # 切り捨て位置に合わせて ID 列もそろえる（Byte-level BPE は decode→encode がほぼ可逆）
            out_ids = tok.encode(text, add_special_tokens=False).ids
    # 停止時のみ、末尾の孤立 replacement char (不完全 UTF-8) を軽く整える
    text, out_ids, dropped_tail = _decode_clean(tok, out_ids)
    if stops:
        # 万一 re-encode 後に停止文字列が残っていたらもう一度切る（安全策）
        hit = _find_stop(text, stops)
        if hit is not None:
            text = hit[0]
            matched_stop = hit[1]
    if emitter is not None:
        tail = emitter.finalize(text)
        if tail:
            on_text(tail)
    return {
        "generated_ids": out_ids,
        "generated_text": text,
        "generated_token_count": len(out_ids),
        "prompt_token_count": len(prompt_ids),
        "stop_reason": stop_reason,
        "matched_stop": matched_stop,
        "dropped_incomplete_tail": dropped_tail,
    }


def _finish_generation(tok: Tokenizer, out_ids: List[int], stop_reason: str,
                       matched_stop: Optional[str], stops: Sequence[str]):
    """生成し終わった ID 列をテキストに直し、停止文字列・不完全末尾を整える (共通処理)。"""
    text = tok.decode(out_ids, skip_special_tokens=False)
    if stops:
        hit = _find_stop(text, stops)
        if hit is not None:
            text, matched_stop = hit
            stop_reason = "stop_string"
            out_ids = tok.encode(text, add_special_tokens=False).ids
    text, out_ids, dropped_tail = _decode_clean(tok, out_ids)
    if stops:
        hit = _find_stop(text, stops)
        if hit is not None:
            text = hit[0]
            matched_stop = hit[1]
    return text, out_ids, dropped_tail, stop_reason, matched_stop


@torch.inference_mode()
def _fast_greedy_cached(model, tok: Tokenizer, prompt_ids: List[int], *,
                        max_new_tokens: int, rep_pen: float,
                        allowed_mask: Optional[torch.Tensor], stops: Sequence[str],
                        device: torch.device, eos_id: int, max_len: Optional[int],
                        bos_id: int,
                        prompt_lookup: bool = False, prompt_lookup_max: int = 4,
                        prompt_lookup_min: int = 2,
                        speed: Optional[SpeedOptions] = None) -> dict:
    """v6: greedy デコードをデバイス上だけで回す高速経路 (毎トークンの .item() 同期なし)。

    生成は max_new_tokens (または残り文脈長) まで止まらずに進め、最後に 1 回だけ
    host へ取り出して eos / 停止文字列 / max_seq_len / max_new_tokens を判定する。
    戻り値は ``generate_cached`` と同じ dict 形式 (greedy では従来と同一の出力)。

    v7: ``prompt_lookup=True`` で Prompt Lookup Decoding（プロンプト＋生成済みの n-gram 一致から
    最大 ``prompt_lookup_max`` トークンを下書きし、1 回の forward でまとめて検証・確定）。
    repetition_penalty != 1.0 のときは下書き検証が単純化できないため通常経路に落ちる。
    出力トークン列は従来の greedy と完全に一致する。
    """
    from .model import KouunCache

    ids = [bos_id] + prompt_ids
    max_steps = int(max_new_tokens)
    if max_len is not None:
        max_steps = min(max_steps, max(0, int(max_len) - len(ids)))
    if max_steps <= 0:
        sr = "max_new_tokens" if int(max_new_tokens) <= 0 else "max_seq_len"
        text, out_ids, dropped, sr, mstop = _finish_generation(tok, [], sr, None, stops)
        return {"generated_ids": out_ids, "generated_text": text,
                "generated_token_count": len(out_ids), "prompt_token_count": len(prompt_ids),
                "stop_reason": sr, "matched_stop": mstop, "dropped_incomplete_tail": dropped,
                "decode_syncs": 1, "prompt_lookup_rounds": 0, "prompt_lookup_draft": 0,
                "prompt_lookup_accepted": 0, "backbone_forwards": 1}
    capped_by_len = (max_len is not None and max_steps < int(max_new_tokens))
    cache = KouunCache(model)
    prompt_tensor = torch.tensor([ids], dtype=torch.long, device=device)
    logits = model.forward_with_cache(prompt_tensor, cache, logits_to_keep=1, speed=speed)
    cur = logits[0, -1]
    gen = torch.empty(max_steps, dtype=torch.long, device=device)
    n_pref = len(ids)
    seen_buf = torch.empty(n_pref + max_steps, dtype=torch.long, device=device)
    seen_buf[:n_pref] = prompt_tensor[0]
    n_seen = n_pref
    backbone_forwards = 1

    use_lookup = bool(prompt_lookup and rep_pen == 1.0)
    if not use_lookup:
        for step in range(max_steps):
            sl = cur.float()
            if rep_pen != 1.0:
                uniq = torch.unique(seen_buf[:n_seen])
                sel = sl.index_select(0, uniq)
                sel = torch.where(sel > 0, sel / rep_pen, sel * rep_pen)
                sl = sl.clone()
                sl.index_copy_(0, uniq, sel)
            if allowed_mask is not None:
                sl = sl.masked_fill(~allowed_mask, float("-inf"))
            nxt = torch.argmax(sl)
            gen[step] = nxt
            seen_buf[n_seen] = nxt
            n_seen += 1
            if step + 1 >= max_steps:
                break
            cur = model.forward_with_cache(nxt.view(1, 1), cache, logits_to_keep=1, speed=speed)[0, -1]
            backbone_forwards += 1
        n_rounds = n_draft = n_accept = 0
        decode_syncs = 1
    else:
        # ---- v7: Prompt Lookup Decoding (n-gram / suffix 投機・追加学習ゼロ) ----
        index = PromptLookupIndex(min_ngram=int(prompt_lookup_min),
                                  max_ngram=max(int(prompt_lookup_min), int(prompt_lookup_max)))
        index.add_many(ids)
        n_rounds = n_draft = n_accept = 0
        decode_syncs = 0
        step = 0
        while step < max_steps:
            sl = cur.float()
            if allowed_mask is not None:
                sl = sl.masked_fill(~allowed_mask, float("-inf"))
            nxt = int(torch.argmax(sl).item())
            decode_syncs += 1
            gen[step] = nxt
            index.add(nxt)
            seen_buf[n_seen] = nxt
            n_seen += 1
            step += 1
            if step >= max_steps:
                break
            draft = index.draft(max_draft=min(int(prompt_lookup_max), max_steps - step))
            if not draft:
                cur = model.forward_with_cache(
                    torch.tensor([[nxt]], dtype=torch.long, device=device), cache,
                    logits_to_keep=1, speed=speed)[0, -1]
                backbone_forwards += 1
                continue
            n_rounds += 1
            n_draft += len(draft)
            snap = cache.snapshot()
            inp = torch.tensor([[nxt] + draft], dtype=torch.long, device=device)
            out_logits = model.forward_with_cache(inp, cache, logits_to_keep=None, speed=speed)
            backbone_forwards += 1
            m = len(draft)
            k = 0
            for j in range(m):
                lg = out_logits[0, j].float()
                if allowed_mask is not None:
                    lg = lg.masked_fill(~allowed_mask, float("-inf"))
                pred = int(torch.argmax(lg).item())
                decode_syncs += 1
                if pred == draft[j]:
                    k += 1
                else:
                    break
            n_accept += k
            if k == m:
                # 下書き全受理: まとめて確定し、最後の位置の logits が次の入力
                for j in range(m):
                    tok_d = draft[j]
                    gen[step] = tok_d
                    index.add(tok_d)
                    seen_buf[n_seen] = tok_d
                    n_seen += 1
                    step += 1
                cur = out_logits[0, m]
            else:
                # 途中拒否: キャッシュを戻して受理分だけ再 feed し、次のトークンを argmax に任せる
                cache.restore(snap)
                accepted = draft[:k]
                for j in range(k):
                    tok_d = accepted[j]
                    gen[step] = tok_d
                    index.add(tok_d)
                    seen_buf[n_seen] = tok_d
                    n_seen += 1
                    step += 1
                re_inp = torch.tensor([[nxt] + accepted], dtype=torch.long, device=device)
                re_logits = model.forward_with_cache(re_inp, cache, logits_to_keep=1, speed=speed)
                backbone_forwards += 1
                cur = re_logits[0, -1]
    # ---- ここで初めて host へ出す (1 回だけの同期) ----
    gen_list = gen.tolist()
    eos_pos = None
    for i, t in enumerate(gen_list):
        if int(t) == int(eos_id):
            eos_pos = i
            break
    if eos_pos is not None:
        cand = gen_list[:eos_pos]
        sr0 = "eos"
    else:
        cand = gen_list
        sr0 = "max_seq_len" if capped_by_len else "max_new_tokens"
    text, out_ids, dropped, sr, mstop = _finish_generation(tok, cand, sr0, None, stops)
    return {"generated_ids": out_ids, "generated_text": text,
            "generated_token_count": len(out_ids), "prompt_token_count": len(prompt_ids),
            "stop_reason": sr, "matched_stop": mstop,
            "dropped_incomplete_tail": dropped, "decode_syncs": int(decode_syncs),
            "prompt_lookup_rounds": int(n_rounds), "prompt_lookup_draft": int(n_draft),
            "prompt_lookup_accepted": int(n_accept), "backbone_forwards": int(backbone_forwards)}


@torch.inference_mode()
def generate_cached(model, tok: Tokenizer, prompt: str, *, max_new_tokens: int = 64,
                    temperature: float = 0.0, top_p: float = 0.9, top_k: int = 0,
                    repetition_penalty: float = 1.0,
                    stop_strings: Optional[Sequence[str]] = None,
                    seed: Optional[int] = None,
                    allowed_mask: Optional[torch.Tensor] = None,
                    device: Optional[torch.device] = None,
                    bos_id: int = BOS_ID, eos_id: int = EOS_ID,
                    on_text: Optional[Callable[[str], None]] = None,
                    prompt_lookup: bool = False, prompt_lookup_max: int = 4,
                    prompt_lookup_min: int = 2,
                    speed: Optional[SpeedOptions] = None) -> dict:
    """Attention KV キャッシュ + Mamba-2 conv/SSM 状態キャッシュを使った高速自己回帰生成。

    デコード 1 トークンあたり O(1) の状態更新で済み、全系列再 forward を行わない。
    戻り値の dict は ``generate()`` と同一形式。greedy では ``generate()`` と同一の
    トークン列を返す (CPU FP32 で検証済み)。

    v6: greedy (temperature<=0) はデバイス上だけで max_new_tokens 個生成し、最後に 1 回
    だけ host へ取り出す高速経路 (毎トークンの .item() 同期なし) を使う。
    v6.1: ``on_text`` を渡したときは高速 greedy 経路を使わず 1 トークンずつ確定差分を返す
          (ストリーミング表示)。サンプリングの repetition_penalty 用 seen も事前確保バッファ。

    前提: model が ``supports_cached_decode(model)`` を満たすこと
    (pure-PyTorch SSM の KouunLLM)。非対応なら NotImplementedError を投げるので、
    呼び出し側で ``generate()`` にフォールバックする。
    """
    from .model import KouunCache, supports_cached_decode

    if not supports_cached_decode(model):
        raise NotImplementedError("このモデルは cached decode に対応していません (mamba_ssm impl / 非対応構造)")

    device = device or next(model.parameters()).device
    prompt_ids: List[int] = tok.encode(prompt, add_special_tokens=False).ids
    rep_pen = float(repetition_penalty) if repetition_penalty is not None else 1.0
    if rep_pen <= 0.0:
        rep_pen = 1.0
    top_k = int(top_k) if top_k is not None else 0
    stops = _normalize_stop_strings(stop_strings)
    max_len = getattr(getattr(model, "cfg", None), "max_seq_len", None)
    was_training = model.training
    model.eval()
    try:
        if (temperature is None or float(temperature) <= 0) and on_text is None:
            return _fast_greedy_cached(
                model, tok, prompt_ids, max_new_tokens=int(max_new_tokens),
                rep_pen=rep_pen, allowed_mask=allowed_mask, stops=stops,
                device=device, eos_id=int(eos_id), max_len=max_len, bos_id=int(bos_id),
                prompt_lookup=bool(prompt_lookup), prompt_lookup_max=int(prompt_lookup_max),
                prompt_lookup_min=int(prompt_lookup_min), speed=speed)
        ids = [bos_id] + prompt_ids
        max_steps = int(max_new_tokens)
        if max_len is not None:
            max_steps = min(max_steps, max(0, int(max_len) - len(ids)))
        capped_by_len = (max_len is not None and max_steps < int(max_new_tokens))
        gen = _make_generator(seed, device)
        out_ids: List[int] = []
        stop_reason = "max_new_tokens"
        matched_stop: Optional[str] = None
        emitter = _StreamEmitter(tok, stops) if on_text is not None else None
        cache = KouunCache(model)
        prompt_tensor = torch.tensor([ids], dtype=torch.long, device=device)
        # v6.1: repetition_penalty 用 seen を事前確保バッファにする (毎 token の CPU→GPU コピー廃止)
        seen_buf = torch.empty(len(ids) + max(0, max_steps), dtype=torch.long, device=device)
        seen_buf[:len(ids)] = prompt_tensor[0]
        n_seen = len(ids)
        logits: Optional[torch.Tensor] = None
        pending_id: Optional[int] = None
        for _ in range(max_steps):
            if logits is None:
                if pending_id is None:
                    step_in = prompt_tensor
                else:
                    step_in = torch.tensor([[pending_id]], dtype=torch.long, device=device)
                logits = model.forward_with_cache(step_in, cache, logits_to_keep=1, speed=speed)
                pending_id = None
            step_logits = logits[0, -1].float()
            seen_ids = seen_buf[:n_seen] if rep_pen != 1.0 else None
            next_id = _select_next_token(step_logits, seen_ids, rep_pen, allowed_mask, top_k,
                                         temperature, top_p, gen)
            if next_id == eos_id:
                stop_reason = "eos"
                break
            out_ids.append(next_id)
            seen_buf[n_seen] = next_id
            n_seen += 1
            pending_id = next_id
            logits = None
            hit = None
            if emitter is not None:
                delta, hit = emitter.push(next_id)
                if delta:
                    on_text(delta)
            elif stops:
                hit = _find_stop(tok.decode(out_ids, skip_special_tokens=False), stops)
            if hit is not None:
                stop_reason = "stop_string"
                matched_stop = hit[1]
                break
        else:
            if capped_by_len:
                stop_reason = "max_seq_len"
        text, out_ids, dropped_tail, stop_reason, matched_stop = _finish_generation(
            tok, out_ids, stop_reason, matched_stop, stops)
        if emitter is not None:
            tail = emitter.finalize(text)
            if tail:
                on_text(tail)
        return {
            "generated_ids": out_ids,
            "generated_text": text,
            "generated_token_count": len(out_ids),
            "prompt_token_count": len(prompt_ids),
            "stop_reason": stop_reason,
            "matched_stop": matched_stop,
            "dropped_incomplete_tail": dropped_tail,
        }
    finally:
        if was_training:
            model.train()


class ChatSession:
    """v6 多ターン会話セッション: KV + SSM 状態キャッシュをターンをまたいで再利用する。

    - 会話テキストを履歴として保持し、次ターンではトークナイザ結果が前回の fed 列と
      完全に前綴一致する場合だけ差分トークンを feed する (一致しなければ自動で CV リセット)。
      → 出力は毎ターン全履歴をから feed した場合と完全に同一 (prefix check で保証)。
    - greedy は device 上だけで生成し、終了時に 1 回だけ host へ取り出す。
    """

    def __init__(self, model, tok: Tokenizer, device: Optional[torch.device] = None,
                 allowed_mask: Optional[torch.Tensor] = None,
                 bos_id: int = BOS_ID, eos_id: int = EOS_ID):
        from .model import KouunCache, supports_cached_decode

        self.model = model
        self.tok = tok
        self.device = device or next(model.parameters()).device
        self.allowed_mask = allowed_mask
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        self.cache_supported = supports_cached_decode(model)
        self.cache = KouunCache(model) if self.cache_supported else None
        self.context: str = ""
        self.fed_ids: List[int] = []
        self.turn = 0
        self.last_reused_tokens = 0
        self.total_reused_tokens = 0
        self.reset_count = 0

    def reset(self) -> None:
        from .model import KouunCache
        if self.cache_supported:
            self.cache = KouunCache(self.model)
        self.fed_ids = []
        self.context = ""

    def _feed(self, full_ids: List[int]) -> Optional[torch.Tensor]:
        from .model import KouunCache
        if not self.cache_supported or not full_ids:
            return None
        reuse = (self.cache is not None and 0 < len(self.fed_ids) < len(full_ids)
                 and full_ids[:len(self.fed_ids)] == self.fed_ids)
        self.last_reused_tokens = 0
        if reuse:
            new_tokens = full_ids[len(self.fed_ids):]
            self.last_reused_tokens = len(self.fed_ids)
            self.total_reused_tokens += len(self.fed_ids)
        else:
            self.cache = KouunCache(self.model)
            new_tokens = list(full_ids)
            self.reset_count += 1
        inp = torch.tensor([new_tokens], dtype=torch.long, device=self.device)
        logits = self.model.forward_with_cache(inp, self.cache, logits_to_keep=1)
        self.fed_ids = list(full_ids)
        return logits[0, -1]

    @torch.inference_mode()
    def generate_turn(self, turn_text: str, *, max_new_tokens: int = 128,
                      temperature: float = 0.6, top_p: float = 0.9, top_k: int = 40,
                      repetition_penalty: float = 1.15,
                      stop_strings: Optional[Sequence[str]] = None,
                      seed: Optional[int] = None,
                      on_text: Optional[Callable[[str], None]] = None) -> dict:
        """1 ターン分を生成し、会話履歴に追記する。戻り値は generate_cached 互換 dict。

        v6.1: ``on_text`` を渡すと 1 トークンずつ確定差分を返すストリーミング表示になる
              (greedy でも高速一括経路を使わず、逐次確定する)。
        """
        was_training = self.model.training
        self.model.eval()
        try:
            new_text = turn_text
            self.turn += 1
            context = (self.context + ("\n" if self.context else "") + new_text) if self.turn > 1 else new_text
            max_len = getattr(getattr(self.model, "cfg", None), "max_seq_len", None)
            full_ids = [self.bos_id] + self.tok.encode(context, add_special_tokens=False).ids
            if max_len is not None and len(full_ids) >= int(max_len):
                # 履歴が長すぎる → 文脈をリセットして今回のターンだけにする
                self._reset_keep_turn = True
                self.context = ""
                context = new_text
                full_ids = [self.bos_id] + self.tok.encode(context, add_special_tokens=False).ids
                from .model import KouunCache
                if self.cache_supported:
                    self.cache = KouunCache(self.model)
                self.fed_ids = []
                self.reset_count += 1
            rep_pen = float(repetition_penalty) if repetition_penalty is not None else 1.0
            if rep_pen <= 0.0:
                rep_pen = 1.0
            top_k = int(top_k) if top_k is not None else 0
            stops = _normalize_stop_strings(stop_strings)
            if not self.cache_supported:
                out = generate(self.model, self.tok, context, max_new_tokens=max_new_tokens,
                               temperature=temperature, top_p=top_p, top_k=top_k,
                               repetition_penalty=rep_pen, stop_strings=stops, seed=seed,
                               allowed_mask=self.allowed_mask, device=self.device,
                               bos_id=self.bos_id, eos_id=self.eos_id, on_text=on_text)
                self.context = context + out["generated_text"]
                out["cache_reused_tokens"] = 0
                out["cache_reset"] = True
                return out
            cur = self._feed(full_ids)
            greedy = (temperature is None or float(temperature) <= 0)
            max_steps = int(max_new_tokens)
            if max_len is not None:
                max_steps = min(max_steps, max(0, int(max_len) - len(full_ids)))
            if cur is None:
                cur = torch.zeros(self.tok.get_vocab_size(), device=self.device)
                max_steps = 0
            capped_by_len = (max_len is not None and max_steps < int(max_new_tokens))
            emitter = _StreamEmitter(self.tok, stops) if on_text is not None else None
            if greedy and on_text is None:
                gen_t = torch.empty(max_steps, dtype=torch.long, device=self.device)
                n_pref = len(self.fed_ids)
                seen_buf = torch.empty(n_pref + max_steps, dtype=torch.long, device=self.device)
                if n_pref:
                    seen_buf[:n_pref] = torch.tensor(self.fed_ids, dtype=torch.long, device=self.device)
                n_seen = n_pref
                for step in range(max_steps):
                    sl = cur.float()
                    if rep_pen != 1.0:
                        uniq = torch.unique(seen_buf[:n_seen])
                        sel = sl.index_select(0, uniq)
                        sel = torch.where(sel > 0, sel / rep_pen, sel * rep_pen)
                        sl = sl.clone()
                        sl.index_copy_(0, uniq, sel)
                    if self.allowed_mask is not None:
                        sl = sl.masked_fill(~self.allowed_mask, float("-inf"))
                    nxt = torch.argmax(sl)
                    gen_t[step] = nxt
                    seen_buf[n_seen] = nxt
                    n_seen += 1
                    if step + 1 >= max_steps:
                        break
                    cur = self.model.forward_with_cache(nxt.view(1, 1), self.cache, logits_to_keep=1)[0, -1]
                gen_list = gen_t.tolist()
                if max_steps > 0:
                    # feed 済みは生成トークンのうち最後の 1 個を除いた分
                    self.fed_ids.extend(gen_list[:max_steps - 1])
                if max_steps <= 0:
                    sr0 = "max_new_tokens" if int(max_new_tokens) <= 0 else "max_seq_len"
                    cand = []
                else:
                    eos_pos = None
                    for i, t in enumerate(gen_list):
                        if int(t) == self.eos_id:
                            eos_pos = i
                            break
                    if eos_pos is not None:
                        cand = gen_list[:eos_pos]
                        sr0 = "eos"
                    else:
                        cand = gen_list
                        sr0 = "max_seq_len" if capped_by_len else "max_new_tokens"
                text, out_ids, dropped, stop_reason, matched_stop = _finish_generation(
                    self.tok, cand, sr0, None, stops)
            else:
                # per-token: _select_next_token (generate_cached と同じ手順。greedy とストリーミングもここ)
                gen = _make_generator(seed, self.device)
                out_ids = []
                stop_reason = "max_new_tokens"
                matched_stop = None
                pending_logits = cur
                n_pref = len(self.fed_ids)
                seen_buf = torch.empty(n_pref + max(0, max_steps) + 1, dtype=torch.long,
                                       device=self.device)
                if n_pref:
                    seen_buf[:n_pref] = torch.tensor(self.fed_ids, dtype=torch.long, device=self.device)
                n_seen = n_pref
                for _ in range(max_steps):
                    step_logits = pending_logits.float()
                    seen_ids = seen_buf[:n_seen] if rep_pen != 1.0 else None
                    next_id = _select_next_token(step_logits, seen_ids, rep_pen, self.allowed_mask,
                                                 top_k, temperature, top_p, gen)
                    if next_id == self.eos_id:
                        stop_reason = "eos"
                        break
                    out_ids.append(next_id)
                    seen_buf[n_seen] = next_id
                    n_seen += 1
                    hit = None
                    if emitter is not None:
                        delta, hit = emitter.push(next_id)
                        if delta:
                            on_text(delta)
                    elif stops:
                        hit = _find_stop(self.tok.decode(out_ids, skip_special_tokens=False), stops)
                    if hit is not None:
                        stop_reason = "stop_string"
                        matched_stop = hit[1]
                        break
                    self.fed_ids.append(next_id)
                    if max_len is not None and len(self.fed_ids) >= int(max_len):
                        stop_reason = "max_seq_len"
                        break
                    pending_logits = self.model.forward_with_cache(
                        torch.tensor([[next_id]], dtype=torch.long, device=self.device),
                        self.cache, logits_to_keep=1)[0, -1]
                text, out_ids, dropped, stop_reason, matched_stop = _finish_generation(
                    self.tok, out_ids, stop_reason, matched_stop, stops)
            if emitter is not None:
                tail = emitter.finalize(text)
                if tail:
                    on_text(tail)
            self.context = context + text
            text2, out_ids2, dropped2 = text, out_ids, dropped
            return {
                "generated_ids": out_ids2,
                "generated_text": text2,
                "generated_token_count": len(out_ids2),
                "prompt_token_count": len(full_ids) - 1,
                "stop_reason": stop_reason,
                "matched_stop": matched_stop,
                "dropped_incomplete_tail": dropped2,
                "cache_reused_tokens": int(self.last_reused_tokens),
                "cache_reset": bool(self.last_reused_tokens == 0),
            }
        finally:
            if was_training:
                self.model.train()


@torch.inference_mode()
def generate_speculative(model, tok: Tokenizer, prompt: str, *, max_new_tokens: int = 64,
                         temperature: float = 0.0, top_p: float = 0.9, top_k: int = 0,
                         repetition_penalty: float = 1.0,
                         stop_strings: Optional[Sequence[str]] = None,
                         seed: Optional[int] = None,
                         allowed_mask: Optional[torch.Tensor] = None,
                         device: Optional[torch.device] = None,
                         bos_id: int = BOS_ID, eos_id: int = EOS_ID,
                         verify_greedy: bool = False,
                         speed: Optional[SpeedOptions] = None) -> dict:
    """MTP ヘッド（t+2 予測）による自己投機（speculative）デコード。

    1 回の forward で候補 2 トークン（本体が選んだ p1 と、MTP が提案する p2）を進め、
    本体の出力で p2 を検証する。受理されれば 1 forward で 2 トークン進む。
    v7: ``mtp_steps >= 2`` の多段 MTP では、段数分の下書きを連鎖生成して 1 回の forward で
    まとめて検証する（貪欲では最大 1 + mtp_steps トークンを 1 forward で進める）。
    - greedy (temperature<=0) では ``generate_cached`` と**完全に同じトークン列**を返す。
    - 棄却時はキャッシュをスナップショットに戻して受理分を fed し直す（Mamba 状態も復元）。
    - temperature>0 / MTP なし / キャッシュ非対応のときは通常の ``generate_cached`` /
      ``generate`` にフォールバックする。
    """
    from .model import KouunCache, supports_cached_decode

    if not supports_cached_decode(model):
        raise NotImplementedError("このモデルは cached decode に対応していません")
    has_mtp = getattr(model, "mtp", None) is not None and hasattr(model, "_project")
    if (temperature is not None and temperature > 0) or not has_mtp:
        import time as _time
        _f0 = _time.perf_counter()
        res = generate_cached(model, tok, prompt, max_new_tokens=max_new_tokens,
                              temperature=temperature, top_p=top_p, top_k=top_k,
                              repetition_penalty=repetition_penalty, stop_strings=stop_strings,
                              seed=seed, allowed_mask=allowed_mask, device=device,
                              bos_id=bos_id, eos_id=eos_id, speed=speed)
        _el = _time.perf_counter() - _f0
        res.update({"spec_accepted": 0, "spec_rejected": 0, "accepted_tokens": 0,
                    "backbone_forwards": res.get("generated_token_count", 0) + 1,
                    "mtp_forwards": 0, "elapsed_s": _el,
                    "effective_tok_per_s": (res.get("generated_token_count", 0) / _el) if _el > 0 else 0.0,
                    "greedy_match": True if verify_greedy else None, "fallback": True})
        return res

    device = device or next(model.parameters()).device
    import time as _time
    _t0 = _time.perf_counter()
    prompt_ids: List[int] = tok.encode(prompt, add_special_tokens=False).ids
    ids = [bos_id] + prompt_ids
    gen = torch.Generator(device="cpu").manual_seed(int(seed)) if seed is not None else None
    out_ids: List[int] = []
    stop_reason = "max_new_tokens"
    max_len = getattr(getattr(model, "cfg", None), "max_seq_len", None)
    rep_pen = float(repetition_penalty) if repetition_penalty is not None else 1.0
    if rep_pen <= 0.0:
        rep_pen = 1.0
    top_k = int(top_k) if top_k is not None else 0
    stops = _normalize_stop_strings(stop_strings)
    matched_stop: Optional[str] = None
    accepted = 0
    rejected = 0
    backbone_forwards = 0
    mtp_forwards = 0

    was_training = model.training
    model.eval()
    cache = KouunCache(model)
    if max_len is not None and len(ids) >= max_len:
        stop_reason = "max_seq_len"
    else:
        prompt_tensor = torch.tensor([ids], dtype=torch.long, device=device)
        logits, hidden = model.forward_with_cache(prompt_tensor, cache, logits_to_keep=1,
                                                  return_hidden=True, speed=speed)
        backbone_forwards += 1
        cur_logits = logits[0, -1].float()
        h_cur = hidden[:, -1:]
        mtp_is_multi = isinstance(model.mtp, torch.nn.ModuleList)
        while len(out_ids) < max_new_tokens:
            if max_len is not None and len(ids) + len(out_ids) >= max_len:
                stop_reason = "max_seq_len"
                break
            seen_ids = torch.tensor(ids + out_ids, dtype=torch.long, device=device) if rep_pen != 1.0 else None
            p1 = _select_next_token(cur_logits, seen_ids, rep_pen, allowed_mask, top_k,
                                    temperature, top_p, gen)
            if p1 == eos_id:
                stop_reason = "eos"
                break
            out_ids.append(p1)
            if stops:
                hit = _find_stop(tok.decode(out_ids, skip_special_tokens=False), stops)
                if hit is not None:
                    stop_reason = "stop_string"
                    matched_stop = hit[1]
                    break
            if len(out_ids) >= max_new_tokens:
                break
            if max_len is not None and len(ids) + len(out_ids) >= max_len:
                stop_reason = "max_seq_len"
                break
            if mtp_is_multi:
                # ---- v7 多段 MTP: 段数分の下書きを連鎖生成 → 1 回の forward でまとめて検証 ----
                draft: List[int] = []
                h_prev = h_cur
                tok_in = p1
                for stage in model.mtp:
                    if len(out_ids) + len(draft) >= max_new_tokens:
                        break
                    if max_len is not None and len(ids) + len(out_ids) + len(draft) >= max_len:
                        break
                    ne = model.embed_tokens(torch.tensor([[tok_in]], dtype=torch.long, device=device))
                    hp = stage(h_prev, ne)
                    mtp_forwards += 1
                    dl = model._project(hp)[0, -1].float()
                    if rep_pen != 1.0:
                        seen_ctx = torch.tensor(ids + out_ids + draft, dtype=torch.long, device=device)
                    else:
                        seen_ctx = None
                    pd = _select_next_token(dl, seen_ctx, rep_pen, allowed_mask, top_k,
                                            temperature, top_p, gen)
                    draft.append(pd)
                    h_prev = hp
                    tok_in = pd
                    if pd == eos_id:
                        break
                snap = cache.snapshot()
                inp = torch.tensor([[p1] + draft], dtype=torch.long, device=device)
                out_logits, out_hidden = model.forward_with_cache(
                    inp, cache, logits_to_keep=None, return_hidden=True, speed=speed)
                backbone_forwards += 1
                m = len(draft)
                k = 0
                for j in range(m):
                    if rep_pen != 1.0:
                        seen_j = torch.tensor(ids + out_ids + draft[:j], dtype=torch.long, device=device)
                    else:
                        seen_j = None
                    pred = _select_next_token(out_logits[0, j].float(), seen_j, rep_pen, allowed_mask,
                                              top_k, temperature, top_p, gen)
                    if pred == draft[j]:
                        k += 1
                    else:
                        break
                if k > 0:
                    accepted += k
                    stop_now = False
                    for j in range(k):
                        dj = draft[j]
                        if dj == eos_id:
                            stop_reason = "eos"
                            stop_now = True
                            break
                        out_ids.append(dj)
                        if stops:
                            hit = _find_stop(tok.decode(out_ids, skip_special_tokens=False), stops)
                            if hit is not None:
                                stop_reason = "stop_string"
                                matched_stop = hit[1]
                                stop_now = True
                                break
                        if len(out_ids) >= max_new_tokens:
                            break
                    if stop_now:
                        break
                if k == m:
                    cur_logits = out_logits[0, m].float()
                    h_cur = out_hidden[:, m:m + 1]
                else:
                    rejected += 1
                    cache.restore(snap)
                    acc_tokens = draft[:k]
                    re_inp = torch.tensor([[p1] + acc_tokens], dtype=torch.long, device=device)
                    if len(acc_tokens) == 0:
                        lg_re, h_re = model.forward_with_cache(re_inp, cache, logits_to_keep=1,
                                                               return_hidden=True, speed=speed)
                        cur_logits = lg_re[0, -1].float()
                        h_cur = h_re[:, -1:]
                    else:
                        lg_re, h_re = model.forward_with_cache(re_inp, cache, logits_to_keep=None,
                                                               return_hidden=True, speed=speed)
                        cur_logits = lg_re[0, -1].float()
                        h_cur = h_re[:, -1:]
                    backbone_forwards += 1
                continue
            # ---- MTP 下書き: h_t と emb(p1) → token_{t+2} の候補 p2 ----
            p1_t = torch.tensor([[p1]], dtype=torch.long, device=device)
            next_emb = model.embed_tokens(p1_t)
            mtp_hidden = model.mtp(h_cur, next_emb)
            mtp_forwards += 1
            draft_logits = model._project(mtp_hidden)[0, -1].float()
            seen_after_p1 = (torch.tensor(ids + out_ids, dtype=torch.long, device=device)
                             if rep_pen != 1.0 else None)
            p2 = _select_next_token(draft_logits, seen_after_p1, rep_pen, allowed_mask, top_k,
                                    temperature, top_p, gen)
            snap = cache.snapshot()
            two = torch.tensor([[p1, p2]], dtype=torch.long, device=device)
            out_logits, out_hidden = model.forward_with_cache(two, cache, logits_to_keep=None,
                                                              return_hidden=True, speed=speed)
            backbone_forwards += 1
            p2_true = _select_next_token(out_logits[0, 0].float(), seen_after_p1, rep_pen,
                                         allowed_mask, top_k, temperature, top_p, gen)
            if p2_true == p2:
                accepted += 1
                if p2 == eos_id:
                    stop_reason = "eos"
                    break
                out_ids.append(p2)
                if stops:
                    hit = _find_stop(tok.decode(out_ids, skip_special_tokens=False), stops)
                    if hit is not None:
                        stop_reason = "stop_string"
                        matched_stop = hit[1]
                        break
                cur_logits = out_logits[0, 1].float()
                h_cur = out_hidden[:, 1:2]
            else:
                rejected += 1
                cache.restore(snap)
                logits1, h1 = model.forward_with_cache(
                    torch.tensor([[p1]], dtype=torch.long, device=device), cache,
                    logits_to_keep=1, return_hidden=True, speed=speed)
                backbone_forwards += 1
                cur_logits = logits1[0, -1].float()
                h_cur = h1[:, -1:]
    if was_training:
        model.train()
    elapsed_s = _time.perf_counter() - _t0

    text = tok.decode(out_ids, skip_special_tokens=False)
    if stops:
        hit = _find_stop(text, stops)
        if hit is not None:
            text, matched_stop = hit
            stop_reason = "stop_string"
            out_ids = tok.encode(text, add_special_tokens=False).ids
    text, out_ids, dropped_tail = _decode_clean(tok, out_ids)
    if stops:
        hit = _find_stop(text, stops)
        if hit is not None:
            text = hit[0]
            matched_stop = hit[1]
    result = {
        "generated_ids": out_ids,
        "generated_text": text,
        "generated_token_count": len(out_ids),
        "prompt_token_count": len(prompt_ids),
        "stop_reason": stop_reason,
        "matched_stop": matched_stop,
        "dropped_incomplete_tail": dropped_tail,
        "spec_accepted": accepted,
        "spec_rejected": rejected,
        "accepted_tokens": accepted,
        "backbone_forwards": backbone_forwards,
        "mtp_forwards": mtp_forwards,
        "elapsed_s": elapsed_s,
        "effective_tok_per_s": (len(out_ids) / elapsed_s) if elapsed_s > 0 else 0.0,
        "greedy_match": None,
    }
    if verify_greedy:
        ref = generate_cached(model, tok, prompt, max_new_tokens=max_new_tokens,
                              temperature=temperature, top_p=top_p, top_k=top_k,
                              repetition_penalty=repetition_penalty, stop_strings=stop_strings,
                              seed=seed, allowed_mask=allowed_mask, device=device,
                              bos_id=bos_id, eos_id=eos_id)
        result["greedy_match"] = (ref["generated_ids"] == out_ids)
    return result
