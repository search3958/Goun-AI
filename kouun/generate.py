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

from typing import List, Optional, Sequence, Tuple

import torch
from tokenizers import Tokenizer

BOS_ID, EOS_ID, PAD_ID, UNK_ID = 0, 1, 2, 3
REPLACEMENT_CHAR = "\ufffd"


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
        (語彙全体 V の CPU 転送・ソートを廃止)。greedy は top_k の先頭をそのまま返す。
    """
    if rep_pen != 1.0 and seen_ids is not None:
        uniq = torch.unique(seen_ids)
        selected = step_logits.index_select(0, uniq)
        selected = torch.where(selected > 0, selected / rep_pen, selected * rep_pen)
        step_logits = step_logits.clone()
        step_logits.index_copy_(0, uniq, selected)
    if allowed_mask is not None:
        step_logits = step_logits.masked_fill(~allowed_mask, float("-inf"))
    greedy = temperature is None or temperature <= 0
    n = step_logits.numel()
    base_idx: Optional[torch.Tensor] = None
    logits_k = step_logits
    if 0 < top_k < n:
        vals, idx = torch.topk(step_logits, top_k)
        if greedy:
            return int(idx[0].item())
        logits_k = vals
        base_idx = idx
    if greedy:
        return int(torch.argmax(step_logits).item())
    probs = torch.softmax(logits_k / float(temperature), dim=-1)
    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_probs, order = torch.sort(probs, descending=True)
        cum = torch.cumsum(sorted_probs, dim=-1)
        keep = (cum - sorted_probs) < float(top_p)
        keep[0] = True
        sorted_probs = torch.where(keep, sorted_probs, torch.zeros_like(sorted_probs))
        sorted_probs = sorted_probs / sorted_probs.sum()
        choice = torch.multinomial(sorted_probs.cpu(), num_samples=1, generator=gen).item()
        picked = int(order.cpu()[choice].item())
    else:
        choice = torch.multinomial(probs.cpu(), num_samples=1, generator=gen).item()
        picked = int(choice)
    if base_idx is not None:
        return int(base_idx[picked].item())
    return picked


@torch.no_grad()
def generate(model, tok: Tokenizer, prompt: str, *, max_new_tokens: int = 64,
             temperature: float = 0.0, top_p: float = 0.9, top_k: int = 0,
             repetition_penalty: float = 1.0,
             stop_strings: Optional[Sequence[str]] = None,
             seed: Optional[int] = None,
             allowed_mask: Optional[torch.Tensor] = None, device: Optional[torch.device] = None,
             bos_id: int = BOS_ID, eos_id: int = EOS_ID) -> dict:
    """自己回帰生成。戻り値: generated_ids / generated_text / stop_reason などの dict。

    追加パラメータ（すべて既定値で従来と同一動作）:
      repetition_penalty : 1.0 で無効。>1.0 で HF 準拠の penalty
                           (プロンプト＋生成済みトークン: logit>0 なら割り、<=0 なら掛ける)
      top_k              : 0 で無効。>0 なら上位 k トークン以外を -inf に
      stop_strings       : 生成テキスト内に現れたらその手前で切り捨てて停止する文字列のリスト
    """
    device = device or next(model.parameters()).device
    prompt_ids: List[int] = tok.encode(prompt, add_special_tokens=False).ids
    ids = [bos_id] + prompt_ids
    x = torch.tensor([ids], dtype=torch.long, device=device)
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

    was_training = model.training
    model.eval()
    for _ in range(max_new_tokens):
        if max_len is not None and x.shape[1] >= max_len:
            stop_reason = "max_seq_len"
            break
        logits, _mtp = model(x, logits_to_keep=1)
        step_logits = logits[0, -1].float()
        next_id = _select_next_token(step_logits, x[0], rep_pen, allowed_mask, top_k,
                                     temperature, top_p, gen)
        if next_id == eos_id:
            stop_reason = "eos"
            break
        out_ids.append(next_id)
        x = torch.cat([x, torch.tensor([[next_id]], dtype=torch.long, device=device)], dim=1)
        # ---- stop_strings: トークン境界をまたぐ停止文字列も検出できるようテキストで見る ----
        if stops:
            hit = _find_stop(tok.decode(out_ids, skip_special_tokens=False), stops)
            if hit is not None:
                stop_reason = "stop_string"
                matched_stop = hit[1]
                break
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
    return {
        "generated_ids": out_ids,
        "generated_text": text,
        "generated_token_count": len(out_ids),
        "prompt_token_count": len(prompt_ids),
        "stop_reason": stop_reason,
        "matched_stop": matched_stop,
        "dropped_incomplete_tail": dropped_tail,
    }


@torch.no_grad()
def generate_cached(model, tok: Tokenizer, prompt: str, *, max_new_tokens: int = 64,
                    temperature: float = 0.0, top_p: float = 0.9, top_k: int = 0,
                    repetition_penalty: float = 1.0,
                    stop_strings: Optional[Sequence[str]] = None,
                    seed: Optional[int] = None,
                    allowed_mask: Optional[torch.Tensor] = None,
                    device: Optional[torch.device] = None,
                    bos_id: int = BOS_ID, eos_id: int = EOS_ID) -> dict:
    """Attention KV キャッシュ + Mamba-2 conv/SSM 状態キャッシュを使った高速自己回帰生成。

    デコード 1 トークンあたり O(1) の状態更新で済み、全系列再 forward を行わない。
    戻り値の dict は ``generate()`` と同一形式。greedy では ``generate()`` と同一の
    トークン列を返す (CPU FP32 で検証済み)。

    前提: model が ``supports_cached_decode(model)`` を満たすこと
    (pure-PyTorch SSM の KouunLLM)。非対応なら NotImplementedError を投げるので、
    呼び出し側で ``generate()`` にフォールバックする。
    """
    from .model import KouunCache, supports_cached_decode

    if not supports_cached_decode(model):
        raise NotImplementedError("このモデルは cached decode に対応していません (mamba_ssm impl / 非対応構造)")

    device = device or next(model.parameters()).device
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

    was_training = model.training
    model.eval()
    cache = KouunCache(model)
    prompt_tensor = torch.tensor([ids], dtype=torch.long, device=device)
    logits: Optional[torch.Tensor] = None
    pending_id: Optional[int] = None
    for _ in range(max_new_tokens):
        if max_len is not None and len(ids) + len(out_ids) >= max_len:
            stop_reason = "max_seq_len"
            break
        if logits is None:
            if pending_id is None:
                step_in = prompt_tensor
            else:
                step_in = torch.tensor([[pending_id]], dtype=torch.long, device=device)
            logits = model.forward_with_cache(step_in, cache, logits_to_keep=1)
            pending_id = None
        step_logits = logits[0, -1].float()
        # repetition_penalty=1.0 のときは seen_ids を作らない (毎 token の O(T) コピーを廃止)
        seen_ids = torch.tensor(ids + out_ids, dtype=torch.long, device=device) if rep_pen != 1.0 else None
        next_id = _select_next_token(step_logits, seen_ids, rep_pen, allowed_mask, top_k,
                                     temperature, top_p, gen)
        if next_id == eos_id:
            stop_reason = "eos"
            break
        out_ids.append(next_id)
        pending_id = next_id
        logits = None
        if stops:
            hit = _find_stop(tok.decode(out_ids, skip_special_tokens=False), stops)
            if hit is not None:
                stop_reason = "stop_string"
                matched_stop = hit[1]
                break
    if was_training:
        model.train()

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
    return {
        "generated_ids": out_ids,
        "generated_text": text,
        "generated_token_count": len(out_ids),
        "prompt_token_count": len(prompt_ids),
        "stop_reason": stop_reason,
        "matched_stop": matched_stop,
        "dropped_incomplete_tail": dropped_tail,
    }


@torch.no_grad()
def generate_speculative(model, tok: Tokenizer, prompt: str, *, max_new_tokens: int = 64,
                         temperature: float = 0.0, top_p: float = 0.9, top_k: int = 0,
                         repetition_penalty: float = 1.0,
                         stop_strings: Optional[Sequence[str]] = None,
                         seed: Optional[int] = None,
                         allowed_mask: Optional[torch.Tensor] = None,
                         device: Optional[torch.device] = None,
                         bos_id: int = BOS_ID, eos_id: int = EOS_ID,
                         verify_greedy: bool = False) -> dict:
    """MTP ヘッド（t+2 予測）による自己投機（speculative）デコード。

    1 回の forward で候補 2 トークン（本体が選んだ p1 と、MTP が提案する p2）を進め、
    本体の出力で p2 を検証する。受理されれば 1 forward で 2 トークン進む。
    - greedy (temperature<=0) では ``generate_cached`` と**完全に同じトークン列**を返す。
    - 棄却時はキャッシュをスナップショットに戻して p1 だけを fed し直す（Mamba 状態も復元）。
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
                              bos_id=bos_id, eos_id=eos_id)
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
                                                  return_hidden=True)
        backbone_forwards += 1
        cur_logits = logits[0, -1].float()
        h_cur = hidden[:, -1:]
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
                                                              return_hidden=True)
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
                    logits_to_keep=1, return_hidden=True)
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
