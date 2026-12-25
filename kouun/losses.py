"""言語モデル損失ユーティリティ。

- ``z_loss_term(logits, labels)`` : z-loss = mean(logsumexp(logits)^2)（有効トークンのみ）
- ``linear_ce_tensor(hidden, head, targets, ...)`` : fused chunked linear + cross entropy。
  巨大な [N, V] logits を一気に作らずチャンクごとに ``linear -> CE`` するので
  学習ピーク VRAM を削減できる（``full`` と loss・勾配が一致）。
  戻り値はデバイス上のテンソルのみで、ホスト同期 (.item()) を一切行わない
  （v3: 学習ループの毎 step 同期を廃止するため）。
- ``linear_ce_mean(...)`` : 従来の互換 API (情報 dict に Python の float / int を返す)。
- Adaptive 2 段ヘッド（``AdaptiveLMHead``）にも同じインターフェースで対応。
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .components import autocast_disabled, cached_scalar
from .head import AdaptiveLMHead


# v9: SFT pattern テンソルを (pattern, dtype, device) ごとに起動時 1 回だけ作ってキャッシュする
#     (毎 step の torch.tensor(list(pat), device=cuda) が小さな H2D 転送になっていたのを撤去)。
_PATTERN_TENSOR_CACHE: dict = {}


def _pattern_tensor(pat: Sequence[int], dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    key = (tuple(int(x) for x in pat), str(dtype), str(device))
    t = _PATTERN_TENSOR_CACHE.get(key)
    if t is None:
        try:
            with torch.inference_mode(False):
                t = torch.tensor(list(pat), dtype=dtype, device=device)
        except Exception:  # noqa: BLE001
            t = torch.tensor(list(pat), dtype=dtype, device=device)
        if len(_PATTERN_TENSOR_CACHE) > 128:
            _PATTERN_TENSOR_CACHE.clear()
        _PATTERN_TENSOR_CACHE[key] = t
    return t


# ---------------------------------------------------------------------------
# v5: SFT 回答部分重み付け (Response-Weighted Loss) と Unlikelihood 用の補助
# ---------------------------------------------------------------------------
def _pattern_masks(ids: torch.Tensor, patterns: Sequence[Sequence[int]],
                   max_len: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """ids [B,T] の中のトークン列パターン一致について (start_mask, end_mask) を返す。

    start_mask[b, s] = パターンが位置 s から始まる; end_mask[b, p] = パターンが位置 p-1 で終わる
    (p はパターン直後のトークン位置)。
    """
    B, T = ids.shape
    start = torch.zeros((B, T), dtype=torch.bool, device=ids.device)
    end = torch.zeros((B, T), dtype=torch.bool, device=ids.device)
    for pat in patterns:
        L = len(pat)
        if L == 0 or T < L:
            continue
        pat_t = _pattern_tensor(pat, ids.dtype, ids.device)
        win = ids.unfold(1, L, 1)                     # [B, T-L+1, L]
        eq = (win == pat_t).all(dim=-1)                # [B, T-L+1]
        start[:, :T - L + 1] |= eq
        if T > L:
            end[:, L:T] |= eq[:, :T - L]
    return start, end


def build_sft_token_weights(ids: torch.Tensor, answer_patterns: Sequence[Sequence[int]],
                            instruction_patterns: Sequence[Sequence[int]],
                            prompt_weight: float = 0.2, response_weight: float = 1.0,
                            bos_id: Optional[int] = None) -> Optional[torch.Tensor]:
    """テンプレート別のトークン損失重み [B,T] を作る (v5 ③ Response-Weighted Loss)。

    - ``## 回答\\n`` / ``## Response\\n`` (answer_patterns) の直後から回答。回答トークンは response_weight
    - 回答以外のテンプレート区間 (指示等) は prompt_weight
    - ヘッダを含まない通常の事前学習文書は 1.0 のまま (bos_id で文書を区切って判定)
    - prompt_weight == response_weight == 1.0 なら None (重み付け不要)

    ids と同じ形のテンソルを返す (目標トークン位置 t に対して w[:, t] を使う)。
    """
    if float(prompt_weight) == 1.0 and float(response_weight) == 1.0:
        return None
    B, T = ids.shape
    device = ids.device
    ans_start, ans_end = _pattern_masks(ids, answer_patterns)
    ins_start, _ins_end = _pattern_masks(ids, instruction_patterns)
    pos = (torch.arange(T, device=device, dtype=torch.long) + 1) * 2   # 位置が大きいほど大きい

    # 最新イベント (bos / 指示ヘッダ開始 / 回答ヘッダ終了) を cummax で追う
    enc = torch.zeros((B, T), dtype=torch.long, device=device)
    enc = torch.where(ins_start, pos, enc)           # type 0 = プロンプト
    enc = torch.where(ans_end, pos + 1, enc)         # type 1 = 回答
    if bos_id is not None:
        enc = torch.where(ids == bos_id, pos, enc)   # 文書先頭で状態リセット
    last = torch.cummax(enc, dim=1).values
    in_response = ((last & 1) == 1) & (last > 0)

    # この文書にヘッダがあるか (bos でリセットし、ヘッダイベントの type 1 を追う)
    henc = torch.where(ans_end | ins_start, pos + 1, torch.zeros_like(pos).expand(B, T))
    if bos_id is not None:
        henc = torch.where(ids == bos_id, pos, henc)
    hlast = torch.cummax(henc, dim=1).values
    has_header = ((hlast & 1) == 1) & (hlast > 0)

    w = torch.ones((B, T), dtype=torch.float32, device=device)
    w_resp = cached_scalar(float(response_weight), device)
    w_prompt = cached_scalar(float(prompt_weight), device)
    w = torch.where(has_header, torch.where(in_response, w_resp, w_prompt), w)
    return w


def repeated_target_mask(ids: torch.Tensor, window: int = 32,
                        bos_id: Optional[int] = None,
                        ignore_ids: Sequence[int] = ()) -> torch.Tensor:
    """直近 window トークン以内に既出のトークンを目標とする位置を True にする [B,T] bool (v5 ⑤)。

    ids[:, t] が「目標トークン」となる位置 t に対して、ids[:, t-k] (1<=k<=window) と同じ文書内で
    ids[:, t] が既に出ているなら True。bos_id を渡すと文書をまたいだ既出を無視する。
    ignore_ids (bos/eos/pad など) は常に False。
    """
    B, T = ids.shape
    m = torch.zeros((B, T), dtype=torch.bool, device=ids.device)
    if T <= 1 or window <= 0:
        return m
    if bos_id is not None:
        doc = (ids == int(bos_id)).to(torch.int32).cumsum(dim=1)
    else:
        doc = None
    W = min(int(window), T - 1)
    for k in range(1, W + 1):
        eq = ids[:, k:] == ids[:, :-k]
        if doc is not None:
            eq = eq & (doc[:, k:] == doc[:, :-k])
        m[:, k:] |= eq
    for sp in ignore_ids:
        m &= (ids != int(sp))
    return m


def z_loss_term(logits: torch.Tensor, labels: torch.Tensor, ignore_index: int = -100) -> torch.Tensor:
    """mean over valid tokens of logsumexp(logits)^2 (logits: [..., V], labels: [...]).

    v3: 有効トークンの有無をホストで判定せず、デバイス上のマスクで平均する（同期なし）。
    """
    flat_logits = logits.float().reshape(-1, logits.size(-1))
    flat_labels = labels.reshape(-1)
    valid = flat_labels != ignore_index
    lse = torch.logsumexp(flat_logits, dim=-1)
    z = (lse * lse) * valid.to(lse.dtype)
    denom = valid.sum().clamp(min=1).to(lse.dtype)
    return z.sum() / denom


def _is_adaptive(head) -> bool:
    return isinstance(head, AdaptiveLMHead)


def _head_weight(head):
    if isinstance(head, nn.Module):
        if hasattr(head, "weight"):
            return head.weight
        return None
    return head


def linear_ce_terms(hidden: torch.Tensor, head, targets: torch.Tensor, *,
                    ignore_index: int = -100, chunk_size: Optional[int] = None,
                    z_loss: float = 0.0, loss_weights: Optional[torch.Tensor] = None,
                    repeat_mask: Optional[torch.Tensor] = None,
                    unlikelihood_weight: float = 0.0,
                    selective_loss_alpha: float = 0.0,
                    token_ce_out: Optional[list] = None,
                    ce_fp16: bool = False
                    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """v5: 重み付き CE + z-loss + Unlikelihood をまとめて計算する。

    - ``loss_weights`` [N] (任意): トークン別の損失重み (SFT 回答部分重み付け)。None なら全有効トークン 1.0
    - ``repeat_mask`` [N] bool (任意) と ``unlikelihood_weight`` > 0: 直近ウィンドウ内の既出トークンを
      logits ベースで抑制する Unlikelihood 損失 ``-log(1 - p(y))`` を加算する。
    - ``selective_loss_alpha`` (v6, 0..1): 簡単すぎる低損失トークンを軽く下げる Selective Loss。
      トークン重み ``1 - alpha * exp(-ce_t)`` (正解確率 p が高いほど小さい) を掛け、重み合計で正規化。
    - ``token_ce_out`` (v6, list 任意): 渡すと per-token CE (detached, [chunk] の list) を追記する。
    - ``ce_fp16`` (v9): True なら FP16/BF16 logits を FP32 にキャストせず log_softmax をそのまま
      計算する (logits の FP32 実体化 [chunk,V] を廃止。出力 dtype が fp16/bf16 のときだけ有効)。
    - 戻り値: (total_loss, z_loss_mean, n_valid_tokens, unlikelihood_loss)

    すべてデバイス上のテンソルでホスト同期しない。重みも Unlikelihood も無いときは従来の
    F.cross_entropy 経路をそのまま使う (高速)。
    """
    hidden = hidden.reshape(-1, hidden.size(-1))
    targets = targets.reshape(-1)
    # グラフ形状を毎 step 一定に保つ（DDP static_graph 対応）ため、repeat_mask があれば
    # 重みが 0 の step でも Unlikelihood 項を計算し、係数だけスケジュールする。
    ul_on = repeat_mask is not None and float(unlikelihood_weight) >= 0.0
    sel_alpha = float(selective_loss_alpha or 0.0)
    sel_on = sel_alpha > 0.0
    want_tok = token_ce_out is not None
    w_flat = None
    if loss_weights is not None:
        w_flat = loss_weights.reshape(-1).to(dtype=torch.float32, device=hidden.device)
    if _is_adaptive(head):
        # adaptive head: 階層的 softmax の平均 NLL (従来経路)。重み・unlikelihood は full head のみ対応
        loss = head.mean_nll(hidden, targets, ignore_index=ignore_index, chunk_size=chunk_size)
        zero = loss.new_zeros(())
        return loss, zero, (targets != ignore_index).sum().to(loss.dtype), zero
    weight = _head_weight(head)
    if weight is None:
        raise TypeError(f"unsupported lm_head type: {type(head)!r}")
    N = targets.shape[0]
    valid = targets != ignore_index
    n_valid_t = valid.sum().to(torch.float32)
    denom = n_valid_t.clamp(min=1.0)
    ul_mask_flat = None
    if ul_on:
        ul_mask_flat = (repeat_mask.reshape(-1).to(device=hidden.device) & valid).to(torch.float32)
    weighted = (w_flat is not None) or sel_on
    zf = torch.float32

    def _chunk_terms(lf: torch.Tensor, ys: torch.Tensor, vs: torch.Tensor, ws, um):
        """1 チャンク分 [n, V] logits → (ce_sum, z_sum, ul_sum, ul_count, wden, tok_ce)。

        lf が fp16/bf16 (ce_fp16) のときは FP32 キャストを作らず、
        F.log_softmax をそのまま計算して正解トークンの log-prob だけ抜く (v9)。
        """
        half = lf.dtype in (torch.float16, torch.bfloat16)
        dev = lf.device
        tok_ce = None
        if half:
            # log_softmax は CUDA カーネル内部で fp32 累積 (出力は入力 dtype)。
            # ※ autocast 下では log_softmax が fp32 へ昇格されるポリシーなので、明示的に無効化して
            #    fp16/bf16 のまま計算する (FP32 [chunk,V] の実体化を作らないのが v9 ce_fp16 の狙い)。
            # logprob = logit - logsumexp なので raw = -logprob(target) で CE になる。
            with autocast_disabled(lf.device):
                lp = F.log_softmax(lf, dim=-1)
            tgt_lp = lp.gather(-1, ys.clamp(min=0).unsqueeze(-1)).squeeze(-1).to(zf)
            raw = -tgt_lp
            ce_tok = torch.where(vs, raw, torch.zeros_like(raw))
            prob = torch.exp(tgt_lp) if ul_on else None
            logZ = None
        elif weighted or ul_on or want_tok:
            logZ = torch.logsumexp(lf, dim=-1)
            tgt_logit = lf.gather(-1, ys.clamp(min=0).unsqueeze(-1)).squeeze(-1)
            raw = logZ - tgt_logit
            ce_tok = torch.where(vs, raw, torch.zeros_like(raw))
            prob = torch.exp(tgt_logit - logZ) if ul_on else None
        else:
            logZ = None
            raw = None
            ce_tok = None
            prob = None
        if want_tok:
            tok_ce = ce_tok.detach()
        wden = torch.zeros((), dtype=zf, device=dev)
        if half or weighted or ul_on:
            if weighted:
                if sel_on:
                    w_eff = 1.0 - sel_alpha * torch.exp(-raw.detach().clamp(max=30.0))
                    w_eff = torch.where(vs, w_eff, torch.zeros_like(w_eff))
                    if ws is not None:
                        w_eff.mul_(ws)          # 追加テンソルを増やさない
                elif ws is not None:
                    w_eff = ws
                else:
                    w_eff = torch.ones_like(raw)
                ce_s = raw.mul_(w_eff).sum()    # raw はこの後使わないので in-place (省メモリ)
                wden = w_eff.sum()
            else:
                ce_s = ce_tok.sum()
        else:
            ce_s = F.cross_entropy(lf, ys, ignore_index=ignore_index, reduction="sum")
        if z_loss:
            with autocast_disabled(lf.device):
                lse = (logZ if logZ is not None else torch.logsumexp(lf, dim=-1)).to(zf)
            z_s = ((lse * lse) * vs.to(zf)).sum()
        else:
            z_s = torch.zeros((), dtype=zf, device=dev)
        if ul_on:
            p = torch.clamp(prob, max=1.0 - 1e-6)
            ul_tok = -torch.log1p(-p)
            ul_s = (ul_tok * um).sum()
            ul_c = um.sum()
        else:
            ul_s = torch.zeros((), dtype=zf, device=dev)
            ul_c = torch.zeros((), dtype=zf, device=dev)
        return ce_s, z_s, ul_s, ul_c, wden, tok_ce

    def _to_loss_dtype(logits: torch.Tensor) -> torch.Tensor:
        if ce_fp16 and logits.dtype in (torch.float16, torch.bfloat16):
            return logits
        return logits.float()

    step = None if (chunk_size is None or chunk_size >= N) else int(chunk_size)
    if step is None:
        logits = F.linear(hidden, weight)
        lf = _to_loss_dtype(logits)
        ws = None
        if weighted or ul_on:
            ws = torch.where(valid, w_flat.to(zf), torch.zeros((), dtype=zf, device=lf.device)) \
                if w_flat is not None else None
        ce_sum, z_sum, ul_sum, ul_cnt, wden_t, tok_ce = _chunk_terms(lf, targets, valid, ws, ul_mask_flat)
        if token_ce_out is not None:
            token_ce_out.append(tok_ce)
    else:
        ce_sum = hidden.new_zeros((), dtype=torch.float32)
        z_sum = hidden.new_zeros((), dtype=torch.float32)
        ul_sum = hidden.new_zeros((), dtype=torch.float32)
        ul_cnt = hidden.new_zeros((), dtype=torch.float32)
        wden_t = hidden.new_zeros((), dtype=torch.float32)
        for s in range(0, N, step):
            e = min(N, s + step)
            logits = F.linear(hidden[s:e], weight)
            lf = _to_loss_dtype(logits)
            ys = targets[s:e]
            vs = valid[s:e]
            ws = None
            if weighted or ul_on:
                if w_flat is not None:
                    ws = torch.where(vs, w_flat[s:e].to(zf),
                                     torch.zeros((), dtype=zf, device=lf.device))
            um = ul_mask_flat[s:e] if ul_mask_flat is not None else None
            cs, zs, us, uc, wd, tok_ce = _chunk_terms(lf, ys, vs, ws, um)
            ce_sum = ce_sum + cs
            z_sum = z_sum + zs
            ul_sum = ul_sum + us
            ul_cnt = ul_cnt + uc
            wden_t = wden_t + wd
            if token_ce_out is not None:
                token_ce_out.append(tok_ce)
    if weighted:
        ce = ce_sum / wden_t.clamp(min=1e-8)
    else:
        ce = ce_sum / denom
    zl = z_sum / denom
    ul = ul_sum / ul_cnt.clamp(min=1.0) if ul_on else hidden.new_zeros(())
    total = ce + (float(z_loss) * zl if z_loss else 0.0) + (float(unlikelihood_weight) * ul if ul_on else 0.0)
    return total, zl, n_valid_t, ul


def linear_ce_tensor(hidden: torch.Tensor, head, targets: torch.Tensor, *,
                     ignore_index: int = -100, chunk_size: Optional[int] = None,
                     z_loss: float = 0.0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """hidden [..., D] と targets [...] から (平均 CE+z-loss, z_loss 平均, 有効トークン数) を返す。

    すべてデバイス上のテンソルで、ホスト同期は行わない。
    """
    total, zl, n_valid_t, _ul = linear_ce_terms(hidden, head, targets, ignore_index=ignore_index,
                                                chunk_size=chunk_size, z_loss=z_loss)
    return total, zl, n_valid_t


def linear_ce_mean(hidden: torch.Tensor, head, targets: torch.Tensor, *,
                   ignore_index: int = -100, chunk_size: Optional[int] = None,
                   z_loss: float = 0.0) -> Tuple[torch.Tensor, dict]:
    """hidden [..., D] と targets [...] から平均 CE（+ z-loss）を返す。

    head: ``nn.Linear`` / 重みテンソル [V, D] / ``AdaptiveLMHead``。
    chunk_size=None は full（一括 linear）だが、それでも 1 回の linear で [N, V] を作る。
    戻り値の info は Python の float / int（互換 API。eval / テスト用）。
    """
    total, zl, n_valid = linear_ce_tensor(hidden, head, targets, ignore_index=ignore_index,
                                          chunk_size=chunk_size, z_loss=z_loss)
    return total, {"z_loss": float(zl.detach().cpu()), "n_tokens": int(n_valid.item())}
