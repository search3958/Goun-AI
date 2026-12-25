"""孤雲LLM 本体 (KouunLLM) と MTP 1 段。

- 4 層周期 [SSM×3 → Attention×1] × 全層 MoE (Pre-Norm, RMSNorm FP32)
- MTP: DeepSeek-V3 方式 1 段 (embedding と LM head を本体と共有、専用 Transformer ブロック 1 層)
- weight tying (lm_head.weight is embed_tokens.weight)
- forward は (logits, mtp_logits) を返す
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Set

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .components import (
    AttentionCache,
    KouunAttention,
    KouunMamba2,
    Mamba2Cache,
    RMSNorm,
    RMSNormGated,
    SwiGLU,
)
from .accel import SpeedOptions, next_token_margin
from .config import KouunConfig
from .engram import EngramLite
from .head import AdaptiveLMHead
from .mhc import MHC2
from .moe import DeepSeekMoE, LoRAMoE, MicroLoRAMoE, MoERouter, SplitDimMoE
from .ssm_variants import KouunKDA, KouunMamba3SISO
from .titans import TitansLite


class KouunLayerCache:
    """1 層分のデコードキャッシュ入れ物。"""

    __slots__ = ("layer_type", "cache", "titans_state")

    def __init__(self, layer_type: str):
        self.layer_type = layer_type
        if layer_type == "attn":
            self.cache = AttentionCache()
        else:
            self.cache = Mamba2Cache()
        self.titans_state = None


class KouunCache:
    """推論デコード用の状態キャッシュ (Attention KV + Mamba-2 conv/SSM 状態)。

    ``model.forward_with_cache(input_ids, cache)`` と一緒に使う。
    キャッシュは 1 回の生成呼び出しごとに新規作成する。
    """

    def __init__(self, model: "KouunLLM"):
        self.layers = [KouunLayerCache(layer.layer_type) for layer in model.layers]
        self.seen = 0
        self.token_tail: Optional[torch.Tensor] = None   # Engram の n-gram 文脈用の直近トークン

    # ---- 投機デコード用のスナップショット / 復元 (キャッシュ状態を丸ごとコピー) ----
    def snapshot(self):
        # v3: キャッシュは更新時に再代入で差し替えるだけで in-place 変更しないため、
        # クローン不要の参照スナップショット (O(1)) でよい。titans の S も同様に新テンソル。
        snaps = []
        for lc in self.layers:
            c = lc.cache
            if lc.layer_type == "attn":
                core = (c.k, c.v)
            else:
                core = (c.conv_state, c.ssm_state)
            ts = lc.titans_state
            snaps.append((core[0], core[1], ts))
        return (self.seen, snaps, self.token_tail)

    def restore(self, snapshot) -> None:
        seen, snaps, tail = snapshot
        self.seen = seen
        self.token_tail = tail
        for lc, (a, b, ts) in zip(self.layers, snaps):
            c = lc.cache
            if lc.layer_type == "attn":
                c.k, c.v = a, b
            else:
                c.conv_state, c.ssm_state = a, b
            lc.titans_state = ts


def supports_cached_decode(model) -> bool:
    """model がキャッシュ付き高速デコードに対応するか (非対応なら通常 forward へフォールバック)。"""
    base = getattr(model, "_orig_mod", model)
    if not hasattr(base, "layers") or not hasattr(base, "forward_with_cache"):
        return False
    try:
        for layer in base.layers:
            if layer.layer_type == "ssm":
                if getattr(layer.mixer, "impl", None) != "torch":
                    return False
                if not getattr(layer.mixer, "supports_cache", True):
                    return False
            elif layer.layer_type == "attn":
                if not hasattr(layer.mixer, "forward_with_cache"):
                    return False
            else:
                return False
    except Exception:  # noqa: BLE001
        return False
    return True


class KouunBlock(nn.Module):
    """1 層 = (RMSNorm → Mixer [SSM or GQA Attention]) + (RMSNorm → DeepSeekMoE)。Pre-Norm。"""

    def __init__(self, cfg: KouunConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = cfg.layer_types[layer_idx]     # "ssm" or "attn"
        self.norm1 = RMSNorm(cfg.d_model, cfg.eps)
        if self.layer_type == "ssm":
            ssm_mode = getattr(cfg, "ssm_mode", "mamba2")
            if ssm_mode == "mamba3":
                self.mixer = KouunMamba3SISO(cfg)
            elif ssm_mode == "kda":
                self.mixer = KouunKDA(cfg)
            else:
                self.mixer = KouunMamba2(cfg)
        elif self.layer_type == "attn":
            self.mixer = KouunAttention(cfg)
        else:
            raise ValueError(f"unknown layer type: {self.layer_type}")
        self.norm2 = RMSNorm(cfg.d_model, cfg.eps)
        # v9: ffn_arch="dense" は Dense SwiGLU FFN (MoE ではなく 1 本の FFN。0.1b_turbo 用)
        self.dense_ffn = (getattr(cfg, "ffn_arch", "moe") == "dense")
        if self.dense_ffn:
            self.moe = SwiGLU(cfg.d_model, cfg.dense_ff_dim)
        elif cfg.moe_mode == "lora":
            self.moe = LoRAMoE(cfg)
        elif getattr(cfg, "moe_micro_lora", False):
            self.moe = MicroLoRAMoE(cfg)
        elif int(getattr(cfg, "moe_split_heads", 0) or 0) >= 2:
            self.moe = SplitDimMoE(cfg)
        else:
            self.moe = DeepSeekMoE(cfg)
        self.mhc = MHC2() if getattr(cfg, "residual_mode", "std") == "mhc2" else None
        self.titans = TitansLite(cfg) if getattr(cfg, "use_titans_lite", False) else None
        self.norm_titans = RMSNorm(cfg.d_model, cfg.eps) if self.titans is not None else None

    def forward(self, x: torch.Tensor, doc_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        """doc_ids [B,T] (任意): 文書境界 ID。Attention はブロック対角マスク、SSM は境界で状態リセット。"""
        if self.mhc is not None:
            s0, s1 = x, x
            h_in = self.mhc.read(s0, s1)
            s0, s1 = self.mhc.write(s0, s1, self.mixer(self.norm1(h_in), doc_ids=doc_ids))
            h_in = self.mhc.read(s0, s1)
            s0, s1 = self.mhc.write(s0, s1, self.moe(self.norm2(h_in)))
            x = self.mhc.combine(s0, s1)
        else:
            x = x + self.mixer(self.norm1(x), doc_ids=doc_ids)
            if self.dense_ffn:
                x = x + self.moe(self.norm2(x))
            else:
                x = x + self.moe(self.norm2(x), doc_ids=doc_ids)
        if self.titans is not None:
            y, _ = self.titans(self.norm_titans(x))
            x = x + y
        return x

    def forward_with_cache(self, x: torch.Tensor, layer_cache: "KouunLayerCache",
                           past_len: int, speed_ctx: Optional[dict] = None) -> torch.Tensor:
        """状態キャッシュ付き forward (推論専用)。

        v7: ``speed_ctx`` が渡されると ``DeepSeekMoE.forward_speed``
        (Cross-Layer Router Reuse / Dynamic Top-K k=0/1/2) を使う。
        """
        if self.mhc is not None:
            s0, s1 = x, x
            h_in = self.mhc.read(s0, s1)
            if self.layer_type == "attn":
                y = self.mixer.forward_with_cache(self.norm1(h_in), layer_cache.cache, past_len)
            else:
                y = self.mixer.forward_with_cache(self.norm1(h_in), layer_cache.cache)
            s0, s1 = self.mhc.write(s0, s1, y)
            h_in = self.mhc.read(s0, s1)
            s0, s1 = self.mhc.write(s0, s1, self.moe(self.norm2(h_in)))
            x = self.mhc.combine(s0, s1)
        else:
            if self.layer_type == "attn":
                x = x + self.mixer.forward_with_cache(self.norm1(x), layer_cache.cache, past_len)
            else:
                x = x + self.mixer.forward_with_cache(self.norm1(x), layer_cache.cache)
            h2 = self.norm2(x)
            moe = self.moe
            if (speed_ctx is not None and not self.training and isinstance(moe, DeepSeekMoE)
                    and getattr(moe, "controller", None) is None and not moe.dynamic_topk):
                x = x + moe.forward_speed(h2, speed_ctx)
            else:
                x = x + moe(h2)
        if self.titans is not None:
            y, st = self.titans(self.norm_titans(x), state=layer_cache.titans_state)
            layer_cache.titans_state = st
            x = x + y
        return x

    def extra_repr(self) -> str:
        return f"layer_idx={self.layer_idx}, type={self.layer_type}"


class MTPBlock(nn.Module):
    """MTP 専用 Transformer ブロック 1 層: GQA Attention (RoPE/QK-Norm/sink) + dense SwiGLU FFN。"""

    def __init__(self, cfg: KouunConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model, cfg.eps)
        self.attn = KouunAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model, cfg.eps)
        self.ffn = SwiGLU(cfg.d_model, int(cfg.mtp_ff))

    def forward(self, x: torch.Tensor, doc_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), doc_ids=doc_ids)
        x = x + self.ffn(self.norm2(x))
        return x


class MTPHead(nn.Module):
    """DeepSeek-V3 方式の逐次 MTP 1 段。

    入力: 本体の隠れ状態 h_t と次トークン埋め込み Emb(token_{t+1}) を連結 → eh_proj → MTPBlock
    出力: shared_head_norm を通した隠れ状態 (LM head は本体の tied 重みを共有)
    予測対象: token_{t+2}（本体の 1 トークン先ではなく 2 トークン先）
    損失重み: 初期 0.3 → 後期 0.1 (config の mtp_loss_weight_initial / mtp_loss_weight_final)
    """

    def __init__(self, cfg: KouunConfig):
        super().__init__()
        self.cfg = cfg
        self.enorm = RMSNorm(cfg.d_model, cfg.eps)
        self.hnorm = RMSNorm(cfg.d_model, cfg.eps)
        self.eh_proj = nn.Linear(2 * cfg.d_model, cfg.d_model, bias=False)
        self.block = MTPBlock(cfg)
        self.shared_head_norm = RMSNorm(cfg.d_model, cfg.eps)

    def forward(self, hidden_states: torch.Tensor, next_token_embeds: torch.Tensor,
                doc_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = torch.cat([self.enorm(hidden_states), self.hnorm(next_token_embeds)], dim=-1)
        h = self.eh_proj(h)
        h = self.block(h, doc_ids=doc_ids)
        return self.shared_head_norm(h)


class KouunLLM(nn.Module):
    """孤雲LLM 本体 (config 駆動・全規模共通クラス)。"""

    def __init__(self, cfg: KouunConfig):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList([KouunBlock(cfg, i) for i in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model, cfg.eps)
        if cfg.head_mode == "adaptive":
            self.lm_head = AdaptiveLMHead(cfg.vocab_size, cfg.d_model,
                                          core_size=cfg.adaptive_core_size,
                                          cluster_size=cfg.adaptive_cluster_size,
                                          init_std=cfg.initializer_range)
        else:
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.mtp_steps = max(1, int(getattr(cfg, "mtp_steps", 1) or 1))
        if cfg.mtp_stages >= 1 and self.mtp_steps <= 1:
            self.mtp = MTPHead(cfg)                      # 1 段: 従来と同一の key (mtp.*)
        elif cfg.mtp_stages >= 1:
            # v7 多段 MTP: 段 d は token_{t+2+d} を予測 (modulelist key: mtp.{d}.*)
            self.mtp = nn.ModuleList([MTPHead(cfg) for _ in range(self.mtp_steps)])
        else:
            self.mtp = None
        self.engram = EngramLite(cfg) if getattr(cfg, "use_engram", False) else None
        # v7 推論高速化フック (既定 None = 無効。set_speed_options / attach_two_stage_head で有効化)
        self.speed_options: Optional[SpeedOptions] = None
        self.two_stage_head = None
        self.last_speed_stats: Optional[dict] = None
        self._share_expert_banks(cfg)

        self.post_init()
        self.tie_weights()

    # ------------------------------------------------- v6 ④ Cross-Layer Shared Bank
    def _share_expert_banks(self, cfg: KouunConfig) -> int:
        """隣接 moe_shared_bank_size 層で同一 Expert プールを共有する (v6 ④)。

        - DeepSeekMoE : PackedSwiGLUExperts をそのまま共有
        - SplitDimMoE : 各 head の expert ModuleList を共有
        - MicroLoRAMoE : LoRA アダプタ (lora_A / lora_B) を共有
        戻り値: 共有した層数。
        """
        bank = int(getattr(cfg, "moe_shared_bank_size", 0) or 0)
        if bank < 2:
            return 0
        shared = 0
        for i in range(cfg.n_layers):
            if i % bank == 0:
                continue
            src = self.layers[i - (i % bank)].moe
            dst = self.layers[i].moe
            if isinstance(dst, DeepSeekMoE) and isinstance(src, DeepSeekMoE):
                dst.experts = src.experts
            elif isinstance(dst, SplitDimMoE) and isinstance(src, SplitDimMoE):
                dst.experts = src.experts
            elif isinstance(dst, MicroLoRAMoE) and isinstance(src, MicroLoRAMoE):
                dst.lora_A = src.lora_A
                dst.lora_B = src.lora_B
            else:
                continue
            shared += 1
        return shared

    # ------------------------------------------------------------------ tying
    def tie_weights(self) -> bool:
        if not self.cfg.tie_word_embeddings:
            return False
        if not isinstance(self.lm_head, nn.Linear):
            return False
        self.lm_head.weight = self.embed_tokens.weight
        return self.lm_head.weight is self.embed_tokens.weight

    # ------------------------------------------------------------------ project
    def _project(self, h: torch.Tensor, use_two_stage: bool = False) -> torch.Tensor:
        """最終隠れ状態 → logits。full は tied linear、adaptive は 2 段ヘッド。

        v7: ``use_two_stage=True`` かつ ``model.two_stage_head`` があれば 2 段階層 lm_head
        (クラスタ代表 → 上位クラスタ内だけ本計算) を使う。
        """
        ts = getattr(self, "two_stage_head", None)
        if use_two_stage and ts is not None and isinstance(self.lm_head, nn.Linear):
            return ts(h)
        if isinstance(self.lm_head, nn.Linear):
            return F.linear(h, self.lm_head.weight)
        return self.lm_head(h)

    # ------------------------------------------------------------ v7 speed hooks
    def set_speed_options(self, options) -> "SpeedOptions":
        """推論高速化オプションをモデルに設定する (dict / SpeedOptions)。"""
        if isinstance(options, SpeedOptions):
            self.speed_options = options
        else:
            self.speed_options = SpeedOptions.from_dict(options) if isinstance(options, dict) else SpeedOptions()
        return self.speed_options

    def clear_speed_options(self) -> None:
        self.speed_options = None

    # ------------------------------------------------------------------ init
    @torch.no_grad()
    def post_init(self) -> None:
        std = self.cfg.initializer_range
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding, MoERouter)):
                nn.init.normal_(m.weight, mean=0.0, std=std)
            elif isinstance(m, AdaptiveLMHead):
                m.reset_parameters(std)
        # residual 出力射影は 1/sqrt(2*n_layers) で縮小初期化 (GPT-2 方式)
        depth_scale = 1.0 / math.sqrt(2 * max(1, self.cfg.n_layers))
        for name, p in self.named_parameters():
            if name.endswith(("o_proj.weight", "out_proj.weight", "down_proj.weight")):
                nn.init.normal_(p, mean=0.0, std=std * depth_scale)
        # 念のため FP32 を保証したい重みを再確認
        for m in self.modules():
            if isinstance(m, (RMSNorm, RMSNormGated)):
                m.weight.data = m.weight.data.float().fill_(1.0)
            if isinstance(m, MoERouter):
                m.weight.data = m.weight.data.float()
                m.e_score_correction_bias.data = m.e_score_correction_bias.data.float().zero_()

    # ---------------------------------------------------------------- forward
    def _encode(self, input_ids: torch.Tensor, grad_checkpoint: bool = False,
                checkpoint_layers: Optional[Set[int]] = None,
                doc_ids: Optional[torch.Tensor] = None):
        """入力 ID を本体に通して (tok_emb, 最終 RMSNorm 後の隠れ状態 h) を返す。"""
        if input_ids.dim() != 2:
            raise ValueError("input_ids must be [batch, seq]")
        tok_emb = self.embed_tokens(input_ids)         # [B,T,D]
        if self.engram is not None:
            tok_emb = self.engram(input_ids, tok_emb)
        x = tok_emb
        for i, layer in enumerate(self.layers):
            if grad_checkpoint and (checkpoint_layers is None or i in checkpoint_layers):
                x = checkpoint(lambda inp, _layer=layer, _doc=doc_ids: _layer(inp, doc_ids=_doc),
                               x, use_reentrant=False)
            else:
                x = layer(x, doc_ids=doc_ids)
        h = self.norm(x)                               # final RMSNorm (FP32)
        return tok_emb, h

    def _mtp_hidden(self, h: torch.Tensor, tok_emb: torch.Tensor, grad_checkpoint: bool = False,
                    doc_ids: Optional[torch.Tensor] = None):
        """MTP 隠れ状態を返す。1 段は Tensor [B,T,D]、多段 (mtp_steps>=2) は List[Tensor]。

        - 段 0: 位置 t の h_t と Emb(token_{t+1}) → token_{t+2} を予測
        - 段 d (v7): 前段の隠れ状態と Emb(token_{t+1+d}) → token_{t+2+d} を予測
        """
        if self.mtp is None:
            return None
        if isinstance(self.mtp, MTPHead):
            next_emb = torch.cat([tok_emb[:, 1:], tok_emb[:, -1:]], dim=1)
            if grad_checkpoint:
                return checkpoint(self.mtp, h, next_emb, doc_ids, use_reentrant=False)
            return self.mtp(h, next_emb, doc_ids=doc_ids)
        B, T, D = tok_emb.shape
        outs = []
        prev_h = h
        for d, stage in enumerate(self.mtp):
            shift = d + 1
            if shift < T:
                next_emb = torch.cat([tok_emb[:, shift:], tok_emb[:, -1:].expand(B, shift, D)], dim=1)
            else:
                next_emb = tok_emb[:, -1:].expand(B, T, D)
            if grad_checkpoint:
                prev_h = checkpoint(stage, prev_h, next_emb, doc_ids, use_reentrant=False)
            else:
                prev_h = stage(prev_h, next_emb, doc_ids=doc_ids)
            outs.append(prev_h)
        return outs

    def forward(self, input_ids: torch.Tensor, grad_checkpoint: bool = False,
                checkpoint_layers: Optional[Set[int]] = None,
                logits_to_keep: Optional[int] = None,
                include_mtp: Optional[bool] = None,
                output_hidden_states: bool = False,
                doc_ids: Optional[torch.Tensor] = None):
        """input_ids: [B, T] long。

        - 既定 (logits_to_keep=None): (logits [B,T,V], mtp_logits [B,T,V] or None)
        - ``logits_to_keep=1``: 最後の 1 トークンだけ lm_head 投影し、MTP も省略
          （推論用。logits は [B, 1, V]、mtp_logits は None）
        - ``output_hidden_states=True``: (h [B,T,D], mtp_h [B,T,D] or None) を返す
          （chunked CE / adaptive head 学習用。lm_head の行列積を行わない）
        - ``doc_ids`` [B,T] (v5 ⑥): パックした窓の文書境界 ID。渡すと別文書のトークンを参照しない
          （Attention はブロック対角 causal + sink、SSM は文書境界で状態リセット）。
        """
        B, T = input_ids.shape if input_ids.dim() == 2 else (0, 0)
        tok_emb, h = self._encode(input_ids, grad_checkpoint, checkpoint_layers, doc_ids=doc_ids)
        if output_hidden_states:
            mtp_h = self._mtp_hidden(h, tok_emb, grad_checkpoint, doc_ids=doc_ids) if self.mtp is not None else None
            return h, mtp_h
        if include_mtp is None:
            include_mtp = (logits_to_keep is None)
        mtp_logits = None
        if include_mtp and self.mtp is not None:
            mtp_h = self._mtp_hidden(h, tok_emb, grad_checkpoint, doc_ids=doc_ids)
            if isinstance(mtp_h, list):
                mtp_logits = [self._project(mh) for mh in mtp_h]
            else:
                mtp_logits = self._project(mtp_h)
        h_out = h if logits_to_keep is None else h[:, -int(logits_to_keep):]
        logits = self._project(h_out)
        return logits, mtp_logits

    # ------------------------------------------------------- cached decode
    def _state_only_layer(self, layer: "KouunBlock", x: torch.Tensor,
                          layer_cache: "KouunLayerCache", past_len: int) -> None:
        """v7 Early Exit / MoD: 出力を捨てて状態キャッシュ (KV / SSM) だけを更新する。

        後続ステップのアテンション / SSM がこのトークンを見落とさないよう状態の整合を保つ。
        MoE / Titans はスキップする（計算量の大きい部分を飛ばせる）。
        """
        h_in = layer.norm1(x)
        mixer = layer.mixer
        if layer.layer_type == "attn" and hasattr(mixer, "cache_only_update"):
            mixer.cache_only_update(h_in, layer_cache.cache, past_len)
        elif hasattr(mixer, "forward_with_cache_state_only"):
            mixer.forward_with_cache_state_only(h_in, layer_cache.cache)
        else:
            # 未対応 mixer は通常更新して出力を捨てる (状態整合を優先)
            if layer.layer_type == "attn":
                mixer.forward_with_cache(h_in, layer_cache.cache, past_len)
            else:
                mixer.forward_with_cache(h_in, layer_cache.cache)

    def forward_with_cache(self, input_ids: torch.Tensor, cache: KouunCache,
                           logits_to_keep: Optional[int] = None,
                           return_hidden: bool = False,
                           speed: Optional[SpeedOptions] = None):
        """キャッシュ付き forward (推論専用・MTP は計算しない)。

        既定の戻り値: logits [B,T,V]。``logits_to_keep=1`` で最後の 1 トークンだけ投影
        （形状 [B,1,V]）。``return_hidden=True`` なら (logits, h [B,T,D]) を返す
        （h は最終 RMSNorm 後で、MTP 自己投機の下書きに使う）。

        v7 ``speed`` (省略時は ``self.speed_options``): すべて既定 off なら従来と同じ計算。
          - early_exit_margin : top1-top2 マージン高 → 残り層を飛ばして出力 (深い層ほど大胆)
          - mod_threshold     : 前層の残差変化量が小さいトークンは中間層の Attention/Expert をスキップ
          - router_reuse_cos  : 直前層とコサイン類似度の高いトークンは前層 routing を再利用
          - infer_dynamic_k   : 確信度の高いトークンは routed expert を k=0/1 に間引く
          - two_stage_lm_head : model.two_stage_head があれば 2 段階層 lm_head を使う
        統計は ``self.last_speed_stats`` に記録される。
        """
        if input_ids.dim() != 2:
            raise ValueError("input_ids must be [batch, seq]")
        sp = speed if speed is not None else getattr(self, "speed_options", None)
        if sp is None:
            sp = SpeedOptions()
        elif isinstance(sp, dict):
            sp = SpeedOptions.from_dict(sp)
        device = input_ids.device
        B, T = input_ids.shape
        N = B * T
        past_len = cache.seen
        x = self.embed_tokens(input_ids)
        if self.engram is not None:
            hist = cache.token_tail
            x = self.engram(input_ids, x, hist=hist)
            k = max(self.engram.n_grams) - 1
            seq = input_ids if hist is None else torch.cat([hist, input_ids], dim=1)
            cache.token_tail = seq[:, -k:].detach().clone()

        n_layers = len(self.layers)
        # Early Exit は decode (T=1) か極少トークンでのみ有効 (prefill 巨大 N で lm_head を毎層呼ばない)
        early_on = bool(sp.early_exit_margin is not None and n_layers >= 2 and (T == 1 or N <= 64))
        mod_on = bool(sp.mod_threshold is not None and n_layers >= 2)
        mod_lo = max(0, int(sp.mod_min_layer))
        mod_hi = (n_layers - 1) if sp.mod_max_layer is None else min(n_layers - 1, int(sp.mod_max_layer))
        moe_speed_on = bool((sp.router_reuse_cos is not None) or sp.infer_dynamic_k)
        ctx = {"speed": sp, "acc": {}, "prev_dir": None, "prev_idx": None, "prev_w": None} if moe_speed_on else None
        use_two_stage = bool(sp.two_stage_lm_head and getattr(self, "two_stage_head", None) is not None
                             and isinstance(self.lm_head, nn.Linear))
        if not sp.enabled():
            self.last_speed_stats = None

        zero_t = torch.zeros((), device=device)
        active = torch.ones(N, dtype=torch.bool, device=device)
        movement = torch.ones(N, dtype=torch.float32, device=device)
        early_tokens_t = zero_t
        layers_saved_t = zero_t
        mod_skipped_t = zero_t

        for i, (layer, layer_cache) in enumerate(zip(self.layers, cache.layers)):
            alive_any = bool(active.any().item()) if early_on else True
            if early_on and not alive_any:
                # 全トークン早期終了済み: 状態キャッシュのみ更新して残り層を丸ごと省略
                if layer.mhc is None:
                    self._state_only_layer(layer, x, layer_cache, past_len)
                    layers_saved_t = layers_saved_t + float(N)
                    continue
            x_before = x
            skip_mask = None
            if mod_on and (mod_lo <= i <= mod_hi) and layer.mhc is None:
                cand = movement < float(sp.mod_threshold)
                if early_on:
                    cand = cand & active
                if bool(cand.any().item()):
                    skip_mask = cand
            if skip_mask is not None and T == 1 and bool(skip_mask.all().item()):
                # 全バッチ行スキップ (T=1 decode): 状態キャッシュのみ更新
                self._state_only_layer(layer, x, layer_cache, past_len)
                mod_skipped_t = mod_skipped_t + skip_mask.float().sum()
            elif early_on and T == 1 and not bool(active.all().item()) and layer.mhc is None:
                # B>1 decode の一部行だけ active: 全行計算して非 active 行は出力を破棄
                x_new = layer.forward_with_cache(x, layer_cache, past_len, speed_ctx=ctx)
                x = torch.where(active.view(B, 1, 1), x_new, x)
                if skip_mask is not None:
                    x = torch.where((~skip_mask).view(B, 1, 1), x, x_before)
                    mod_skipped_t = mod_skipped_t + skip_mask.float().sum()
            else:
                x_new = layer.forward_with_cache(x, layer_cache, past_len, speed_ctx=ctx)
                if early_on and T != 1:
                    x = torch.where(active.view(B, T, 1), x_new, x)
                elif skip_mask is not None and T != 1:
                    x = torch.where((~skip_mask).view(B, T, 1), x_new, x)
                else:
                    x = x_new
                if skip_mask is not None:
                    mod_skipped_t = mod_skipped_t + skip_mask.float().sum()
            # 残差変化量 (||Δ|| / ||x||) を更新: 実際に層が適用されたトークンのみ
            if layer.mhc is None and (mod_on or early_on):
                with torch.no_grad():
                    delta = (x - x_before).float()
                    denom = x_before.float().norm(dim=-1) + 1e-6
                    rel = (delta.norm(dim=-1) / denom).reshape(N).to(movement.dtype)
                    changed = torch.ones(N, dtype=torch.bool, device=device)
                    if skip_mask is not None:
                        changed = changed & (~skip_mask)
                    if early_on:
                        changed = changed & active
                    movement = torch.where(changed, rel, movement)
            # 早期終了判定 (マージンがしきい値以上なら残り層を飛ばす)
            if early_on and i >= max(1, int(sp.early_exit_min_layers)) and alive_any:
                h_chk = self.norm(x).reshape(N, -1)
                act_idx = torch.nonzero(active, as_tuple=False).squeeze(-1)
                if act_idx.numel() > 0:
                    logits_chk = self._project(h_chk.index_select(0, act_idx), use_two_stage=False)
                    marg = next_token_margin(logits_chk)
                    depth_frac = float(i) / float(max(1, n_layers - 1))
                    thr = float(sp.early_exit_margin) * max(0.05, 1.0 - float(sp.early_exit_max_skip) * depth_frac)
                    retire = marg >= thr
                    if bool(retire.any().item()):
                        new_active = active.clone()
                        new_active[act_idx[retire]] = False
                        active = new_active
                        early_tokens_t = early_tokens_t + retire.float().sum()

        h = self.norm(x)
        h_out = h if logits_to_keep is None else h[:, -int(logits_to_keep):]
        logits = self._project(h_out, use_two_stage=use_two_stage)
        cache.seen += input_ids.shape[1]
        if sp.enabled():
            acc = ctx.get("acc", {}) if ctx is not None else {}

            def _f(v):
                if torch.is_tensor(v):
                    return float(v.item())
                return float(v or 0.0)

            self.last_speed_stats = {
                "tokens": int(N), "layers": int(n_layers),
                "early_exit_tokens": int(_f(early_tokens_t)),
                "early_exit_layers_saved": int(_f(layers_saved_t)),
                "mod_skipped": int(_f(mod_skipped_t)),
                "router_reused": int(_f(acc.get("router_reused", 0))),
                "k_zero": int(_f(acc.get("k_zero", 0))),
                "k_one": int(_f(acc.get("k_one", 0))),
                "k_two": int(_f(acc.get("k_two", 0))),
                "two_stage_lm_head": bool(use_two_stage),
            }
        if return_hidden:
            return logits, h
        return logits

    # --------------------------------------------------------------- helpers
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def moe_modules(self):
        return [m for m in self.modules() if isinstance(m, (DeepSeekMoE, LoRAMoE, SplitDimMoE))]

    def update_router_bias(self, update_rate: Optional[float] = None, sync_dist: bool = False) -> int:
        """全層 MoE の aux-loss-free bias を更新 (backward 後に呼ぶ)。

        v3: 全層の負荷統計を 1 本の [n_layers, E] にまとめ、分散学習時も all_reduce を
        1 回だけで済ませる (旧: 層ごとに all_reduce = n_layers 回の通信)。
        """
        pending = []
        for m in self.moe_modules():
            if m.last_topk_idx is None and m.last_load_counts is None:
                continue
            if m.last_load_counts is not None:
                counts = m.last_load_counts
            else:
                counts = m.router._counts_from_topk(m.last_topk_idx)
            pending.append((m, counts.to(dtype=torch.float32)))
        if not pending:
            return 0
        do_sync = sync_dist and dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
        if do_sync:
            if len({c.numel() for _, c in pending}) == 1:
                stacked = torch.stack([c for _, c in pending])
                dist.all_reduce(stacked, op=dist.ReduceOp.SUM)
                vecs = list(stacked.unbind(0))
            else:
                vecs = []
                for _, c in pending:
                    cc = c.clone()
                    dist.all_reduce(cc, op=dist.ReduceOp.SUM)
                    vecs.append(cc)
        else:
            vecs = [c for _, c in pending]
        for (m, _), c in zip(pending, vecs):
            m.last_synced_load_counts = c.detach()
            m.router.update_bias_from_counts(c, update_rate)
            m.last_topk_idx = None
        return len(pending)


# 旧名の別名 (notebook / 既存コードとの互換)
KouunForCausalLM = KouunLLM


# ---------------------------------------------------------------------------
# パラメータ集計: 解析式 (設計カウント) と実測
# ---------------------------------------------------------------------------
def count_kouun_parameters(cfg: KouunConfig) -> Dict[str, int]:
    """設計カウント (仕様表と同じ数え方)。

    - embedding: vocab_size * d_model (LM head は tied なので別計上しない)
    - attention: q/k/v/o 射影 + QK-Norm (2*head_dim) + attention sink (n_q_heads * sink_tokens)
    - SSM: in_proj + depthwise conv (kernel+bias) + dt_bias/A_log/D + gated RMSNorm + out_proj
    - MoE: router (weight + expert bias) + shared expert + routed experts (SwiGLU ×3 行列)
    - 各層 RMSNorm ×2 + 最終 RMSNorm
    - MTP (1 段): eh_proj + enorm/hnorm + Attention ブロック + dense SwiGLU FFN + 2 norms + shared_head_norm
    - active: 1 トークン処理で使う分 (embedding + 全 mixer/norm + router + shared + top_k routed + MTP 全部)
    """
    d = cfg.d_model
    emb = cfg.vocab_size * d

    hd = cfg.head_dim
    attn = (
        d * (cfg.n_q_heads * hd)
        + 2 * d * (cfg.n_kv_heads * hd)
        + (cfg.n_q_heads * hd) * d
        + (2 * hd if cfg.qk_norm else 0)
        + cfg.n_q_heads * cfg.attention_sink_tokens
    )

    d_inner = cfg.d_inner
    nheads = cfg.ssm_nheads
    ng = cfg.ngroups
    ds = cfg.d_state
    d_in_proj = 2 * d_inner + 2 * ng * ds + nheads
    conv_dim = d_inner + 2 * ng * ds
    ssm = (
        d * d_in_proj
        + conv_dim * (cfg.d_conv + 1)     # weight + bias
        + (nheads * 3 + d_inner)          # dt_bias, A_log, D + gated RMSNorm weight
        + d_inner * d                     # out_proj
    )

    expert = 3 * d * cfg.expert_ff
    bank = int(getattr(cfg, "moe_shared_bank_size", 0) or 0)
    n_banks = cfg.n_layers // bank if bank >= 2 else cfg.n_layers
    routed_component = 0          # 銀行共有の対象になる expert パラメータ (1 層あたり)
    if cfg.moe_mode == "lora":
        router = cfg.n_lora_experts * d + cfg.n_lora_experts
        adapter = 2 * cfg.n_lora_experts * d * cfg.lora_rank
        moe_total = router + cfg.n_shared_experts * expert + expert + adapter
        moe_active = router + cfg.n_shared_experts * expert + expert + cfg.top_k * 2 * d * cfg.lora_rank
    elif getattr(cfg, "moe_micro_lora", False):
        ne = int(cfg.moe_micro_lora_experts)
        r = int(cfg.moe_micro_lora_rank)
        router = ne * d + ne
        adapter = 2 * ne * d * r
        moe_total = router + cfg.n_shared_experts * expert + expert + adapter
        moe_active = router + cfg.n_shared_experts * expert + expert + cfg.top_k * 2 * d * r
        routed_component = adapter
    elif int(getattr(cfg, "moe_split_heads", 0) or 0) >= 2:
        h_split = int(cfg.moe_split_heads)
        dh = d // h_split
        router = h_split * (cfg.n_routed_experts * dh + cfg.n_routed_experts)
        moe_total = router + cfg.n_shared_experts * expert + cfg.n_routed_experts * expert
        moe_active = router + cfg.n_shared_experts * expert + cfg.top_k * expert
        routed_component = cfg.n_routed_experts * expert
    elif getattr(cfg, "ffn_arch", "moe") == "dense":
        # v9: Dense SwiGLU FFN (router / expert なし。dense_ff_dim = dense_ff or expert_ff*(1+top_k))
        dense = 3 * d * cfg.dense_ff_dim
        router = 0
        moe_total = dense
        moe_active = dense
        routed_component = 0
    else:
        router = cfg.n_routed_experts * d + cfg.n_routed_experts   # weight + e_score_correction_bias
        moe_total = router + cfg.n_shared_experts * expert + cfg.n_routed_experts * expert
        moe_active = router + cfg.n_shared_experts * expert + cfg.top_k * expert
        routed_component = cfg.n_routed_experts * expert
    norm_layer = 2 * d

    n_attn = cfg.n_attn_layers
    n_ssm = cfg.n_ssm_layers
    non_routed = moe_total - routed_component
    trunk_total = (n_attn * attn + n_ssm * ssm
                   + cfg.n_layers * (non_routed + norm_layer)
                   + n_banks * routed_component + d)
    trunk_active = n_attn * attn + n_ssm * ssm + cfg.n_layers * (moe_active + norm_layer) + d

    mtp_total = 0
    if cfg.mtp_stages >= 1:
        mtp_proj = 2 * d * d + 2 * d          # eh_proj (2d→d) + enorm + hnorm
        mtp_ffn = 3 * d * int(cfg.mtp_ff)     # dense SwiGLU FFN
        n_mtp = max(1, int(getattr(cfg, "mtp_steps", 1) or 1))   # v7 多段 MTP
        mtp_total = (mtp_proj + attn + mtp_ffn + 2 * d + d) * n_mtp  # attn ブロック + norms + shared_head_norm

    total = emb + trunk_total + mtp_total
    active = emb + trunk_active + mtp_total
    return {
        "total": total,
        "active": active,
        "embedding": emb,
        "trunk_total": trunk_total,
        "trunk_active": trunk_active,
        "mtp_total": mtp_total,
        "attention_per_layer": attn,
        "ssm_per_layer": ssm,
        "moe_total_per_layer": moe_total,
        "moe_active_per_layer": moe_active,
        "router_per_layer": router,
        "routing_bias_buffers": (0 if getattr(cfg, "ffn_arch", "moe") == "dense"
                                 else cfg.n_layers * (cfg.n_lora_experts if cfg.moe_mode == "lora" else cfg.n_routed_experts)),
        "n_attn_layers": n_attn,
        "n_ssm_layers": n_ssm,
    }


def summarize_parameters(model: KouunLLM, cfg: KouunConfig) -> Dict[str, object]:
    """実測パラメータ数と内訳。設計カウントと突合する。"""

    def numel(m: nn.Module) -> int:
        return sum(p.numel() for p in m.parameters())

    total_params = numel(model)
    routing_buffers = sum(
        m.e_score_correction_bias.numel() for m in model.modules() if isinstance(m, MoERouter)
    )
    emb = model.embed_tokens.weight.numel()
    lm_w = getattr(model.lm_head, "weight", None)
    tied = lm_w is not None and lm_w is model.embed_tokens.weight
    mtp = numel(model.mtp) if model.mtp is not None else 0
    lm_head_extra = 0 if tied else numel(model.lm_head)
    trunk = total_params - emb - mtp - lm_head_extra

    breakdown = {
        "attn_mixer": 0, "ssm_mixer": 0, "block_norms": 0,
        "router_weight": 0, "routed_experts_total": 0, "shared_experts": 0,
        "lora_base_ffn": 0, "lora_adapters": 0, "dense_ffn": 0,
        "final_norm": numel(model.norm),
        "mtp": mtp,
    }
    active_trunk = 0
    seen_expert_ids: Set[int] = set()
    for layer in model.layers:
        mp = numel(layer.mixer)
        if layer.layer_type == "attn":
            breakdown["attn_mixer"] += mp
        else:
            breakdown["ssm_mixer"] += mp
        n1, n2 = numel(layer.norm1), numel(layer.norm2)
        breakdown["block_norms"] += n1 + n2
        moe = layer.moe
        if isinstance(moe, SwiGLU):
            # v9: Dense SwiGLU FFN (ffn_arch='dense')。router も routed expert もない。
            df = numel(moe)
            breakdown["dense_ffn"] = breakdown.get("dense_ffn", 0) + df
            active_trunk += mp + n1 + n2 + df
            continue
        if isinstance(moe, SplitDimMoE):
            rw = sum(numel(r) for r in moe.routers)
        else:
            rw = numel(moe.router)
        breakdown["router_weight"] += rw
        sh = numel(moe.shared_experts)
        breakdown["shared_experts"] += sh
        if isinstance(moe, LoRAMoE):
            base = numel(moe.base_ffn)
            breakdown["lora_base_ffn"] += base
            ad = moe.lora_A.numel() + moe.lora_B.numel()
            if id(moe.lora_A) not in seen_expert_ids:
                seen_expert_ids.add(id(moe.lora_A))
                breakdown["lora_adapters"] += ad
            lora_rank = int(cfg.moe_micro_lora_rank) if isinstance(moe, MicroLoRAMoE) else int(cfg.lora_rank)
            active_trunk += (mp + n1 + n2 + rw + sh + base
                             + cfg.top_k * 2 * cfg.d_model * lora_rank)
            continue
        if isinstance(moe, SplitDimMoE):
            e_sizes = []
            total_e = 0
            for ex in moe.experts:
                sz = ex.gate_up.numel() + ex.down.numel()
                e_sizes.append(sz)
                if id(ex.gate_up) not in seen_expert_ids:
                    seen_expert_ids.add(id(ex.gate_up))
                    total_e += sz
            breakdown["routed_experts_total"] += total_e
            per_expert_head = e_sizes[0] // max(1, cfg.n_routed_experts)
            active_trunk += mp + n1 + n2 + rw + sh + moe.n_heads * cfg.top_k * per_expert_head
            continue
        # DeepSeekMoE: packed gate_up は 1 expert プール = 1 つの共有テンソル。
        # 同じテンソルを bank 共有で複数層が参照するので、初出のプールだけ total に計上する。
        e_sizes = [numel(e) for e in moe.experts]
        pool_key = id(moe.experts.gate_up)
        if pool_key not in seen_expert_ids:
            seen_expert_ids.add(pool_key)
            breakdown["routed_experts_total"] += sum(e_sizes)
        # active: mixer + norms + router + shared + top_k routed (毎層計算する)
        active_trunk += mp + n1 + n2 + rw + sh + sum(e_sizes[: cfg.top_k])

    active = emb + active_trunk + breakdown["final_norm"] + mtp + routing_buffers
    design = count_kouun_parameters(cfg)

    return {
        "total_parameters": total_params,
        "routing_bias_buffers": routing_buffers,
        "total_including_buffers": total_params + routing_buffers,
        "active_parameters": active,
        "embedding": emb,
        "trunk": trunk,
        "mtp": mtp,
        "tied": tied,
        "design_total": design["total"],
        "design_active": design["active"],
        "matches_design_total": (total_params + routing_buffers) == design["total"],
        "matches_design_active": active == design["active"],
        "design": design,
        "breakdown": breakdown,
    }


def print_parameter_summary(summary: Dict[str, object]) -> None:
    def m(x: int) -> str:
        return f"{x:,} ({x / 1e6:.2f}M)"

    print("=== パラメータ集計 ===")
    print(f"  総パラメータ (model.parameters())      : {m(summary['total_parameters'])}")
    print(f"  routing bias buffers (FP32, 勾配なし)  : {m(summary['routing_bias_buffers'])}")
    print(f"  総パラメータ (buffers 込み・設計式一致) : {m(summary['total_including_buffers'])}")
    print(f"  active パラメータ (1 トークンあたり)     : {m(summary['active_parameters'])}")
    print(f"  embedding (weight tying, LM head 共有) : {m(summary['embedding'])}")
    print(f"  trunk (embedding・MTP 除く)            : {m(summary['trunk'])}")
    print(f"  MTP head (1 段・全部 active)           : {m(summary['mtp'])}")
    b = summary["breakdown"]
    print("  --- 内訳 ---")
    for k in ("attn_mixer", "ssm_mixer", "block_norms", "router_weight",
              "routed_experts_total", "shared_experts", "lora_base_ffn", "lora_adapters",
              "dense_ffn", "final_norm", "mtp"):
        if b.get(k):
            print(f"    {k:22s}: {m(b[k])}")
    print(f"  設計式 total 一致: {summary['matches_design_total']} / "
          f"active 一致: {summary['matches_design_active']} / tied: {summary['tied']}")
