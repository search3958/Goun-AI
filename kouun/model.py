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
from .config import KouunConfig
from .moe import DeepSeekMoE, MoERouter


class KouunLayerCache:
    """1 層分のデコードキャッシュ入れ物。"""

    __slots__ = ("layer_type", "cache")

    def __init__(self, layer_type: str):
        self.layer_type = layer_type
        if layer_type == "attn":
            self.cache = AttentionCache()
        else:
            self.cache = Mamba2Cache()


class KouunCache:
    """推論デコード用の状態キャッシュ (Attention KV + Mamba-2 conv/SSM 状態)。

    ``model.forward_with_cache(input_ids, cache)`` と一緒に使う。
    キャッシュは 1 回の生成呼び出しごとに新規作成する。
    """

    def __init__(self, model: "KouunLLM"):
        self.layers = [KouunLayerCache(layer.layer_type) for layer in model.layers]
        self.seen = 0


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
            self.mixer = KouunMamba2(cfg)
        elif self.layer_type == "attn":
            self.mixer = KouunAttention(cfg)
        else:
            raise ValueError(f"unknown layer type: {self.layer_type}")
        self.norm2 = RMSNorm(cfg.d_model, cfg.eps)
        self.moe = DeepSeekMoE(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mixer(self.norm1(x))
        x = x + self.moe(self.norm2(x))
        return x

    def forward_with_cache(self, x: torch.Tensor, layer_cache: "KouunLayerCache",
                           past_len: int) -> torch.Tensor:
        """状態キャッシュ付き forward (推論専用)。"""
        if self.layer_type == "attn":
            x = x + self.mixer.forward_with_cache(self.norm1(x), layer_cache.cache, past_len)
        else:
            x = x + self.mixer.forward_with_cache(self.norm1(x), layer_cache.cache)
        x = x + self.moe(self.norm2(x))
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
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

    def forward(self, hidden_states: torch.Tensor, next_token_embeds: torch.Tensor) -> torch.Tensor:
        h = torch.cat([self.enorm(hidden_states), self.hnorm(next_token_embeds)], dim=-1)
        h = self.eh_proj(h)
        h = self.block(h)
        return self.shared_head_norm(h)


class KouunLLM(nn.Module):
    """孤雲LLM 本体 (config 駆動・全規模共通クラス)。"""

    def __init__(self, cfg: KouunConfig):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList([KouunBlock(cfg, i) for i in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model, cfg.eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.mtp = MTPHead(cfg) if cfg.mtp_stages >= 1 else None

        self.post_init()
        self.tie_weights()

    # ------------------------------------------------------------------ tying
    def tie_weights(self) -> bool:
        if not self.cfg.tie_word_embeddings:
            return False
        self.lm_head.weight = self.embed_tokens.weight
        return self.lm_head.weight is self.embed_tokens.weight

    # ------------------------------------------------------------------ init
    @torch.no_grad()
    def post_init(self) -> None:
        std = self.cfg.initializer_range
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding, MoERouter)):
                nn.init.normal_(m.weight, mean=0.0, std=std)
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
    def forward(self, input_ids: torch.Tensor, grad_checkpoint: bool = False,
                checkpoint_layers: Optional[Set[int]] = None):
        """input_ids: [B, T] long → (logits [B,T,V], mtp_logits [B,T,V] or None)"""
        if input_ids.dim() != 2:
            raise ValueError("input_ids must be [batch, seq]")
        B, T = input_ids.shape
        tok_emb = self.embed_tokens(input_ids)         # [B,T,D]
        x = tok_emb
        for i, layer in enumerate(self.layers):
            if grad_checkpoint and (checkpoint_layers is None or i in checkpoint_layers):
                x = checkpoint(lambda inp, _layer=layer: _layer(inp), x, use_reentrant=False)
            else:
                x = layer(x)
        h = self.norm(x)                               # final RMSNorm (FP32)
        lm_weight = self.lm_head.weight                # tied to embed_tokens.weight
        logits = F.linear(h, lm_weight)

        mtp_logits = None
        if self.mtp is not None:
            # MTP 入力: 位置 t の隠れ状態 h_t と Emb(token_{t+1})。最後の位置は次トークンが無いので最終トークンで埋める
            next_emb = torch.cat([tok_emb[:, 1:], tok_emb[:, -1:]], dim=1)
            if grad_checkpoint:
                mtp_h = checkpoint(self.mtp, h, next_emb, use_reentrant=False)
            else:
                mtp_h = self.mtp(h, next_emb)
            mtp_logits = F.linear(mtp_h, lm_weight)
        return logits, mtp_logits

    # ------------------------------------------------------- cached decode
    def forward_with_cache(self, input_ids: torch.Tensor, cache: KouunCache) -> torch.Tensor:
        """キャッシュ付き forward (推論専用・MTP は計算しない)。戻り値: logits [B,T,V]。

        prefill (T>=1, 初回) でも decode (T=1, キャッシュあり) でも同じ API で呼べる。
        生或する logits は ``forward()`` の主ロジットと等価 (MTP ヘッド分だけ省略)。
        """
        if input_ids.dim() != 2:
            raise ValueError("input_ids must be [batch, seq]")
        past_len = cache.seen
        x = self.embed_tokens(input_ids)
        for layer, layer_cache in zip(self.layers, cache.layers):
            x = layer.forward_with_cache(x, layer_cache, past_len)
        h = self.norm(x)
        logits = F.linear(h, self.lm_head.weight)
        cache.seen += input_ids.shape[1]
        return logits

    # --------------------------------------------------------------- helpers
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def moe_modules(self) -> List[DeepSeekMoE]:
        return [m for m in self.modules() if isinstance(m, DeepSeekMoE)]

    def update_router_bias(self, update_rate: Optional[float] = None, sync_dist: bool = False) -> int:
        """全層 MoE の aux-loss-free bias を更新 (backward 後に呼ぶ)。"""
        n = 0
        for m in self.moe_modules():
            if m.update_router_bias(update_rate, sync_dist=sync_dist) is not None:
                n += 1
        return n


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
    router = cfg.n_routed_experts * d + cfg.n_routed_experts   # weight + e_score_correction_bias
    moe_total = router + cfg.n_shared_experts * expert + cfg.n_routed_experts * expert
    moe_active = router + cfg.n_shared_experts * expert + cfg.top_k * expert
    norm_layer = 2 * d

    n_attn = cfg.n_attn_layers
    n_ssm = cfg.n_ssm_layers
    trunk_total = n_attn * attn + n_ssm * ssm + cfg.n_layers * (moe_total + norm_layer) + d
    trunk_active = n_attn * attn + n_ssm * ssm + cfg.n_layers * (moe_active + norm_layer) + d

    mtp_total = 0
    if cfg.mtp_stages >= 1:
        mtp_proj = 2 * d * d + 2 * d          # eh_proj (2d→d) + enorm + hnorm
        mtp_ffn = 3 * d * int(cfg.mtp_ff)     # dense SwiGLU FFN
        mtp_total = mtp_proj + attn + mtp_ffn + 2 * d + d  # attn ブロック + norms + shared_head_norm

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
        "routing_bias_buffers": cfg.n_layers * cfg.n_routed_experts,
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
    tied = model.lm_head.weight is model.embed_tokens.weight
    mtp = numel(model.mtp) if model.mtp is not None else 0
    lm_head_extra = 0 if tied else numel(model.lm_head)
    trunk = total_params - emb - mtp - lm_head_extra

    breakdown = {
        "attn_mixer": 0, "ssm_mixer": 0, "block_norms": 0,
        "router_weight": 0, "routed_experts_total": 0, "shared_experts": 0,
        "final_norm": numel(model.norm),
        "mtp": mtp,
    }
    active_trunk = 0
    for layer in model.layers:
        mp = numel(layer.mixer)
        if layer.layer_type == "attn":
            breakdown["attn_mixer"] += mp
        else:
            breakdown["ssm_mixer"] += mp
        n1, n2 = numel(layer.norm1), numel(layer.norm2)
        breakdown["block_norms"] += n1 + n2
        rw = numel(layer.moe.router)
        breakdown["router_weight"] += rw
        e_sizes = [numel(e) for e in layer.moe.experts]
        breakdown["routed_experts_total"] += sum(e_sizes)
        sh = numel(layer.moe.shared_experts)
        breakdown["shared_experts"] += sh
        # active: mixer + norms + router + shared + top_k routed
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
              "routed_experts_total", "shared_experts", "final_norm", "mtp"):
        print(f"    {k:22s}: {m(b[k])}")
    print(f"  設計式 total 一致: {summary['matches_design_total']} / "
          f"active 一致: {summary['matches_design_active']} / tied: {summary['tied']}")
