"""孤雲LLM v6 — MLX / Metal 推論バックエンド (Apple Silicon 向け)。

MLX (``pip install mlx``, macOS Apple Silicon のみ) が無い環境でも import 自体は成功し、
``MLX_AVAILABLE == False`` になります。``scripts/chat_mlx.py`` はこれを確認して
明確な導入手順を表示して終了します。

注意 (正直な未検証事項):
  - このモジュールは Linux sandbox では **実機 MLX での数値検証・速度計測が未実施** です。
    構文・変換ロジック (scripts/export_mlx.py) ・ガードは検証済みですが、M2 Pro 実機での
    tok/s (目標 3,000+ tok/s) は未計測です。
  - 実装は正しさ優先の参照実装: SSM は 1 トークンずつキャッシュ付き再帰で進めるため、
    長いプロンプトの prefill は遅い可能性があります (次段階でチャンク SSD 化・
    mx.compile・Metal カーネル化で高速化する想定)。
  - 対応: DeepSeekMoE (sparse / capacity)・GQA Attention (RoPE/QK-Norm/sink)・
    Mamba-2 純 PyTorch 相当の SSM・RMSNorm・weight tying。
    MTP ヘッドは推論 (通常デコード) では使わないので読み込みません。
    LoRA-MoE / micro-lora / split-dim / dynamic-topk / momentum / mhc2 / engram などは未対応
    (未対応 config は明示的なエラーを出します)。
"""
from __future__ import annotations

import json
import math
import os
from typing import Dict, List, Optional, Tuple

try:  # MLX は macOS (Apple Silicon) のみ。Linux では ImportError になる。
    import mlx.core as mx  # type: ignore

    MLX_AVAILABLE = True
except Exception:  # noqa: BLE001
    mx = None  # type: ignore
    MLX_AVAILABLE = False


MLX_INSTALL_HELP = """MLX が見つかりません。
MLX は Apple Silicon (macOS) 専用です。M2 Pro などの Mac 上で次を実行してください:

  pip install mlx

その後、変換と対話:
  python scripts/export_mlx.py --bundle outputs/kouun-0.1b --out outputs/kouun-0.1b-mlx --quantize int4
  python scripts/chat_mlx.py --bundle outputs/kouun-0.1b-mlx --prompt "日本の首都は？"

Linux / Windows では MLX は動作しないため、scripts/chat.py (PyTorch) を使ってください。
"""


def mlx_available() -> bool:
    return bool(MLX_AVAILABLE)


def _require_mlx() -> None:
    if not MLX_AVAILABLE:
        raise RuntimeError(MLX_INSTALL_HELP)


# ---------------------------------------------------------------------------
# 小さな MLX 演算ヘルパー
# ---------------------------------------------------------------------------
def _rmsnorm(x, weight, eps: float):
    xf = x.astype(mx.float32)
    rms = mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps)
    y = xf * (rms * weight.astype(mx.float32))
    return y.astype(x.dtype)


def _rotary_tables(head_dim: int, theta: float, length: int, dtype):
    inv_freq = 1.0 / (theta ** (mx.arange(0, head_dim, 2, dtype=mx.float32) / float(head_dim)))
    t = mx.arange(length, dtype=mx.float32)
    freqs = mx.outer(t, inv_freq)
    cos = mx.concatenate([mx.cos(freqs), mx.cos(freqs)], axis=-1).astype(dtype)
    sin = mx.concatenate([mx.sin(freqs), mx.sin(freqs)], axis=-1).astype(dtype)
    return cos, sin


def _apply_rope(x, cos, sin):
    # x: [T, H, D] / cos,sin: [T, 1, D]
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    rot = mx.concatenate([-x2, x1], axis=-1)
    return x * cos + rot * sin


class MLXKouun:
    """重み dict (mx.array) を使った関数的な推論実装。"""

    def __init__(self, cfg: Dict, weights: Dict[str, "mx.array"], quantized: Optional[Dict] = None):
        _require_mlx()
        self.cfg = dict(cfg)
        self.w = weights
        self.qmeta = quantized or {}
        c = self.cfg
        self.n_layers = int(c["n_layers"])
        self.d_model = int(c["d_model"])
        self.n_q = int(c["n_q_heads"])
        self.n_kv = int(c["n_kv_heads"])
        self.hd = int(c["head_dim"])
        self.eps = float(c.get("eps", 1e-6))
        self.layer_types = [c["layer_pattern"][i % len(c["layer_pattern"])] for i in range(self.n_layers)]
        # SSM パラメータ
        self.expand = int(c.get("expand", 2))
        self.d_inner = self.expand * self.d_model
        self.ssm_headdim = int(c.get("ssm_headdim", 64))
        self.ssm_nheads = self.d_inner // self.ssm_headdim
        self.d_state = int(c.get("d_state", 128))
        self.d_conv = int(c.get("d_conv", 4))
        self.ngroups = int(c.get("ngroups", 1))
        # MoE
        self.n_routed = int(c["n_routed_experts"])
        self.top_k = int(c["top_k"])
        self.n_groups = int(c["n_expert_groups"])
        self.top_k_groups = int(c["top_k_groups"])
        self.group_size = self.n_routed // self.n_groups
        self.routed_scaling = float(c.get("routed_scaling_factor", 1.0))
        self.norm_topk_prob = bool(c.get("norm_topk_prob", True))
        self.expert_ff = int(c["expert_ff"])
        self.max_seq_len = int(c.get("max_seq_len", 4096))
        self.bos_id = int(c.get("bos_token_id", 0))
        self.eos_id = int(c.get("eos_token_id", 1))
        self._cos_cache: Dict[int, Tuple] = {}

        self._validate_supported()

    def _validate_supported(self) -> None:
        c = self.cfg
        if c.get("moe_mode", "sparse") not in ("sparse", "capacity"):
            raise NotImplementedError("MLX バックエンドは moe_mode sparse / capacity のみ対応です")
        if c.get("moe_router", "softmax") != "softmax":
            raise NotImplementedError("MLX バックエンドは softmax router のみ対応です")
        for flag in ("moe_micro_lora", "moe_dynamic_topk", "use_engram", "use_titans_lite",
                     "compute_controller"):
            if c.get(flag):
                raise NotImplementedError(f"MLX バックエンドは {flag} に未対応です")
        if int(c.get("moe_split_heads", 0) or 0) >= 2 or int(c.get("moe_shared_bank_size", 0) or 0) > 1:
            raise NotImplementedError("MLX バックエンドは split-head / shared-bank MoE に未対応です")
        if float(c.get("moe_router_momentum", 0.0) or 0.0) > 0.0:
            raise NotImplementedError("MLX バックエンドは momentum router に未対応です")
        if c.get("residual_mode", "std") != "std":
            raise NotImplementedError("MLX バックエンドは residual_mode=std のみ対応です")
        if c.get("ssm_mode", "mamba2") != "mamba2":
            raise NotImplementedError("MLX バックエンドは ssm_mode=mamba2 のみ対応です")
        if c.get("head_mode", "full") != "full":
            raise NotImplementedError("MLX バックエンドは head_mode=full のみ対応です")

    # ------------------------------------------------------------------ linear
    def _linear(self, x, key: str):
        """x [..., in] @ W^T。量子化キー (key + .scales あり) なら quantized_matmul。"""
        w = self.w.get(key)
        if w is None:
            raise KeyError(f"weight が見つかりません: {key}")
        scales = self.w.get(key.replace(".weight", ".scales"))
        biases = self.w.get(key.replace(".weight", ".biases"))
        if scales is not None and biases is not None:
            qm = self.qmeta.get(key, {})
            gs = int(qm.get("group_size", 64))
            bits = int(qm.get("bits", 4))
            # w は mx.quantize の packed uint32 [out, in*bits/32]
            y = mx.quantized_matmul(x, w, scales, biases, transpose=True,
                                    group_size=gs, bits=bits)
            return y
        return mx.matmul(x, w.T)

    # --------------------------------------------------------------- attention
    def _attn_forward(self, x, layer_idx: int, cache: Optional[dict]):
        """x: [T, D]。cache があれば KV を追記して返す。"""
        p = f"layers.{layer_idx}.mixer."
        T = x.shape[0]
        q = self._linear(x, p + "q_proj.weight")
        k = self._linear(x, p + "k_proj.weight")
        v = self._linear(x, p + "v_proj.weight")
        q = mx.reshape(q, (T, self.n_q, self.hd))
        k = mx.reshape(k, (T, self.n_kv, self.hd))
        v = mx.reshape(v, (T, self.n_kv, self.hd))
        if self.cfg.get("qk_norm", True):
            q = _rmsnorm(q, self.w[p + "q_norm.weight"], self.eps)
            k = _rmsnorm(k, self.w[p + "k_norm.weight"], self.eps)
        past = 0 if cache is None or cache.get("k") is None else int(cache["k"].shape[0])
        cos, sin = self._rope(int(past) + T)
        cos = cos[past:past + T]
        sin = sin[past:past + T]
        q = _apply_rope(q, mx.expand_dims(cos, 1), mx.expand_dims(sin, 1))
        k = _apply_rope(k, mx.expand_dims(cos, 1), mx.expand_dims(sin, 1))
        if cache is not None:
            if cache.get("k") is not None:
                k = mx.concatenate([cache["k"], k], axis=0)
                v = mx.concatenate([cache["v"], v], axis=0)
            cache["k"] = k
            cache["v"] = v
        S = k.shape[0]
        rep = self.n_q // self.n_kv
        if rep > 1:
            k_full = mx.repeat(k, rep, axis=1)   # [S, Hq, D]
            v_full = mx.repeat(v, rep, axis=1)
        else:
            k_full, v_full = k, v
        # [Hq, T, D] x [Hq, D, S] -> [Hq, T, S]
        qh = mx.swapaxes(q, 0, 1)
        kh = mx.swapaxes(k_full, 0, 1)
        vh = mx.swapaxes(v_full, 0, 1)
        scale = 1.0 / math.sqrt(self.hd)
        scores = mx.matmul(qh, mx.swapaxes(kh, -1, -2)) * scale   # [Hq, T, S]
        # causal mask: query i (absolute past+i) は key j <= past+i のみ参照可
        qi = mx.arange(past, past + T)[:, None]
        kj = mx.arange(0, S)[None, :]
        mask = mx.where(kj <= qi, 0.0, -1e9)
        scores = scores + mx.expand_dims(mask, 0)
        # attention sink: 学習可能ロジットを 1 列追加 (value=0 の仮想トークン)
        sink = mx.expand_dims(mx.expand_dims(self.w[p + "sink_logits"].astype(mx.float32), -1), -1)
        sink = mx.broadcast_to(sink, (self.n_q, T, 1))
        scores = mx.concatenate([scores, sink], axis=-1)          # [Hq, T, S+1]
        probs = mx.softmax(scores.astype(mx.float32), axis=-1)
        probs = probs[..., :S]                                    # sink の寄与は value=0
        out = mx.matmul(probs.astype(vh.dtype), vh)               # [Hq, T, D]
        out = mx.swapaxes(out, 0, 1).reshape(T, self.n_q * self.hd)
        return self._linear(out, p + "o_proj.weight")

    def _rope(self, length: int):
        key = length
        entry = self._cos_cache.get(key)
        if entry is None:
            dtype = self.w["embed_tokens.weight"].dtype
            entry = _rotary_tables(self.hd, float(self.cfg.get("rope_theta", 10000.0)), length, dtype)
            self._cos_cache[key] = entry
        return entry

    # ------------------------------------------------------------------- SSM
    def _ssm_step(self, x, layer_idx: int, cache: dict):
        """x: [1, D] の 1 トークンずつをキャッシュ付き再帰で処理 (正しさ優先の参照実装)。"""
        p = f"layers.{layer_idx}.mixer."
        D = self.d_model
        d_inner = self.d_inner
        H, P, Ns, G = self.ssm_nheads, self.ssm_headdim, self.d_state, self.ngroups
        rep = H // G
        d_in_proj = 2 * d_inner + 2 * G * Ns + H
        conv_dim = d_inner + 2 * G * Ns
        proj = self._linear(x, p + "in_proj.weight")           # [1, d_in_proj]
        z = proj[:, :d_inner]
        xBC_raw = proj[:, d_inner:d_inner + conv_dim]          # [1, conv_dim]
        dt = proj[:, d_inner + conv_dim:d_in_proj]             # [1, H]
        # depthwise conv1d (kernel d_conv, causal)
        conv_state = cache.get("conv_state")
        if conv_state is None:
            conv_state = mx.zeros((self.d_conv - 1, conv_dim), dtype=xBC_raw.dtype)
        conv_in = mx.concatenate([conv_state, xBC_raw], axis=0)  # [d_conv-1+1, C]
        w_conv = self.w[p + "conv1d.weight"].reshape(conv_dim, self.d_conv)  # [C, K]
        b_conv = self.w[p + "conv1d.bias"]                                 # [C]
        # 各出力チャネル c: sum_k conv_in[k, c] * w_conv[c, k]
        conv_out = mx.sum(conv_in * w_conv, axis=1) + b_conv if conv_in.shape[0] == self.d_conv else None
        if conv_out is None:
            # 念のため一般長 (d_conv) に合わせて末尾を切り出す
            conv_in = conv_in[-self.d_conv:, :]
            conv_out = mx.sum(conv_in * w_conv, axis=1) + b_conv
        cache["conv_state"] = conv_in[1:, :] if self.d_conv > 1 else conv_in
        xBC = mx.silu(conv_out)                                # [C]
        xs = xBC[:d_inner]
        Bm = xBC[d_inner:d_inner + G * Ns].reshape(G, Ns)
        Cm = xBC[d_inner + G * Ns:].reshape(G, Ns)
        dtf = mx.logaddexp(0.0, dt.astype(mx.float32) + self.w[p + "dt_bias"].astype(mx.float32))  # softplus [1,H]
        A = -mx.exp(self.w[p + "A_log"].astype(mx.float32))     # [H]
        Dv = self.w[p + "D"].astype(mx.float32)                 # [H]
        xh = xs.reshape(H, P).astype(mx.float32)                # [H,P]
        h_prev = cache.get("ssm_state")
        if h_prev is None:
            h_prev = mx.zeros((H, P, Ns), dtype=mx.float32)
        dt1 = dtf[0]                                            # [H]
        # group ごとに [rep, P, Ns]
        h_g = h_prev.reshape(G, rep, P, Ns)
        x_g = xh.reshape(G, rep, P)
        dt_g = dt1.reshape(G, rep)
        a = mx.exp(dt_g * A.reshape(G, rep))                    # [G, rep]
        B_g = Bm[:, None, :]                                    # [G,1,Ns]
        xb = mx.expand_dims(x_g, -1) * mx.expand_dims(B_g, 1)   # [G,rep,P,Ns]
        h = mx.expand_dims(mx.expand_dims(a, -1), -1) * h_g + dt_g.reshape(G, rep, 1, 1) * xb
        h = h.reshape(H, P, Ns)
        cache["ssm_state"] = h
        C_g = Cm.reshape(G, 1, Ns)                              # [G,1,Ns]
        y = mx.sum(h.reshape(G, rep, P, Ns) * C_g[:, None, :], axis=-1).reshape(H, P)
        y = y + Dv.reshape(H, 1) * xh                           # [H,P]
        y = y.reshape(1, d_inner)
        # gated RMSNorm: norm(y) * silu(z)
        norm_w = self.w[p + "norm.weight"].astype(mx.float32)
        yf = y.astype(mx.float32)
        rms = mx.rsqrt(mx.mean(yf * yf, axis=-1, keepdims=True) + self.eps)
        y = yf * rms * norm_w * mx.silu(z.astype(mx.float32))
        return self._linear(y.astype(x.dtype), p + "out_proj.weight")

    # ------------------------------------------------------------------ MoE
    def _moe_forward(self, x, layer_idx: int):
        p = f"layers.{layer_idx}.moe."
        N = x.shape[0]
        # shared expert
        sw = p + "shared_experts."
        sh_h = mx.silu(self._linear(x, sw + "gate_proj.weight")) * self._linear(x, sw + "up_proj.weight")
        out = self._linear(sh_h, sw + "down_proj.weight")
        # router (FP32 sigmoid + group-limited top-k + aux-loss-free bias)
        rw = self.w[p + "router.weight"].astype(mx.float32)
        xf = x.astype(mx.float32)
        scores = mx.sigmoid(mx.matmul(xf, rw.T))                 # [N, E]
        bias = self.w.get(p + "router.e_score_correction_bias")
        sfc = scores + (bias.astype(mx.float32) if bias is not None else 0.0)
        g = sfc.reshape(N, self.n_groups, self.group_size)
        # 各グループ上位 2 の和
        gs_sorted = mx.sort(g, axis=-1)
        group_scores = gs_sorted[..., -1] + gs_sorted[..., -2] if self.group_size >= 2 else gs_sorted[..., -1]
        g_ord = mx.argsort(-group_scores, axis=-1)[:, :self.top_k_groups]   # [N, Kg]
        N_ar = mx.arange(N)[:, None]
        mask = mx.zeros((N, self.n_groups), dtype=mx.bool_)
        # グループマスクを scatter で作る
        for j in range(self.top_k_groups):
            idx = g_ord[:, j]
            mask = mask | (mx.arange(self.n_groups)[None, :] == idx[:, None])
        expert_mask = mx.repeat(mx.expand_dims(mask, -1), self.group_size, axis=-1).reshape(N, self.n_routed)
        masked = mx.where(expert_mask, sfc, -1e9)
        topk_idx = mx.argsort(-masked, axis=-1)[:, :self.top_k]             # [N, k]
        topk_w = mx.take_along_axis(scores, topk_idx, axis=-1)
        if self.top_k > 1 and self.norm_topk_prob:
            topk_w = topk_w / (mx.sum(topk_w, axis=-1, keepdims=True) + 1e-20)
        topk_w = topk_w * self.routed_scaling
        # 各 expert をループして寄与を足す (参照実装; 高速版はバッチ bmm)
        gate_up = self.w[p + "experts.gate_up"]                   # [E, D, 2F]
        down = self.w[p + "experts.down"]                         # [E, F, D]
        routed = mx.zeros((N, self.d_model), dtype=x.dtype)
        idx_list = topk_idx.tolist()
        for n_i in range(N):
            for j in range(self.top_k):
                e = int(idx_list[n_i][j])
                w_e = topk_w[n_i, j]
                h = mx.matmul(mx.expand_dims(x[n_i], 0), gate_up[e])        # [1, 2F]
                hg = h[:, :self.expert_ff]
                hu = h[:, self.expert_ff:]
                y_e = mx.matmul(mx.silu(hg) * hu, down[e])                   # [1, D]
                routed = routed + y_e * w_e
        return out + routed

    # --------------------------------------------------------------- forward
    def _init_cache(self) -> List[dict]:
        return [{} for _ in range(self.n_layers)]

    def step(self, token_ids: List[int], cache: List[dict]):
        """token_ids (1 個以上) を 1 トークンずつ処理し、最後のトークンの logits [V] を返す。"""
        logits = None
        for tid in token_ids:
            ids = mx.array([[int(tid)]])
            x = self._embed(ids)                                  # [1, D]
            for i in range(self.n_layers):
                lc = cache[i]
                h = _rmsnorm(x, self.w[f"layers.{i}.norm1.weight"], self.eps)
                if self.layer_types[i] == "attn":
                    if lc.get("attn") is None:
                        lc["attn"] = {"k": None, "v": None}
                    y = self._attn_forward(h, i, lc["attn"])
                else:
                    y = self._ssm_step(h, i, lc)
                x = x + y
                h2 = _rmsnorm(x, self.w[f"layers.{i}.norm2.weight"], self.eps)
                x = x + self._moe_forward(h2, i)
            h_final = _rmsnorm(x, self.w["norm.weight"], self.eps)
            logits = self._project(h_final)[0]
        return logits

    def _embed(self, ids):
        w = self.w["embed_tokens.weight"]
        return w[ids[0]][None, :] if len(ids.shape) == 2 else w[ids]

    def _project(self, h):
        w = self.w["embed_tokens.weight"]
        return mx.matmul(h.astype(w.dtype), w.T)

    def generate(self, prompt_ids: List[int], max_new_tokens: int = 64,
                 temperature: float = 0.0, seed: Optional[int] = None) -> List[int]:
        """greedy / temperature サンプリング。戻り値: 生成トークン ID 列。"""
        _require_mlx()
        cache = self._init_cache()
        ids = [self.bos_id] + list(prompt_ids)
        out: List[int] = []
        logits = self.step(ids, cache)
        rng = None
        if seed is not None:
            mx.random.seed(int(seed))
        while len(out) < max_new_tokens:
            if temperature is None or temperature <= 0:
                nxt = int(mx.argmax(logits).item())
            else:
                probs = mx.softmax(logits.astype(mx.float32) / float(temperature), axis=-1)
                nxt = int(mx.random.categorical(mx.log(probs.clip(1e-9))).item())
            if nxt == self.eos_id:
                break
            out.append(nxt)
            logits = self.step([nxt], cache)
            mx.eval(logits)
        return out


def load_mlx_bundle(bundle_dir: str):
    """export_mlx.py で作った MLX バンドルを読み込み (cfg, weights, quant_meta) を返す。"""
    _require_mlx()
    with open(os.path.join(bundle_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    qmeta: Dict = {}
    meta_path = os.path.join(bundle_dir, "mlx_metadata.json")
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            m = json.load(f)
        qmeta = m.get("quantized", {}) or {}
    wpath = os.path.join(bundle_dir, "model.safetensors")
    if not os.path.exists(wpath):
        wpath = os.path.join(bundle_dir, "weights.safetensors")
    weights = mx.load(wpath)
    mx.eval(weights)
    return cfg, weights, qmeta
