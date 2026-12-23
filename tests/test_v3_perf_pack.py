"""v3 大型ボトルネック解体パックのテスト。

- MoE: batched padded dispatch / decode fast path / eval overflow fallback / LoRA-MoE の等価性
- Mamba-2 SSD: ngroups>1 のグループ broadcast、return_state、cached prefill
- Attention: GQA(enable_gqa) + sink の素朴参照との一致、RoPE キャッシュ
- RMSNorm / AdaptiveLMHead.mean_nll / Newton-Schulz(3D) の数値一致
- 学習 forward+backward がホスト同期 (.item()/.tolist()/.cpu() 等) ゼロであること
- DDP (gloo 2 プロセス): find_unused_parameters=False + static_graph=True で未使用 expert があっても
  クラッシュせず、単一プロセス参照と勾配・更新後重みが一致すること
"""
from __future__ import annotations

import math
import os
import sys
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from kouun.components import (  # noqa: E402
    AttentionCache,
    KouunAttention,
    KouunMamba2,
    Mamba2Cache,
    RMSNorm,
    RotaryEmbedding,
    ssd_chunked,
    ssd_sequential_reference,
)
from kouun.config import KouunConfig  # noqa: E402
from kouun.head import AdaptiveLMHead  # noqa: E402
from kouun.model import KouunLLM  # noqa: E402
from kouun.moe import DeepSeekMoE, LoRAMoE  # noqa: E402
from kouun.optim import zeropower_via_newtonschulz5  # noqa: E402
from tests._common import make_tiny_config, make_tiny_model  # noqa: E402


class _HostCallCounter:
    """Counts Python-level host reads of tensors (potential device syncs)."""

    NAMES = ("item", "tolist", "cpu", "__float__", "__bool__", "__int__")

    def __init__(self):
        self.counts = defaultdict(int)
        self._orig = {}

    def __enter__(self):
        for n in self.NAMES:
            orig = getattr(torch.Tensor, n)
            self._orig[n] = orig
            counts = self.counts

            def make(nm, fn):
                def w(self, *a, **k):
                    counts[nm] += 1
                    return fn(self, *a, **k)
                return w
            setattr(torch.Tensor, n, make(n, orig))
        return self

    def __exit__(self, *exc):
        for n, fn in self._orig.items():
            setattr(torch.Tensor, n, fn)
        return False

    @property
    def total(self):
        return int(sum(self.counts.values()))


def reference_sparse_moe(moe, x: torch.Tensor, capacity=None):
    """v2 の expert ループ実装 (参照)。"""
    B, T, D = x.shape
    N = B * T
    flat = x.reshape(N, D)
    topk_idx, topk_weight = moe.router(flat)
    out = moe.shared_experts(flat)
    dtype = out.dtype
    for e in range(moe.n_routed):
        token_idx, slot_idx = (topk_idx == e).nonzero(as_tuple=True)
        if token_idx.numel() == 0:
            continue
        weights = topk_weight[token_idx, slot_idx].to(dtype)
        if capacity is not None and token_idx.numel() > capacity:
            keep = weights.float().topk(capacity, dim=0).indices
            token_idx = token_idx[keep]
            weights = weights[keep]
        y = moe.experts[e](flat[token_idx])
        out = out.index_add(0, token_idx, (y * weights.unsqueeze(-1)).to(dtype))
    return out.reshape(B, T, D)


class MoEFastPathTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)
        self.cfg = make_tiny_config(vocab_size=256, capacity_factor=1.25)
        self.moe = DeepSeekMoE(self.cfg).eval()

    def test_decode_fast_path_matches_exact(self):
        moe = self.moe
        for T, B in ((1, 1), (1, 3), (2, 2)):
            x = torch.randn(B, T, 64, generator=torch.Generator().manual_seed(T * 10 + B))
            with torch.no_grad():
                got = moe._dispatch_decode(x.reshape(-1, 64), moe.shared_experts(x.reshape(-1, 64)),
                                           *moe.router(x.reshape(-1, 64)))
                ref = reference_sparse_moe(moe, x, capacity=None).reshape(-1, 64)
            self.assertLess((got - ref).abs().max().item(), 1e-6, f"decode mismatch T={T} B={B}")

    def test_eval_padded_path_with_forced_overflow_matches_exact(self):
        moe = self.moe
        x = torch.randn(2, 24, 64, generator=torch.Generator().manual_seed(5))
        with torch.no_grad():
            ref = moe(x)
            flat = x.reshape(-1, 64)
            idx, w = moe.router(flat)
            out = moe.shared_experts(flat)
            old_cap = moe.EVAL_CAP_FACTOR
            try:
                moe.EVAL_CAP_FACTOR = 0.2   # 必ず溢れさせて overflow フォールバックを通す
                got_ov = moe._dispatch_eval(flat, out, idx, w)
                moe.EVAL_CAP_FACTOR = 1.5
                got_fast = moe._dispatch_eval(flat, out, idx, w)
            finally:
                moe.EVAL_CAP_FACTOR = old_cap
        self.assertLess((got_ov - ref.reshape(-1, 64)).abs().max().item(), 1e-6)
        self.assertLess((got_fast - ref.reshape(-1, 64)).abs().max().item(), 1e-6)

    def test_train_padded_matches_reference_with_drop(self):
        moe = self.moe
        moe.train()
        x = torch.randn(2, 20, 64, generator=torch.Generator().manual_seed(6))
        cap = int(math.ceil(moe.capacity_factor * x.shape[0] * x.shape[1] * moe.top_k / moe.n_routed))
        with torch.no_grad():
            got = moe(x)
            ref = reference_sparse_moe(moe, x, capacity=cap)
        self.assertLess((got - ref).abs().max().item(), 1e-6)

    def test_train_padded_gives_every_expert_a_grad(self):
        """アクセラレータ用 batched padded 経路: 選ばれない expert も 0 勾配 (None でない) を受け取る。"""
        moe = self.moe
        moe.train()
        # ルーターを偏らせ、expert 0,1 にだけトークンを集中させる
        with torch.no_grad():
            moe.router.weight.zero_()
            moe.router.e_score_correction_bias.copy_(torch.tensor(
                [10., 10., -10., -10., -10., -10., -10., -10., -10., -10., -10., -10.]))
        x = torch.randn(2, 12, 64, requires_grad=True)
        flat = x.reshape(-1, 64)
        idx, w = moe.router(flat)
        out = moe.shared_experts(flat)
        y = moe._dispatch_padded(flat, out, idx, w, moe._capacity_for(flat.shape[0]))
        y.float().pow(2).mean().backward()
        grads = {n: p.grad for n, p in moe.experts.named_parameters()}
        self.assertTrue(all(g is not None for g in grads.values()))
        e0 = moe.experts[0].gate_proj.weight.grad
        e11 = moe.experts[11].gate_proj.weight.grad
        self.assertGreater(float(e0.abs().max()), 0.0)
        self.assertEqual(float(e11.abs().max()), 0.0)   # 選ばれない expert は 0 勾配 (None ではない)

    def test_counts_are_device_side_and_match_bincount(self):
        idx = torch.tensor([[0, 3], [3, 3], [7, 0]])
        c = self.moe.router._counts_from_topk(idx)
        ref = torch.bincount(idx.reshape(-1), minlength=self.moe.n_routed).to(torch.float32)
        self.assertEqual(c.device, idx.device)
        self.assertTrue(torch.equal(c, ref))

    def test_batched_router_bias_update_matches_per_module(self):
        m_a, _ = make_tiny_model(seed=41, vocab_size=256)
        m_b, _ = make_tiny_model(seed=41, vocab_size=256)
        ids = torch.randint(4, 250, (2, 10))
        for m in (m_a, m_b):
            m.train()
            logits, mtp = m(ids)
            (logits.float().pow(2).mean() + mtp.float().pow(2).mean()).backward()
        n = m_a.update_router_bias(update_rate=1e-2, sync_dist=False)
        self.assertEqual(n, 4)
        for mod in m_b.moe_modules():
            mod.update_router_bias(update_rate=1e-2, sync_dist=False)
        for a, b in zip(m_a.moe_modules(), m_b.moe_modules()):
            self.assertTrue(torch.equal(a.router.e_score_correction_bias, b.router.e_score_correction_bias))
            self.assertIsNone(a.last_topk_idx)


class LoRAFastPathTest(unittest.TestCase):
    def test_lora_eval_and_train_match_reference_loop(self):
        torch.manual_seed(33)
        cfg = make_tiny_config(vocab_size=256, moe_mode="lora", n_lora_experts=16, lora_rank=4,
                               capacity_factor=100.0)
        moe = LoRAMoE(cfg).eval()
        x = torch.randn(2, 14, 64, generator=torch.Generator().manual_seed(7))

        def ref_forward(m, inp):
            B, T, D = inp.shape
            flat = inp.reshape(B * T, D)
            idx, w = m.router(flat)
            out = m.shared_experts(flat) + m.base_ffn(flat)
            for n in range(flat.shape[0]):
                for j in range(m.top_k):
                    e = int(idx[n, j])
                    out = out.index_add(0, torch.tensor([n]),
                                        ((flat[n:n + 1] @ m.lora_A[e]) @ m.lora_B[e]) * w[n, j])
            return out.reshape(B, T, D)

        with torch.no_grad():
            got = moe(x)
            ref = ref_forward(moe, x)
        self.assertLess((got - ref).abs().max().item(), 1e-6)
        # N=1 decode (assignment gather path) と forced overflow (eval fallback)
        with torch.no_grad():
            x1 = x[:, :1]
            self.assertLess((moe(x1).reshape(-1, 64) - ref_forward(moe, x1).reshape(-1, 64)).abs().max().item(), 1e-6)
            flat = x.reshape(-1, 64)
            idx, w = moe.router(flat)
            base = moe.shared_experts(flat) + moe.base_ffn(flat)
            old = moe.EVAL_CAP_FACTOR
            try:
                moe.EVAL_CAP_FACTOR = 0.2
                ov = moe._lora_eval(flat, base, idx, w)
            finally:
                moe.EVAL_CAP_FACTOR = old
            self.assertLess((ov - ref.reshape(-1, 64)).abs().max().item(), 1e-6)
        # train path == no-drop reference when capacity is large
        moe.train()
        xt = x.clone().requires_grad_(True)
        yt = moe(xt)
        yt.float().pow(2).mean().backward()
        self.assertIsNotNone(moe.lora_A.grad)
        self.assertGreater(float(moe.lora_A.grad.abs().max()), 0.0)
        self.assertIsNotNone(moe.lora_B.grad)


class SSDMamba2FastPathTest(unittest.TestCase):
    def test_ssd_ngroups2_matches_sequential_reference(self):
        g = torch.Generator().manual_seed(11)
        B, T, H, P, G, N = 2, 40, 4, 8, 2, 6
        x = torch.randn(B, T, H, P, generator=g)
        dt = F.softplus(torch.randn(B, T, H, generator=g))
        Bm = torch.randn(B, T, G, N, generator=g)
        Cm = torch.randn(B, T, G, N, generator=g)
        A = -torch.exp(torch.randn(H, generator=g))
        D = torch.randn(H, generator=g)
        ref = ssd_sequential_reference(x, dt, Bm, Cm, A, D, ngroups=G)
        got = ssd_chunked(x, dt, Bm, Cm, A, D, chunk_size=16, ngroups=G)
        self.assertLess((got - ref).abs().max().item(), 1e-4)

    def test_return_state_matches_sequential_final_state(self):
        g = torch.Generator().manual_seed(12)
        B, T, H, P, G, N = 2, 37, 2, 8, 2, 8
        x = torch.randn(B, T, H, P, generator=g)
        dt = F.softplus(torch.randn(B, T, H, generator=g))
        Bm = torch.randn(B, T, G, N, generator=g)
        Cm = torch.randn(B, T, G, N, generator=g)
        A = -torch.exp(torch.randn(H, generator=g))
        D = torch.randn(H, generator=g)
        y, h = ssd_chunked(x, dt, Bm, Cm, A, D, chunk_size=8, ngroups=G, return_state=True)
        hh = x.new_zeros(B, H, P, N)
        Bx = Bm.repeat_interleave(H // G, dim=2)
        for t in range(T):
            a = torch.exp(dt[:, t, :] * A.view(1, H)).view(B, H, 1, 1)
            hh = a * hh + dt[:, t, :].view(B, H, 1, 1) * x[:, t].unsqueeze(-1) * Bx[:, t].unsqueeze(2)
        self.assertLess((h - hh).abs().max().item(), 1e-4)

    def test_mamba2_ngroups2_cached_matches_full(self):
        torch.manual_seed(13)
        cfg = make_tiny_config(vocab_size=128, ngroups=2)
        m = KouunMamba2(cfg).eval()
        x = torch.randn(2, 20, 64, generator=torch.Generator().manual_seed(14))
        with torch.no_grad():
            full = m(x)
            c = Mamba2Cache()
            outs = [m.forward_with_cache(x[:, :7], c)]
            for t in range(7, 20):
                outs.append(m.forward_with_cache(x[:, t:t + 1], c))
            cat = torch.cat(outs, dim=1)
        self.assertLess((full - cat).abs().max().item(), 1e-4)


class AttentionFastPathTest(unittest.TestCase):
    def test_attention_matches_naive_reference_with_sink(self):
        torch.manual_seed(15)
        cfg = make_tiny_config(vocab_size=128).with_overrides(d_model=128, n_q_heads=4, n_kv_heads=2, head_dim=32)
        attn = KouunAttention(cfg).eval()
        x = torch.randn(2, 10, 128, generator=torch.Generator().manual_seed(16))
        with torch.no_grad():
            got = attn(x)
            B, T, _ = x.shape
            q = attn.q_proj(x).view(B, T, attn.n_q_heads, attn.head_dim).transpose(1, 2)
            k = attn.k_proj(x).view(B, T, attn.n_kv_heads, attn.head_dim).transpose(1, 2).repeat_interleave(attn.n_rep, dim=1)
            v = attn.v_proj(x).view(B, T, attn.n_kv_heads, attn.head_dim).transpose(1, 2).repeat_interleave(attn.n_rep, dim=1)
            q = attn.q_norm(q)
            k = attn.k_norm(k)
            cos, sin = attn.rotary.cos_sin(T, x.device, dtype=torch.float32)
            q = attn.rotary.apply(q, cos, sin)
            k = attn.rotary.apply(k, cos, sin)
            scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(attn.head_dim)
            mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(mask, float("-inf"))
            sink = attn.sink_logits.view(1, attn.n_q_heads, 1, 1).expand(B, attn.n_q_heads, T, 1)
            probs = torch.softmax(torch.cat([scores, sink], dim=-1), dim=-1)
            ref = torch.matmul(probs[..., :T], v)
            ref = attn.o_proj(ref.transpose(1, 2).reshape(B, T, -1))
        self.assertLess((got - ref).abs().max().item(), 1e-5)

    def test_cached_with_gqa_matches_forward(self):
        torch.manual_seed(17)
        cfg = make_tiny_config(vocab_size=128).with_overrides(d_model=128, n_q_heads=4, n_kv_heads=2, head_dim=32)
        attn = KouunAttention(cfg).eval()
        x = torch.randn(2, 14, 128, generator=torch.Generator().manual_seed(18))
        with torch.no_grad():
            full = attn(x)
            c = AttentionCache()
            outs = [attn.forward_with_cache(x[:, :6], c, 0)]
            for t in range(6, 14):
                outs.append(attn.forward_with_cache(x[:, t:t + 1], c, t))
            cat = torch.cat(outs, dim=1)
        self.assertLess((full - cat).abs().max().item(), 1e-4)

    def test_rotary_cache_matches_fresh_and_offsets(self):
        rot = RotaryEmbedding(32, 10000.0)
        cos, sin = rot.cos_sin(20, torch.device("cpu"))
        t = torch.arange(20, dtype=torch.float32)
        freqs = torch.outer(t, rot.inv_freq)
        ref_cos = torch.cat([freqs.cos(), freqs.cos()], dim=-1)
        self.assertTrue(torch.equal(cos, ref_cos))
        # オフセット指定 + 表の拡張後も同じ値
        _ = rot.cos_sin(300, torch.device("cpu"))
        c2, s2 = rot.cos_sin(5, torch.device("cpu"), offset=7)
        self.assertTrue(torch.equal(c2, ref_cos[7:12]))
        self.assertTrue(torch.equal(s2, torch.cat([freqs.sin(), freqs.sin()], -1)[7:12]))
        # 大きい dtype (bf16) 表も作られる
        cb, sb = rot.cos_sin(64, torch.device("cpu"), offset=0, dtype=torch.bfloat16)
        self.assertEqual(cb.dtype, torch.bfloat16)


class ComponentParityTest(unittest.TestCase):
    def test_rmsnorm_matches_reference(self):
        torch.manual_seed(19)
        rn = RMSNorm(64, 1e-6)
        with torch.no_grad():
            rn.weight.copy_(torch.randn(64))
        x = torch.randn(2, 5, 64)
        y = rn(x)
        xf = x.float()
        ref = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)) * rn.weight
        self.assertLess((y - ref).abs().max().item(), 1e-6)

    def test_adaptive_head_fast_paths_match_reference(self):
        torch.manual_seed(21)
        head = AdaptiveLMHead(256, 32, core_size=64, cluster_size=16)
        h = torch.randn(2, 12, 32, generator=torch.Generator().manual_seed(22))
        labels = torch.randint(0, 256, (2, 12), generator=torch.Generator().manual_seed(23))
        labels[0, :3] = -100
        # 参照: 全語彙 logits を愚直に作って階層 softmax の NLL
        with torch.no_grad():
            core = F.linear(h.reshape(-1, 32), head.core_weight).float()
            cluster = F.linear(h.reshape(-1, 32), head.cluster_weight).float()
            tail = F.linear(h.reshape(-1, 32), head.tail_weight).float()   # [N, M*K]
            logZ = torch.logsumexp(torch.cat([core, cluster], -1), -1)
            y = labels.reshape(-1)
            nlls = []
            for i in range(y.shape[0]):
                t = int(y[i])
                if t < 0:
                    continue
                if t < 64:
                    nlls.append(logZ[i] - core[i, t])
                else:
                    rel = t - 64
                    cid = rel // 16
                    if rel >= head.tail_size:
                        continue
                    tl = tail[i, cid * 16:(cid + 1) * 16]
                    lse = torch.logsumexp(tl, 0)
                    nlls.append(logZ[i] - cluster[i, cid] + lse - tl[rel % 16])
            ref_nll = torch.stack(nlls).mean()
        nll = head.mean_nll(h, labels, chunk_size=5)
        self.assertLess(abs(float(nll.detach()) - float(ref_nll)), 1e-4)
        nll.backward()
        self.assertIsNotNone(head.tail_weight.grad)
        self.assertGreater(float(head.tail_weight.grad.abs().max()), 0.0)

    def test_newton_schulz_3d_matches_per_matrix_2d(self):
        torch.manual_seed(25)
        G3 = torch.randn(4, 33, 17)
        out3 = zeropower_via_newtonschulz5(G3.clone(), steps=5)
        for i in range(4):
            ref = zeropower_via_newtonschulz5(G3[i].clone(), steps=5)
            self.assertLess((out3[i] - ref).abs().max().item(), 1e-4)
        # 直交化方向に寄せている (5 ステップ近似なので特異値は 1 近傍に集まる)
        sv = torch.linalg.svdvals(out3[0])
        self.assertGreater(float(sv.min()), 0.5)
        self.assertLess(float(sv.max()), 1.3)


class NoHostSyncTest(unittest.TestCase):
    def test_train_forward_backward_host_reads_are_only_cpu_counts(self):
        """CPU 学習経路: ホスト読み出しは層ごとの counts.tolist() (CPU テンソルなので同期ではない) のみ。

        アクセラレータ用の batched padded / gather decode 経路はゼロ読み出し (次テスト)。
        """
        model, cfg = make_tiny_model(seed=51, vocab_size=256)
        model.train()
        ids = torch.randint(4, 250, (2, 12))
        from scripts.train import compute_kouun_loss_hidden_tensors, compute_kouun_loss_tensors
        for hidden_path in (False, True):
            model.zero_grad(set_to_none=True)
            with _HostCallCounter() as ctr:
                if hidden_path:
                    h, mtp_h = model(ids, output_hidden_states=True)
                    loss, _ = compute_kouun_loss_hidden_tensors(
                        h, mtp_h, model.lm_head, ids, 0.2, chunk_size=8, z_loss=1e-4)
                else:
                    logits, mtp = model(ids)
                    loss, _ = compute_kouun_loss_tensors(logits, mtp, ids, 0.2, z_loss=1e-4)
                loss.backward()
            # 各層の _dispatch_exact が counts.tolist() を 1 回だけ呼ぶ (4 層 = 4 回)。
            # .item() / .cpu() / float() / bool() は一切なし。
            self.assertEqual(ctr.counts.get("tolist", 0), len(model.layers), dict(ctr.counts))
            self.assertEqual(set(ctr.counts.keys()) - {"tolist"}, set(), dict(ctr.counts))

    def test_accelerator_dispatch_paths_have_zero_host_reads(self):
        """GPU で使う batched padded / gather-bmm decode 経路はホスト読み出しゼロ。"""
        model, cfg = make_tiny_model(seed=52, vocab_size=256)
        model.train()
        moe = model.layers[0].moe
        x = torch.randn(2, 12, cfg.d_model)
        flat = x.reshape(-1, cfg.d_model)
        with torch.no_grad():
            idx, w = moe.router(flat)
        # padded (train) fwd+bwd
        xin = flat.clone().requires_grad_(True)
        with _HostCallCounter() as ctr:
            out = moe.shared_experts(xin)
            out = moe._dispatch_padded(xin, out, idx, w, moe._capacity_for(flat.shape[0]))
            out.float().pow(2).mean().backward()
        self.assertEqual(ctr.total, 0, f"padded path host reads: {dict(ctr.counts)}")
        # decode gather-bmm (accelerator branch forced on CPU)
        xin2 = flat.clone().requires_grad_(True)
        with _HostCallCounter() as ctr:
            out = moe.shared_experts(xin2)
            out = moe._dispatch_decode(xin2, out, idx, w, use_cpu_path=False)
            out.float().pow(2).mean().backward()
        self.assertEqual(ctr.total, 0, f"decode accel path host reads: {dict(ctr.counts)}")
        # loss ユーティリティ (chunked CE + z-loss, adaptive head 含む)
        from scripts.train import compute_kouun_loss_hidden_tensors
        m2, _ = make_tiny_model(seed=53, vocab_size=256, head_mode="adaptive",
                                adaptive_core_size=64, adaptive_cluster_size=32)
        m2.train()
        ids = torch.randint(4, 250, (2, 12))
        m2.zero_grad(set_to_none=True)
        with _HostCallCounter() as ctr:
            h, mtp_h = m2(ids, output_hidden_states=True)
            loss, _ = compute_kouun_loss_hidden_tensors(h, mtp_h, m2.lm_head, ids, 0.2, chunk_size=8, z_loss=1e-4)
            loss.backward()
        # forward の MoE は CPU 経路 (counts.tolist が 4 回) のみ
        self.assertEqual(set(ctr.counts.keys()) - {"tolist"}, set(), dict(ctr.counts))

    def test_train_loop_logs_floats_and_runs(self):
        from scripts import train as train_mod
        from tests._common import build_tiny_tokenizer
        import contextlib
        import io
        import json
        with tempfile.TemporaryDirectory() as td:
            tok = build_tiny_tokenizer(vocab_size=160, save_path=os.path.join(td, "tokenizer.json"))
            data = os.path.join(td, "c.txt")
            with open(data, "w", encoding="utf-8") as f:
                f.write("こんにちは。日本の首都は東京です。\n" * 400)
            out = os.path.join(td, "out")
            argv = ["--preset", "0.05b", "--tiny-model", "--device", "cpu", "--vocab-size", "auto",
                    "--tokenizer", os.path.join(td, "tokenizer.json"), "--data", data, "--out", out,
                    "--steps", "3", "--seq-len", "24", "--micro-batch", "2", "--grad-accum", "1",
                    "--save-every", "0", "--eval-every", "0", "--eval-batch", "1", "--log-every", "2",
                    "--gpu-sampler", "off", "--no-cache"]
            with contextlib.redirect_stdout(io.StringIO()):
                train_mod.main(argv)
            with open(os.path.join(out, "training_log.json"), encoding="utf-8") as f:
                log = json.load(f)
            self.assertEqual(len(log["rows"]), 3)
            for row in log["rows"]:
                for k in ("loss", "lm_loss", "mtp_loss", "z_loss", "grad_norm", "router_bias_min",
                          "router_bias_max", "router_load_max_ratio"):
                    self.assertIsInstance(row[k], (int, float), f"{k} not float: {type(row[k])}")
                self.assertTrue(math.isfinite(row["loss"]))
            self.assertFalse(log["rows"][-1].get("skipped", False))
            self.assertEqual(log["rows"][-1]["step"], 2)


def _ddp_worker(rank, world_size, init_file, cfg_dict, ids_list, out_file):
    import torch
    import torch.distributed as dist
    from kouun.config import KouunConfig
    from kouun.model import KouunLLM
    from scripts.train import build_optimizer, compute_kouun_loss_tensors

    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size)
    try:
        cfg = KouunConfig.from_dict(cfg_dict)
        torch.manual_seed(123)
        model = KouunLLM(cfg)
        with torch.no_grad():
            for layer in model.layers:
                moe = layer.moe
                moe.router.weight.zero_()
                moe.router.e_score_correction_bias.copy_(torch.tensor(
                    [10., 10., -10., -10., -10., -10., -10., -10., -10., -10., -10., -10.]))
        model.train()
        ddp = torch.nn.parallel.DistributedDataParallel(
            model, find_unused_parameters=False, static_graph=True, gradient_as_bucket_view=True)
        opt = build_optimizer(model, lr=1e-2, weight_decay=0.0, optimizer="adamw")
        ids_all = torch.tensor(ids_list, dtype=torch.long)
        for _step in range(2):
            opt.zero_grad(set_to_none=True)
            ids = ids_all[rank]
            logits, mtp = ddp(ids)
            loss, _ = compute_kouun_loss_tensors(logits, mtp, ids, 0.2, z_loss=0.0)
            loss.backward()
            missing = [n for n, p in model.named_parameters() if p.grad is None]
            assert not missing, f"rank {rank} params without grad: {missing[:5]}"
            opt.step()
        if rank == 0:
            torch.save({k: v.detach().clone() for k, v in model.state_dict().items()}, out_file)
    finally:
        dist.destroy_process_group()


class DDPStaticGraphTest(unittest.TestCase):
    def test_ddp_find_unused_false_static_graph_matches_single_process(self):
        import torch.multiprocessing as mp
        cfg = make_tiny_config(vocab_size=256)
        g = torch.Generator().manual_seed(77)
        ids_list = [torch.randint(4, 250, (2, 10), generator=g).tolist() for _ in range(2)]
        with tempfile.TemporaryDirectory() as td:
            init_file = os.path.join(td, "init")
            out_file = os.path.join(td, "state.pt")
            mp.spawn(_ddp_worker, args=(2, init_file, cfg.to_dict(), ids_list, out_file), nprocs=2, join=True)
            ddp_state = torch.load(out_file, weights_only=True)
        # 単一プロセスの参照: 2 rank 分の入力をまとめて平均 loss → 勾配は DDP の average と一致
        from scripts.train import build_optimizer, compute_kouun_loss_tensors
        torch.manual_seed(123)
        ref = KouunLLM(cfg)
        with torch.no_grad():
            for layer in ref.layers:
                moe = layer.moe
                moe.router.weight.zero_()
                moe.router.e_score_correction_bias.copy_(torch.tensor(
                    [10., 10., -10., -10., -10., -10., -10., -10., -10., -10., -10., -10.]))
        ref.train()
        opt = build_optimizer(ref, lr=1e-2, weight_decay=0.0, optimizer="adamw")
        ids = torch.tensor(ids_list, dtype=torch.long)   # [2 ranks, B, T]
        for _step in range(2):
            opt.zero_grad(set_to_none=True)
            # DDP は rank ごとの勾配を平均する。各 rank バッチで 0.5×loss を逆伝播して平均参照を作る
            # (学習時 capacity ドロップはバッチ構成に依存するので、バッチごとに forward する必要がある)
            for r in range(2):
                logits, mtp = ref(ids[r])
                loss, _ = compute_kouun_loss_tensors(logits, mtp, ids[r], 0.2, z_loss=0.0)
                (loss * 0.5).backward()
            opt.step()
        max_diff = 0.0
        for k, v in ref.state_dict().items():
            max_diff = max(max_diff, (v.detach() - ddp_state[k]).abs().max().item())
        self.assertLess(max_diff, 1e-5, f"DDP (find_unused=False, static_graph=True) vs reference max diff={max_diff}")


if __name__ == "__main__":
    unittest.main()
