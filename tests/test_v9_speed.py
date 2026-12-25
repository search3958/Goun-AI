"""孤雲LLM v9 (極限高速化パック) のテスト。

対象:
  1. 0.1b_turbo プリセット (全 12 層 Attention + Dense SwiGLU ff576, パラメータ集計一致, forward/backward)
  2. 既存 0.1b プリセットの完全互換 (SSM 9 + Attn 3 + MoE)
  3. --fast-arch turbo / --ffn-arch dense / --dense-ff / --attn-window の上書き (apply_v9_arch_overrides)
  4. Dense SwiGLU FFN 層 (moe_modules 空 / update_router_bias 0)
  5. Attention sliding window (1 層モデルで窓外トークンに不変 / full causal は従来通り)
  6. MoE dispatch の compile 安全化 (_padded_buffers 静的 scatter / _device_bincount / padded==exact)
  7. torch.compile fullgraph (graph break 0) — dense turbo / MoE attention / ベースライン
  8. DifficultyBlockSampler の update_every まとめ更新 (update_every=1 と同一結果 / mixer flush)
  9. FP16/BF16 CE (ce_fp16) の数値一致 + 勾配
 10. MTP CE skip (半周期化 / 重みしきい値) — MTP パラメータがグラフに残り、loss は lm_loss のみ
 11. build_sft_token_weights のパターンキャッシュ (同一結果 / テンソル使い回し)
 12. train.py パーサ既定値・--compile 選択肢・ddp bucket 100MB 既定
 13. kaggle_train_t4x2.sh の 0.1b_turbo プリセット (dry-run)
 14. scripts/bench_v9.py の py_compile
"""
from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import numpy as np  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from tests._common import make_tiny_config, make_tiny_model  # noqa: E402


def run(cmd, cwd=None, env=None):
    e = dict(os.environ)
    if env:
        e.update(env)
    return subprocess.run([str(c) for c in cmd], cwd=cwd, env=e, capture_output=True, text=True)


# ---------------------------------------------------------------------------
# 1) 0.1b_turbo プリセット / 2) 既存 0.1b 互換
# ---------------------------------------------------------------------------
class TurboPresetTests(unittest.TestCase):
    def test_preset_definition(self):
        from kouun.config import KouunConfig
        cfg = KouunConfig.from_preset("0.1b_turbo")
        self.assertEqual(cfg.n_layers, 12)
        self.assertEqual(cfg.n_attn_layers, 12)
        self.assertEqual(cfg.n_ssm_layers, 0)
        self.assertEqual(cfg.layer_pattern, ("attn",))
        self.assertEqual(cfg.ffn_arch, "dense")
        self.assertEqual(cfg.dense_ff, 576)
        self.assertEqual(cfg.dense_ff_dim, 576)
        self.assertEqual(cfg.d_model, 512)
        self.assertEqual(cfg.n_q_heads, 8)
        self.assertEqual(cfg.n_kv_heads, 2)
        # 既存 0.1b は完全互換 (SSM 9 + Attn 3 + MoE)
        base = KouunConfig.from_preset("0.1b")
        self.assertEqual(base.n_ssm_layers, 9)
        self.assertEqual(base.n_attn_layers, 3)
        self.assertEqual(base.ffn_arch, "moe")
        self.assertEqual(base.dense_ff, 0)
        self.assertEqual(base.attn_window, 0)
        self.assertEqual(base.to_dict()["layer_pattern"], ["ssm", "ssm", "ssm", "attn"])

    def test_turbo_param_counts_match_design(self):
        from kouun.config import KouunConfig
        from kouun.model import KouunLLM, summarize_parameters
        cfg = KouunConfig.from_preset("0.1b_turbo").with_overrides(vocab_size=16384)
        torch.manual_seed(0)
        model = KouunLLM(cfg)
        s = summarize_parameters(model, cfg)
        self.assertTrue(s["matches_design_total"])
        self.assertTrue(s["matches_design_active"])
        self.assertEqual(s["breakdown"]["ssm_mixer"], 0)
        self.assertEqual(s["breakdown"]["routed_experts_total"], 0)
        self.assertEqual(s["breakdown"]["router_weight"], 0)
        self.assertGreater(s["breakdown"]["attn_mixer"], 0)
        self.assertGreater(s["breakdown"]["dense_ffn"], 0)
        # 総 28.95M / active 28.95M (dense は全パラメータが毎トークン active; ルーティング bias buffer なし)
        self.assertEqual(s["total_including_buffers"], 28_951_272)
        self.assertEqual(s["active_parameters"], 28_951_272)

    def test_base_01b_param_counts_unchanged(self):
        from kouun.config import KouunConfig
        from kouun.model import KouunLLM, summarize_parameters
        cfg = KouunConfig.from_preset("0.1b").with_overrides(vocab_size=16384)
        torch.manual_seed(0)
        s = summarize_parameters(KouunLLM(cfg), cfg)
        self.assertTrue(s["matches_design_total"])
        self.assertTrue(s["matches_design_active"])
        self.assertEqual(s["total_including_buffers"], 73_991_520)
        self.assertEqual(s["active_parameters"], 38_602_080)

    def test_turbo_tiny_forward_backward(self):
        model, cfg = make_tiny_model(seed=0, layer_pattern=("attn",), ffn_arch="dense", dense_ff=48)
        model.train()
        ids = torch.randint(4, 200, (2, 16))
        doc = torch.zeros(2, 16, dtype=torch.long)
        doc[:, 8:] = 1
        h, mtp_h = model(ids, output_hidden_states=True, doc_ids=doc)
        self.assertEqual(tuple(h.shape), (2, 16, cfg.d_model))
        self.assertEqual(tuple(mtp_h.shape), (2, 16, cfg.d_model))
        loss = h.float().pow(2).mean() + mtp_h.float().pow(2).mean() * 0.1
        loss.backward()
        missing = [n for n, p in model.named_parameters() if p.grad is None]
        self.assertEqual(missing, [])
        self.assertTrue(torch.isfinite(loss.detach()))

    def test_dense_ffn_block_has_no_moe(self):
        model, _ = make_tiny_model(seed=1, layer_pattern=("attn",), ffn_arch="dense", dense_ff=48)
        for layer in model.layers:
            self.assertTrue(layer.dense_ffn)
            self.assertIsInstance(layer.moe, torch.nn.Module)
            self.assertFalse(hasattr(layer.moe, "router"))
        self.assertEqual(model.moe_modules(), [])
        self.assertEqual(model.update_router_bias(1e-3, sync_dist=False), 0)

    def test_apply_v9_arch_overrides(self):
        from kouun.config import KouunConfig
        from scripts.train import apply_v9_arch_overrides
        base = KouunConfig.from_preset("0.1b")
        turbo = apply_v9_arch_overrides(base, fast_arch="turbo")
        self.assertEqual(turbo.layer_pattern, ("attn",))
        self.assertEqual(turbo.n_ssm_layers, 0)
        self.assertEqual(turbo.ffn_arch, "dense")
        self.assertEqual(turbo.dense_ff, 576)   # expert_ff(192) * (1 + top_k 2)
        self.assertEqual(turbo.n_layers, 12)
        # 個別上書き
        c = apply_v9_arch_overrides(base, ffn_arch="dense", dense_ff=384, attn_window=128)
        self.assertEqual(c.ffn_arch, "dense")
        self.assertEqual(c.dense_ff, 384)
        self.assertEqual(c.attn_window, 128)
        self.assertEqual(c.n_ssm_layers, 9)     # fast_arch なしなら層構成は不変
        # tiny 上書き後の config でも dense_ff は expert_ff*(1+top_k)
        tiny = base.with_overrides(d_model=64, n_q_heads=1, n_kv_heads=1, head_dim=64, expert_ff=16)
        tt = apply_v9_arch_overrides(tiny, fast_arch="turbo")
        self.assertEqual(tt.dense_ff, 48)
        # 不正値
        with self.assertRaises(ValueError):
            base.with_overrides(ffn_arch="bogus")
        with self.assertRaises(ValueError):
            base.with_overrides(attn_window=-1)


# ---------------------------------------------------------------------------
# 5) sliding window
# ---------------------------------------------------------------------------
class SlidingWindowTests(unittest.TestCase):
    def _one_layer_model(self, window):
        cfg = make_tiny_config(n_layers=1, layer_pattern=("attn",), ffn_arch="dense", dense_ff=32,
                               attn_window=window)
        from kouun.model import KouunLLM
        torch.manual_seed(0)
        m = KouunLLM(cfg)
        m.eval()
        return m

    def test_window_limits_context(self):
        m = self._one_layer_model(4)
        ids = torch.randint(4, 200, (1, 12))
        with torch.no_grad():
            h1, _ = m(ids, output_hidden_states=True)
            ids2 = ids.clone()
            ids2[:, :8] = torch.randint(4, 200, (1, 8))   # 窓外 (最後の位置から見て範囲外) を変更
            h2, _ = m(ids2, output_hidden_states=True)
        self.assertTrue(torch.allclose(h1[:, -1], h2[:, -1], atol=1e-6))
        with torch.no_grad():
            ids3 = ids.clone()
            ids3[:, 9] = (ids3[:, 9] + 1) % 190 + 4       # 窓内を変更 → 変わる
            h3, _ = m(ids3, output_hidden_states=True)
        self.assertFalse(torch.allclose(h1[:, -1], h3[:, -1], atol=1e-6))

    def test_full_causal_matches_window_zero(self):
        m0 = self._one_layer_model(0)
        ids = torch.randint(4, 200, (1, 10))
        with torch.no_grad():
            h0, _ = m0(ids, output_hidden_states=True)
            ids3 = ids.clone()
            ids3[:, 0] = (ids3[:, 0] + 7) % 190 + 4
            h3, _ = m0(ids3, output_hidden_states=True)
        # window=0 では先頭トークンの変更が最終位置に伝わる (full causal)
        self.assertFalse(torch.allclose(h0[:, -1], h3[:, -1], atol=1e-6))

    def test_window_forward_backward_runs(self):
        m = self._one_layer_model(4)
        m.train()
        ids = torch.randint(4, 200, (2, 10))
        doc = torch.zeros(2, 10, dtype=torch.long)
        doc[:, 5:] = 1
        h, _ = m(ids, output_hidden_states=True, doc_ids=doc)
        h.float().pow(2).mean().backward()
        # MTP は loss に入れていないので、本体 (非 MTP) のパラメータにだけ勾配が流れる
        self.assertTrue(all(p.grad is not None for n, p in m.named_parameters()
                            if not n.startswith("mtp.")))


# ---------------------------------------------------------------------------
# 6) MoE dispatch の compile 安全化
# ---------------------------------------------------------------------------
class MoEDispatchCompileSafeTests(unittest.TestCase):
    def test_device_bincount_matches_bincount(self):
        from kouun.moe import _device_bincount
        idx = torch.tensor([0, 1, 1, 3, 2, 1], dtype=torch.long)
        out = _device_bincount(idx, 5)
        self.assertEqual(out.tolist(), [1, 3, 1, 1, 0])

    def test_padded_buffers_static_scatter(self):
        from kouun.moe import _padded_buffers
        N, k, E, cap = 6, 2, 4, 2
        torch.manual_seed(0)
        # 各 expert に cap を超える割り当てを作る
        topk_idx = torch.tensor([[0, 0], [0, 0], [1, 2], [3, 3], [1, 2], [3, 1]], dtype=torch.long)
        topk_w = torch.rand(N, k)
        buf_tok, buf_w, keep, order, e_sorted, pos, flat_w, counts = _padded_buffers(
            torch.zeros(N, 1), topk_idx, topk_w, E, k, cap)
        self.assertEqual(tuple(buf_tok.shape), (E * cap,))
        self.assertEqual(tuple(buf_w.shape), (E * cap,))
        self.assertEqual(counts.tolist(), [4, 3, 2, 3])
        # 各 expert の上位 cap 件 (重み降順) だけが残る
        for e in range(E):
            sel = torch.nonzero(e_sorted == e, as_tuple=False).squeeze(-1)
            kept = sel[pos[sel] < cap]
            dropped = sel[pos[sel] >= cap]
            self.assertEqual(int(keep[kept].sum()), len(kept))
            self.assertEqual(len(dropped), int((counts[e] - cap).clamp(min=0)))
            for j in kept:
                slot = e * cap + int(pos[j])
                self.assertEqual(int(buf_tok[slot]), int(order[j] // k))
                self.assertAlmostEqual(float(buf_w[slot]), float(flat_w[order[j]]), places=6)
            # ドロップ行のトークン/重みはバッファに入らない
            kept_slots = {e * cap + int(pos[j]) for j in kept}
            for j in dropped:
                self.assertNotIn(e * cap + int(pos[j]), kept_slots)

    def test_dispatch_padded_matches_exact(self):
        from kouun.moe import DeepSeekMoE
        model, cfg = make_tiny_model(seed=2, moe_mode="sparse")
        moe = DeepSeekMoE(cfg)
        for p in moe.parameters():
            p.data.normal_(0, 0.05)
        moe.train()
        x = torch.randn(8, cfg.d_model)
        topk_idx, topk_w = moe.router(x)
        out_shared = moe.shared_experts(x)
        # capacity を大きくとれば (ドロップなし) exact と一致する
        out_p = moe._dispatch_padded(x, out_shared.clone(), topk_idx, topk_w, capacity=8)
        out_e = moe._dispatch_exact(x, out_shared.clone(), topk_idx, topk_w, capacity=None)
        self.assertTrue(torch.allclose(out_p, out_e, atol=1e-5))
        # 容量ドロップも exact と同じ
        out_p2 = moe._dispatch_padded(x, out_shared.clone(), topk_idx, topk_w, capacity=1)
        out_e2 = moe._dispatch_exact(x, out_shared.clone(), topk_idx, topk_w, capacity=1)
        self.assertTrue(torch.allclose(out_p2, out_e2, atol=1e-5))

    def test_sparse_training_dispatch_cpu_vs_compile_path_values(self):
        """CPU eager の exact 経路と、compile 時に選ばれる padded 経路で出力がほぼ同じ。"""
        from kouun.moe import DeepSeekMoE
        model, cfg = make_tiny_model(seed=3, moe_mode="sparse")
        moe = DeepSeekMoE(cfg)
        for p in moe.parameters():
            p.data.normal_(0, 0.05)
        moe.eval()
        x = torch.randn(8, cfg.d_model)
        with torch.no_grad():
            y_eval = moe(x.unsqueeze(0))         # eval は exact 経路 (CPU)
            moe.train()
            topk_idx, topk_w = moe.router(x)
            cap = 8                             # 十分大きい容量 → ドロップなし
            out_shared = moe.shared_experts(x)
            y_pad = moe._dispatch_padded(x, out_shared.clone(), topk_idx, topk_w, cap)
        self.assertEqual(tuple(y_eval.shape), (1, 8, cfg.d_model))
        self.assertTrue(torch.allclose(y_eval.reshape(8, -1), y_pad, atol=1e-5))


# ---------------------------------------------------------------------------
# 7) torch.compile fullgraph (graph break 0)
# ---------------------------------------------------------------------------
class CompileGraphBreakTests(unittest.TestCase):
    def _assert_fullgraph(self, **overrides):
        model, _ = make_tiny_model(seed=0, **overrides)
        model.train()
        ids = torch.randint(4, 200, (2, 16))
        doc = torch.zeros(2, 16, dtype=torch.long)
        doc[:, 8:] = 1

        def fn(ids, doc):
            h, mtp_h = model(ids, output_hidden_states=True, doc_ids=doc)
            loss = h.float().pow(2).mean()
            if mtp_h is not None:
                loss = loss + mtp_h.float().pow(2).mean() * 0.1
            return loss

        cfn = torch.compile(fn, backend="eager", fullgraph=True)
        loss = cfn(ids, doc)
        loss.backward()
        self.assertTrue(torch.isfinite(loss.detach()))
        self.assertTrue(all(p.grad is not None for p in model.parameters()))

    def test_fullgraph_dense_turbo(self):
        self._assert_fullgraph(layer_pattern=("attn",), ffn_arch="dense", dense_ff=48)

    def test_fullgraph_moe_capacity(self):
        self._assert_fullgraph(layer_pattern=("attn",), moe_mode="capacity")

    def test_fullgraph_moe_sparse(self):
        self._assert_fullgraph(layer_pattern=("attn",), moe_mode="sparse")

    def test_fullgraph_baseline_ssm_moe(self):
        self._assert_fullgraph()

    def test_fullgraph_sliding_window(self):
        self._assert_fullgraph(layer_pattern=("attn",), ffn_arch="dense", dense_ff=48, attn_window=8)

    def test_compiled_forward_keeps_moe_stats_for_router_bias(self):
        """compile 後も MoE の負荷統計が更新され、update_router_bias が動く (aux-free 分散維持)。"""
        model, _ = make_tiny_model(seed=0, layer_pattern=("attn",), moe_mode="sparse")
        model.train()
        ids = torch.randint(4, 200, (2, 16))

        def fn(ids):
            h, _ = model(ids, output_hidden_states=True)
            return h.float().pow(2).mean()

        loss = torch.compile(fn, backend="eager", fullgraph=True)(ids)
        loss.backward()
        moe = model.layers[0].moe
        self.assertIsNotNone(moe.last_topk_idx)
        self.assertIsNotNone(moe.last_load_counts)
        self.assertEqual(moe.last_load_counts.shape[0], moe.n_routed)
        self.assertGreater(model.update_router_bias(1e-3, sync_dist=False), 0)
        self.assertTrue(bool((moe.router.e_score_correction_bias != 0).any()))


# ---------------------------------------------------------------------------
# 8) DifficultyBlockSampler update_every
# ---------------------------------------------------------------------------
class DifficultyUpdateEveryTests(unittest.TestCase):
    def _sampler(self, update_every):
        import numpy as np
        from kouun.data import DifficultyBlockSampler
        flat = np.random.default_rng(0).integers(4, 100, 4000).astype(np.int32)
        return DifficultyBlockSampler(flat, seq_len=16, seed=7, device="cpu",
                                      repetition_aware=True, gamma=0.5, ema_decay=0.9,
                                      update_every=update_every)

    def test_deferred_matches_every_step(self):
        s1 = self._sampler(1)
        s4 = self._sampler(4)
        for step in range(4):
            ids1, _ = s1.sample(3, torch.device("cpu"))
            ids4, _ = s4.sample(3, torch.device("cpu"))
            self.assertTrue(torch.equal(ids1, ids4))
            losses = torch.tensor([1.0 + step, 2.0 + step, 3.0 + step])
            n1 = s1.update(losses)
            n4 = s4.update(losses)
            self.assertEqual(n1, 3)
            if step < 3:
                self.assertEqual(n4, 0)        # まだ flush されない
        self.assertEqual(n4, 12)               # 4 回目で 12 行まとめて flush
        np.testing.assert_allclose(s1._sum, s4._sum)
        np.testing.assert_allclose(s1._cnt, s4._cnt)
        np.testing.assert_array_equal(s1.obs_count, s4.obs_count)
        # 1 回だけ観測したブロックの EMA は完全一致 (複数回観測は逐次 EMA vs まとめ平均の差のみ)
        once = s1.obs_count == 1
        np.testing.assert_allclose(s1.loss_ema[once], s4.loss_ema[once])
        self.assertEqual(s4.flush(), 0)        # 残りは空

    def test_flush_on_partial_and_rows_argument(self):
        s = self._sampler(3)
        s.sample(2, torch.device("cpu"))
        self.assertEqual(s.update(torch.tensor([1.0, 2.0]), rows=s.last_rows), 0)
        n = s.flush()
        self.assertEqual(n, 2)
        self.assertAlmostEqual(float(s._sum.sum()), 3.0, places=6)

    def test_mixer_deferred_difficulty_and_flush(self):
        import numpy as np
        from kouun.mixer import AdaptiveMixer
        arrays = {
            "wiki_ja": np.random.default_rng(0).integers(4, 100, 2000).astype(np.int32),
            "oasst_ja": np.random.default_rng(1).integers(4, 100, 2000).astype(np.int32),
        }
        m1 = AdaptiveMixer(arrays, seq_len=16, seed=0, device="cpu", curriculum=True,
                           repetition_aware=True, difficulty_sampling=True,
                           difficulty_update_every=1)
        m4 = AdaptiveMixer(arrays, seq_len=16, seed=0, device="cpu", curriculum=True,
                           repetition_aware=True, difficulty_sampling=True,
                           difficulty_update_every=4)
        losses = torch.tensor([1.0, 2.0, 3.0, 4.0])
        for step in range(4):
            m1.sample(4, torch.device("cpu"))
            m4.sample(4, torch.device("cpu"))
            m1.update_difficulty(losses)
            n4 = m4.update_difficulty(losses)
            if step < 3:
                self.assertEqual(n4, 0)
        self.assertGreater(n4, 0)
        # 学習終了時の flush で残りソースのためた更新も反映される
        self.assertGreater(m4.flush_difficulty(), 0)
        for name in m1.names:
            np.testing.assert_allclose(m1.diff_samplers[name]._sum, m4.diff_samplers[name]._sum)
            np.testing.assert_allclose(m1.diff_samplers[name]._cnt, m4.diff_samplers[name]._cnt)
        self.assertEqual(m4.flush_difficulty(), 0)


# ---------------------------------------------------------------------------
# 9) FP16/BF16 CE
# ---------------------------------------------------------------------------
class CeFp16Tests(unittest.TestCase):
    def _setup(self):
        torch.manual_seed(0)
        h = torch.randn(64, 32)
        head = torch.nn.Linear(32, 200, bias=False)
        tgt = torch.randint(0, 200, (64,))
        w = torch.rand(64) + 0.1
        rm = torch.zeros(64, dtype=torch.bool)
        rm[::3] = True
        return h, head, tgt, w, rm

    def test_fp16_ce_matches_fp32(self):
        from kouun.losses import linear_ce_terms
        h, head, tgt, w, rm = self._setup()
        cases = [dict(), dict(loss_weights=w),
                 dict(loss_weights=w, repeat_mask=rm, unlikelihood_weight=0.05, selective_loss_alpha=0.2)]
        for kw in cases:
            l32, z32, n32, u32 = linear_ce_terms(h, head, tgt, chunk_size=16, z_loss=1e-4, **kw)
            h16 = h.to(torch.bfloat16)
            w16 = head.weight.detach().to(torch.bfloat16)
            l16, z16, n16, u16 = linear_ce_terms(h16, w16, tgt, chunk_size=16, z_loss=1e-4,
                                                 ce_fp16=True, **kw)
            self.assertLess(abs(float(l32) - float(l16)), 2e-2)
            self.assertLess(abs(float(u32) - float(u16)), 2e-3)
            self.assertEqual(int(n32), int(n16))

    def test_fp16_ce_gradients(self):
        from kouun.losses import linear_ce_terms
        h, head, tgt, w, _ = self._setup()
        h32 = h.clone().requires_grad_(True)
        l32, *_ = linear_ce_terms(h32, head, tgt, chunk_size=16, z_loss=1e-4, loss_weights=w)
        l32.backward()
        h16 = h.to(torch.float16).requires_grad_(True)
        w16 = head.weight.detach().to(torch.float16)
        l16, *_ = linear_ce_terms(h16, w16, tgt, chunk_size=16, z_loss=1e-4, loss_weights=w,
                                  ce_fp16=True)
        l16.backward()
        rel = float((h32.grad - h16.grad.float()).norm() / h32.grad.norm())
        self.assertLess(rel, 2e-2)
        self.assertTrue(torch.isfinite(h16.grad).all())

    def test_token_ce_out_with_fp16_same_shape(self):
        from kouun.losses import linear_ce_terms
        h, head, tgt, w, _ = self._setup()
        buf32, buf16 = [], []
        linear_ce_terms(h, head, tgt, chunk_size=16, loss_weights=w, token_ce_out=buf32)
        linear_ce_terms(h.to(torch.bfloat16), head.weight.detach().to(torch.bfloat16), tgt,
                        chunk_size=16, loss_weights=w, token_ce_out=buf16, ce_fp16=True)
        c32 = torch.cat(buf32)
        c16 = torch.cat(buf16)
        self.assertEqual(tuple(c32.shape), tuple(c16.shape))
        self.assertLess(float((c32 - c16.float()).abs().mean()), 2e-2)
        self.assertFalse(c32.requires_grad)


# ---------------------------------------------------------------------------
# 10) MTP CE skip
# ---------------------------------------------------------------------------
class MtpSkipTests(unittest.TestCase):
    def test_mtp_skip_keeps_graph_and_equals_lm_only(self):
        from scripts.train import compute_kouun_loss_hidden_tensors
        model, cfg = make_tiny_model(seed=0, layer_pattern=("attn",), ffn_arch="dense", dense_ff=48)
        model.train()
        ids = torch.randint(4, 200, (2, 16))
        h, mtp_h = model(ids, output_hidden_states=True)
        labels = ids.clone()
        labels[:, 0] = -100
        loss, met = compute_kouun_loss_hidden_tensors(h, mtp_h, model.lm_head, labels, 0.3,
                                                      chunk_size=8, z_loss=1e-4, mtp_skip=True)
        self.assertAlmostEqual(float(loss.detach()), float(met["lm_loss"].detach()), places=5)
        self.assertEqual(float(met["mtp_loss"]), 0.0)
        loss.backward()
        mtp_params = list(model.mtp.parameters())
        self.assertTrue(mtp_params)
        # MTP パラメータはゼロ勾配でグラフに残る (DDP の未使用パラメータを作らない)
        for p in mtp_params:
            self.assertIsNotNone(p.grad)
            self.assertEqual(float(p.grad.abs().sum()), 0.0)

        model2, _ = make_tiny_model(seed=0, layer_pattern=("attn",), ffn_arch="dense", dense_ff=48)
        model2.train()
        h2, mtp_h2 = model2(ids, output_hidden_states=True)
        loss2, met2 = compute_kouun_loss_hidden_tensors(h2, mtp_h2, model2.lm_head, labels, 0.3,
                                                        chunk_size=8, z_loss=1e-4, mtp_skip=False)
        self.assertGreater(float(met2["mtp_loss"]), 0.0)
        self.assertGreater(float(loss2.detach()), float(met2["lm_loss"].detach()))


# ---------------------------------------------------------------------------
# 11) build_sft_token_weights キャッシュ
# ---------------------------------------------------------------------------
class SftPatternCacheTests(unittest.TestCase):
    def test_cached_patterns_same_result_and_reused(self):
        from kouun.losses import build_sft_token_weights, _PATTERN_TENSOR_CACHE
        answer_patterns = [[5, 6, 7], [8, 9]]
        instruction_patterns = [[10, 11]]
        ids = torch.randint(0, 16, (3, 24), dtype=torch.long)
        ids[:, 3:6] = torch.tensor([5, 6, 7])
        ids[:, 10:12] = torch.tensor([10, 11])
        ids[:, 0] = 0
        _PATTERN_TENSOR_CACHE.clear()
        w1 = build_sft_token_weights(ids, answer_patterns, instruction_patterns,
                                     prompt_weight=0.2, response_weight=1.0, bos_id=0)
        n_cache = len(_PATTERN_TENSOR_CACHE)
        w2 = build_sft_token_weights(ids, answer_patterns, instruction_patterns,
                                     prompt_weight=0.2, response_weight=1.0, bos_id=0)
        self.assertEqual(len(_PATTERN_TENSOR_CACHE), n_cache)     # 2 回目はキャッシュヒット
        self.assertTrue(torch.equal(w1, w2))
        self.assertTrue(bool((w1 == 0.2).any()) and bool((w1 == 1.0).any()))

    def test_repeated_target_mask_unchanged(self):
        from kouun.losses import repeated_target_mask
        ids = torch.tensor([[0, 5, 6, 5, 7, 5, 8, 8]])
        m = repeated_target_mask(ids, window=4, bos_id=0, ignore_ids=(0, 1, 2))
        self.assertEqual(tuple(m.shape), (1, 8))
        self.assertFalse(bool(m[0, 0]))
        self.assertTrue(bool(m[0, 3]))   # 5 が直近 4 以内に再出


# ---------------------------------------------------------------------------
# 12) train.py パーサ
# ---------------------------------------------------------------------------
class V9ParserTests(unittest.TestCase):
    def test_parser_defaults_and_choices(self):
        from scripts.train import build_parser
        p = build_parser()
        a = p.parse_args([])
        self.assertEqual(a.compile, "off")
        self.assertEqual(a.fast_arch, "off")
        self.assertIsNone(a.ffn_arch)
        self.assertIsNone(a.dense_ff)
        self.assertIsNone(a.attn_window)
        self.assertFalse(a.ce_fp16)
        self.assertEqual(a.mtp_ce_every, 1)
        self.assertEqual(a.mtp_skip_weight, 0.0)
        self.assertEqual(a.finite_check_every, 1)
        self.assertEqual(a.difficulty_update_every, 1)
        self.assertEqual(a.ddp_bucket_cap_mb, 100.0)
        b = p.parse_args([
            "--preset", "0.1b_turbo", "--compile", "default", "--ce-fp16", "--mtp-ce-every", "2",
            "--mtp-skip-weight", "0.02", "--finite-check-every", "4", "--difficulty-update-every", "8",
            "--ddp-bucket-cap-mb", "100", "--fast-arch", "turbo", "--ffn-arch", "dense", "--dense-ff", "576",
            "--attn-window", "128",
        ])
        self.assertEqual(b.preset, "0.1b_turbo")
        self.assertEqual(b.compile, "default")
        self.assertEqual(b.compile, "default")
        self.assertEqual(p.parse_args(["--compile", "reduce-overhead"]).compile, "reduce-overhead")
        self.assertTrue(b.ce_fp16)
        self.assertEqual(b.mtp_ce_every, 2)
        self.assertEqual(b.mtp_skip_weight, 0.02)
        self.assertEqual(b.finite_check_every, 4)
        self.assertEqual(b.difficulty_update_every, 8)
        self.assertEqual(b.ffn_arch, "dense")
        self.assertEqual(b.dense_ff, 576)
        self.assertEqual(b.attn_window, 128)
        self.assertEqual(b.fast_arch, "turbo")
        with self.assertRaises(SystemExit):
            p.parse_args(["--compile", "bogus"])


# ---------------------------------------------------------------------------
# 13) kaggle_train_t4x2.sh 0.1b_turbo プリセット
# ---------------------------------------------------------------------------
class KaggleScriptV9Tests(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        td = Path(self.td.name)
        (td / "scripts").mkdir()
        dst = td / "scripts" / "kaggle_train_t4x2.sh"
        shutil.copy(ROOT / "scripts" / "kaggle_train_t4x2.sh", dst)
        dst.chmod(dst.stat().st_mode | stat.S_IXUSR)
        self.script = dst
        self.td_path = td

    def tearDown(self):
        self.td.cleanup()

    def test_shell_syntax(self):
        res = run(["bash", "-n", str(ROOT / "scripts" / "kaggle_train_t4x2.sh")])
        self.assertEqual(res.returncode, 0, res.stderr)

    def test_turbo_preset_dry_run(self):
        res = run(["bash", str(self.script), "--preset", "0.1b_turbo", "--ten-min",
                   "--time-limit", "120", "--steps", "0", "--save-every", "0",
                   "--no-eval-suite", "--dry-run"], cwd=self.td_path)
        self.assertEqual(res.returncode, 0, res.stderr)
        out = res.stdout
        for needle in ("--preset 0.1b_turbo", "[v9 0.1b_turbo]", "--compile default",
                       "--ce-fp16", "--mtp-ce-every 2", "--finite-check-every 4",
                       "--difficulty-update-every 8", "--ddp-bucket-cap-mb 100",
                       "--sft-final-frac 0.04", "--sft-frac 0.18",
                       "--router-bias-start-mult 4.0 --router-bias-end-mult 1.0",
                       "jp_curated_chat=24", "--time-limit 120", "--steps 0"):
            self.assertIn(needle, out, needle)

    def test_01b_preset_v81_defaults(self):
        res = run(["bash", str(self.script), "--dry-run"], cwd=self.td_path)
        self.assertEqual(res.returncode, 0, res.stderr)
        out = res.stdout
        self.assertIn("--preset 0.1b", out)
        self.assertNotIn("--grad-checkpoint", out)
        self.assertNotIn("--optimizer-bits", out)
        self.assertIn("--sft-final-frac 0.04", out)
        self.assertIn("--sft-dense-abstention-cap 0.04", out)
        self.assertIn("[v8.1 0.1b]", out)

    def test_cli_flags_pass_through(self):
        res = run(["bash", str(self.script), "--fast-arch", "turbo", "--ffn-arch", "dense",
                   "--dense-ff", "576", "--attn-window", "128", "--ce-fp16",
                   "--mtp-ce-every", "2", "--mtp-skip-weight", "0.02",
                   "--compile", "reduce-overhead", "--dry-run"], cwd=self.td_path)
        self.assertEqual(res.returncode, 0, res.stderr)
        line = [l for l in res.stdout.splitlines() if "[dry-run]" in l and "scripts/train.py" in l][0]
        for needle in ("--fast-arch turbo", "--ffn-arch dense", "--dense-ff 576",
                       "--attn-window 128", "--ce-fp16", "--mtp-ce-every 2",
                       "--mtp-skip-weight 0.02", "--compile reduce-overhead"):
            self.assertIn(needle, line, needle)


# ---------------------------------------------------------------------------
# 14) bench script / py_compile
# ---------------------------------------------------------------------------
class V9FilesTests(unittest.TestCase):
    def test_py_compile(self):
        files = [ROOT / "scripts" / "bench_v9.py", ROOT / "scripts" / "train.py",
                 ROOT / "kouun" / "config.py", ROOT / "kouun" / "components.py",
                 ROOT / "kouun" / "model.py", ROOT / "kouun" / "moe.py",
                 ROOT / "kouun" / "losses.py", ROOT / "kouun" / "data.py",
                 ROOT / "kouun" / "mixer.py"]
        res = run([sys.executable, "-m", "py_compile", *[str(f) for f in files]])
        self.assertEqual(res.returncode, 0, res.stderr)


if __name__ == "__main__":
    unittest.main()
