"""MoE sparse / capacity dispatch の等価性・bias 更新・勾配テスト。"""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from kouun.config import KouunConfig  # noqa: E402
from tests._common import make_tiny_config, make_tiny_model  # noqa: E402


def reference_sparse_moe(moe, x: torch.Tensor, capacity):
    """旧実装 (expert ごとに (topk_idx == e).nonzero()) の参照実装。"""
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


def capacity_for(moe, N):
    return int(math.ceil(moe.capacity_factor * N * moe.top_k / moe.n_routed))


class MoEModeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg_sparse = make_tiny_config(vocab_size=256, moe_mode="sparse", capacity_factor=1.25)
        cls.cfg_cap = cls.cfg_sparse.with_overrides(moe_mode="capacity")
        cls.cfg_cap_nodrop = cls.cfg_sparse.with_overrides(moe_mode="capacity", capacity_factor=10.0)

    def _pair(self, cfg_a, cfg_b, seed=21):
        torch.manual_seed(seed)
        from kouun.model import KouunLLM
        a = KouunLLM(cfg_a)
        b = KouunLLM(cfg_b)
        b.load_state_dict(a.state_dict())
        return a, b

    def test_config_moe_mode_validation(self):
        with self.assertRaises(ValueError):
            KouunConfig.from_preset("0.05b").with_overrides(moe_mode="invalid")

    def test_sparse_optimized_matches_reference_eval(self):
        model, _ = make_tiny_model(seed=5, vocab_size=256)
        moe = model.layers[0].moe
        moe.eval()
        x = torch.randn(3, 12, 64, generator=torch.Generator().manual_seed(6))
        with torch.no_grad():
            got = moe(x)
            ref = reference_sparse_moe(moe, x, capacity=None)
        self.assertLess((got - ref).abs().max().item(), 1e-6)

    def test_sparse_optimized_matches_reference_train_capacity_drop(self):
        model, _ = make_tiny_model(seed=5, vocab_size=256)
        moe = model.layers[0].moe
        moe.train()
        x = torch.randn(3, 12, 64, generator=torch.Generator().manual_seed(7))
        with torch.no_grad():
            got = moe(x)
            ref = reference_sparse_moe(moe, x, capacity=capacity_for(moe, x.shape[0] * x.shape[1]))
        self.assertLess((got - ref).abs().max().item(), 1e-6)

    def test_capacity_no_drop_matches_sparse_eval(self):
        a, b = self._pair(self.cfg_sparse, self.cfg_cap_nodrop)
        a.eval()
        b.eval()
        x = torch.randn(2, 16, 64, generator=torch.Generator().manual_seed(8))
        with torch.no_grad():
            ya = a.layers[0].moe(x)
            yb = b.layers[0].moe(x)
        self.assertLess((ya - yb).abs().max().item(), 1e-5)

    def test_capacity_train_matches_sparse_train_with_drop(self):
        a, b = self._pair(self.cfg_sparse, self.cfg_cap)
        a.train()
        b.train()
        xa = torch.randn(2, 16, 64, generator=torch.Generator().manual_seed(9), requires_grad=True)
        xb = xa.detach().clone().requires_grad_(True)
        ya = a.layers[0].moe(xa)
        yb = b.layers[0].moe(xb)
        self.assertLess((ya - yb).abs().max().item(), 1e-5)
        # ルーティング結果・負荷統計は同一
        ma, mb = a.layers[0].moe, b.layers[0].moe
        self.assertTrue(torch.equal(ma.last_topk_idx, mb.last_topk_idx))
        self.assertTrue(torch.equal(ma.last_load_counts, mb.last_load_counts))
        # 勾配も一致
        ya.sum().backward()
        yb.sum().backward()
        self.assertLess((xa.grad - xb.grad).abs().max().item(), 1e-5)
        for (na, pa), (nb, pb) in zip(ma.named_parameters(), mb.named_parameters()):
            if pa.grad is None and pb.grad is None:
                continue
            self.assertIsNotNone(pa.grad, f"sparse grad None for {na}")
            self.assertIsNotNone(pb.grad, f"capacity grad None for {nb}")
            self.assertLess((pa.grad - pb.grad).abs().max().item(), 1e-5, f"grad mismatch {na}")

    def test_capacity_bias_update_and_load_stats(self):
        model, _ = make_tiny_model(seed=13, vocab_size=256, moe_mode="capacity")
        model.train()
        moe = model.layers[0].moe
        before = moe.router.e_score_correction_bias.clone()
        ids = torch.randint(4, 250, (2, 16))
        logits, mtp_logits = model(ids)
        self.assertEqual(tuple(logits.shape), (2, 16, 256))
        self.assertIsNotNone(mtp_logits)
        self.assertIsNotNone(moe.last_load_counts)
        self.assertEqual(int(moe.last_load_counts.sum().item()), 2 * 16 * 2)
        bias = moe.update_router_bias()
        self.assertIsNotNone(bias)
        self.assertFalse(torch.equal(before, moe.router.e_score_correction_bias))
        self.assertIsNone(moe.last_topk_idx)
        # 範囲 [-1, 1] にクランプされる
        self.assertLessEqual(float(moe.router.e_score_correction_bias.abs().max()), 1.0)

    def test_capacity_works_for_eval_forward_and_same_state_dict_keys(self):
        a, b = self._pair(self.cfg_sparse, self.cfg_cap)
        self.assertEqual(set(a.state_dict().keys()), set(b.state_dict().keys()))
        b.eval()
        ids = torch.randint(4, 250, (2, 12))
        with torch.no_grad():
            logits, _ = b(ids)
        self.assertEqual(tuple(logits.shape), (2, 12, 256))
        self.assertTrue(torch.isfinite(logits).all().item())


if __name__ == "__main__":
    unittest.main()
