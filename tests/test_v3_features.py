"""v3 研究プロトタイプのテスト: Engram-Lite / Adaptive Dataset Mixer /
SSM (mamba3, kda) / mHC 2-stream 残差 / Adaptive Compute Controller / Titans-Lite。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from kouun.config import KouunConfig  # noqa: E402
from kouun.engram import EngramLite  # noqa: E402
from kouun.generate import (  # noqa: E402
    build_allowed_mask,
    format_prompt,
    generate,
    generate_cached,
    generate_speculative,
)
from kouun.mhc import MHC2, sinkhorn_2x2  # noqa: E402
from kouun.mixer import AdaptiveMixer  # noqa: E402
from kouun.model import KouunCache, KouunLLM, supports_cached_decode  # noqa: E402
from kouun.titans import TitansLite  # noqa: E402
from tests._common import build_tiny_tokenizer, make_tiny_config, make_tiny_model  # noqa: E402


def run(cmd, cwd=ROOT):
    return subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)


class EngramTest(unittest.TestCase):
    def test_forward_backward_stats_and_determinism(self):
        model, cfg = make_tiny_model(seed=2, vocab_size=256, use_engram=True,
                                     engram_buckets=128, engram_dim=16)
        self.assertIsInstance(model.engram, EngramLite)
        ids = torch.randint(4, 250, (2, 16))
        model.train()
        out1 = model.engram(ids, torch.zeros(2, 16, cfg.d_model), collect_stats=True)
        stats = model.engram.last_stats
        self.assertGreaterEqual(stats["mean_gate"], 0.0)
        self.assertLessEqual(stats["mean_gate"], 1.0)
        self.assertGreater(stats["max_gate"], 0.0)
        self.assertGreaterEqual(stats["mean_collision_rate"], 0.0)
        self.assertLessEqual(stats["mean_collision_rate"], 1.0)
        self.assertEqual(stats["buckets"], 128)
        self.assertEqual(stats["n_grams"], [2, 3, 4])
        self.assertEqual(out1.shape, (2, 16, cfg.d_model))
        meta = model.engram.metadata()
        self.assertEqual(meta["tables"], 3)
        self.assertIn("vocab_version", meta)
        # same input → same output (deterministic hash)
        with torch.no_grad():
            a = model.engram(ids, torch.zeros(2, 16, cfg.d_model))
            b = model.engram(ids, torch.zeros(2, 16, cfg.d_model))
        self.assertTrue(torch.allclose(a, b))
        # backward through engram params
        logits, mtp = model(ids)
        loss = logits.float().pow(2).mean() + mtp.float().pow(2).mean()
        loss.backward()
        self.assertIsNotNone(model.engram.proj.weight.grad)
        self.assertIsNotNone(model.engram.gate.weight.grad)
        table_grad = model.engram.table[0].weight.grad
        self.assertIsNotNone(table_grad)
        self.assertGreater(float(table_grad.abs().sum()), 0.0)

    def test_engram_cached_decode_equivalence(self):
        tok = build_tiny_tokenizer(vocab_size=160)
        V = len(tok.get_vocab())
        model, cfg = make_tiny_model(seed=11, vocab_size=V, use_engram=True,
                                     engram_buckets=128, engram_dim=16)
        mask = build_allowed_mask(tok, cfg.vocab_size, torch.device("cpu"), bos_id=0, eos_id=1, pad_id=2)
        prompt = format_prompt("こんにちは。京都の四季は", "qa_ja")
        kw = dict(max_new_tokens=14, temperature=0, repetition_penalty=1.0, allowed_mask=mask,
                  device=torch.device("cpu"), bos_id=0, eos_id=-1)
        a = generate(model, tok, prompt, **kw)
        b = generate_cached(model, tok, prompt, **kw)
        self.assertEqual(a["generated_ids"], b["generated_ids"])
        sp = generate_speculative(model, tok, prompt, verify_greedy=True, **kw)
        self.assertEqual(sp["generated_ids"], b["generated_ids"])


class AdaptiveMixerTest(unittest.TestCase):
    def test_sample_update_and_weights(self):
        rng = np.random.default_rng(0)
        arrays = {
            "wiki": rng.integers(4, 200, size=5000).astype(np.int32),
            "chat": rng.integers(4, 200, size=5000).astype(np.int32),
            "code": rng.integers(4, 200, size=5000).astype(np.int32),
        }
        mixer = AdaptiveMixer(arrays, seq_len=16, seed=1, device="cpu", min_weight=0.05,
                              repeat_penalty=0.2, ema=1.0)
        self.assertEqual(len(mixer.names), 3)
        self.assertAlmostEqual(float(mixer.weights.sum()), 1.0, places=6)
        ids, labels = mixer.sample(8, torch.device("cpu"))
        self.assertEqual(tuple(ids.shape), (8, 16))
        self.assertTrue(torch.equal(ids, labels))
        self.assertEqual(sum(mixer.tokens_used.values()), 8 * 16)
        # 1st update (no prev): only loss/repeat terms; give chat much higher loss
        w1 = mixer.update({"wiki": 2.0, "chat": 6.0, "code": 2.0})
        self.assertGreater(w1["chat"], w1["wiki"])
        # 2nd update: code improves a lot → its weight rises vs before; chat no longer improves
        w2 = mixer.update({"wiki": 1.99, "chat": 6.0, "code": 0.5})
        self.assertGreater(w2["code"], w1["code"])
        self.assertAlmostEqual(sum(w2.values()), 1.0, places=6)
        self.assertTrue(all(v >= 0.05 - 1e-9 for v in w2.values()))
        # min weight respected and history recorded
        self.assertEqual(len(mixer.history), 2)
        # repeat penalty: inflate epochs of wiki heavily then update → wiki weight drops
        mixer.tokens_used["wiki"] = 10_000_000
        w3 = mixer.update({"wiki": 1.5, "chat": 1.5, "code": 1.5})
        self.assertLess(w3["wiki"], w2["wiki"])

    def test_mixer_tiny_training_e2e(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            corpus = td / "corpus"
            corpus.mkdir()
            (corpus / "a.jsonl").write_text("".join(
                json.dumps({"text": f"京都の四季は美しいです。記事 {i}。"}, ensure_ascii=False) + "\n"
                for i in range(40)), encoding="utf-8")
            (corpus / "b.jsonl").write_text("".join(
                json.dumps({"text": "## 指示\nこんにちは\n## 回答\nこんにちは！元気ですか。" * 2}, ensure_ascii=False) + "\n"
                for i in range(40)), encoding="utf-8")
            out = td / "out"
            out.mkdir()
            res = run([sys.executable, str(ROOT / "scripts" / "train_tokenizer.py"),
                       "--data", str(corpus), "--out", str(out / "tokenizer.json"), "--vocab-size", "300"])
            self.assertEqual(res.returncode, 0, res.stderr)
            res = run([sys.executable, str(ROOT / "scripts" / "train.py"),
                       "--data", str(corpus), "--tokenizer", str(out / "tokenizer.json"), "--out", str(out),
                       "--tiny-model", "--vocab-size", "auto", "--steps", "4", "--seq-len", "20",
                       "--micro-batch", "2", "--warmup-steps", "1", "--save-every", "0", "--log-every", "1",
                       "--adaptive-mix", "--adaptive-mix-every", "2", "--seed", "3"])
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            log = json.loads((out / "training_log.json").read_text(encoding="utf-8"))
            self.assertTrue(log["hyperparameters"]["adaptive_mix"])
            w = log["summary"]["adaptive_mix_weights"]
            self.assertEqual(set(w.keys()), {"a.jsonl", "b.jsonl"})
            self.assertAlmostEqual(sum(w.values()), 1.0, places=5)
            self.assertIn("[adaptive-mix]", res.stdout)


class SSMVariantTest(unittest.TestCase):
    def _check_variant(self, mode):
        model, cfg = make_tiny_model(seed=6, vocab_size=256, ssm_mode=mode)
        model.train()
        ids = torch.randint(4, 250, (2, 12))
        logits, mtp = model(ids)
        self.assertEqual(tuple(logits.shape), (2, 12, 256))
        loss = logits.float().pow(2).mean() + mtp.float().pow(2).mean()
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))
        self.assertFalse(supports_cached_decode(model))
        tok = build_tiny_tokenizer(vocab_size=160)
        model.eval()
        with torch.no_grad():
            out = generate(model, tok, "こんにちは。", max_new_tokens=5, temperature=0,
                           device=torch.device("cpu"), eos_id=-1)
        self.assertGreater(out["generated_token_count"], 0)

    def test_mamba3_siso(self):
        self._check_variant("mamba3")
        m2, c2 = make_tiny_model(seed=6, vocab_size=256, ssm_mode="mamba2")
        m3, _ = make_tiny_model(seed=6, vocab_size=256, ssm_mode="mamba3")
        self.assertEqual(set(m2.state_dict().keys()), set(m3.state_dict().keys()))

    def test_kda(self):
        self._check_variant("kda")

    def test_ssm_mode_validation(self):
        with self.assertRaises(ValueError):
            KouunConfig.from_preset("0.05b").with_overrides(ssm_mode="bogus")


class MHC2Test(unittest.TestCase):
    def test_sinkhorn_and_doubly_stochastic(self):
        logits = torch.tensor([[6.0, -6.0], [-6.0, 6.0]])
        m = sinkhorn_2x2(logits)
        self.assertTrue(torch.allclose(m.sum(dim=-1), torch.ones(2), atol=1e-5))
        self.assertTrue(torch.allclose(m.sum(dim=-2), torch.ones(2), atol=1e-5))
        self.assertGreater(float(m[0, 0]), 0.95)

    def test_mhc2_forward_backward_and_cache_equivalence(self):
        model, cfg = make_tiny_model(seed=9, vocab_size=256, residual_mode="mhc2")
        self.assertIsInstance(model.layers[0].mhc, MHC2)
        model.train()
        ids = torch.randint(4, 250, (2, 12))
        logits, mtp = model(ids)
        self.assertEqual(tuple(logits.shape), (2, 12, 256))
        loss = logits.float().pow(2).mean() + mtp.float().pow(2).mean()
        loss.backward()
        for layer in model.layers:
            self.assertIsNotNone(layer.mhc.read_logits.grad)
            self.assertIsNotNone(layer.mhc.mix_logits.grad)
            read, mix, write = layer.mhc.matrices()
            self.assertTrue(torch.allclose(mix.sum(dim=-1), torch.ones(2), atol=1e-4))
            self.assertTrue(torch.allclose(mix.sum(dim=-2), torch.ones(2), atol=1e-4))
            self.assertAlmostEqual(float(mix[:, 0].sum()), 1.0, places=4)
        # cached vs full equivalence
        model.eval()
        with torch.no_grad():
            full, _ = model(ids)
            cache = KouunCache(model)
            cat = [model.forward_with_cache(ids[:, :5], cache)]
            for t in range(5, 12):
                cat.append(model.forward_with_cache(ids[:, t:t + 1], cache))
            cached = torch.cat(cat, dim=1)
        self.assertLess((full - cached).abs().max().item(), 1e-4)
        tok = build_tiny_tokenizer(vocab_size=160)
        mask = build_allowed_mask(tok, cfg.vocab_size, torch.device("cpu"), bos_id=0, eos_id=1, pad_id=2)
        kw = dict(max_new_tokens=8, temperature=0, repetition_penalty=1.0, allowed_mask=mask,
                  device=torch.device("cpu"), bos_id=0, eos_id=-1)
        a = generate(model, tok, "こんにちは。", **kw)
        b = generate_cached(model, tok, "こんにちは。", **kw)
        self.assertEqual(a["generated_ids"], b["generated_ids"])

    def test_residual_mode_validation(self):
        with self.assertRaises(ValueError):
            KouunConfig.from_preset("0.05b").with_overrides(residual_mode="bogus")


class ComputeControllerTest(unittest.TestCase):
    def test_budgets_dynamic_forward_backward_and_grad(self):
        model, cfg = make_tiny_model(seed=14, vocab_size=256, compute_controller=True)
        model.train()
        moe = model.layers[0].moe
        self.assertIsNotNone(moe.controller)
        ids = torch.randint(4, 250, (4, 24))
        logits, mtp = model(ids)
        self.assertEqual(tuple(logits.shape), (4, 24, 256))
        loss = logits.float().pow(2).mean() + mtp.float().pow(2).mean()
        loss.backward()
        self.assertIsNotNone(moe.controller.score.weight.grad)
        self.assertGreater(float(moe.controller.score.weight.grad.abs().sum()), 0.0)
        stats = moe.controller.last_stats
        self.assertIn("budget_hist", stats)
        self.assertGreaterEqual(stats["budget_mean"], 1.0)
        self.assertLessEqual(stats["budget_mean"], cfg.top_k + 1)
        self.assertLess(stats["kept_ratio"], 1.0)   # 全トークンが最大予算でない
        self.assertIsNotNone(moe.last_load_counts)
        self.assertGreaterEqual(int(moe.last_load_counts.sum().item()), 4 * 24)  # 最低 1 専門家/トークン
        self.assertLessEqual(int(moe.last_load_counts.sum().item()), 4 * 24 * (cfg.top_k + 1))
        bias = moe.update_router_bias()
        self.assertIsNotNone(bias)
        # generation works (cached path)
        tok = build_tiny_tokenizer(vocab_size=160)
        model.eval()
        mask = build_allowed_mask(tok, cfg.vocab_size, torch.device("cpu"), bos_id=0, eos_id=1, pad_id=2)
        out = generate_cached(model, tok, "こんにちは。", max_new_tokens=6, temperature=0,
                              repetition_penalty=1.0, allowed_mask=mask, device=torch.device("cpu"),
                              bos_id=0, eos_id=-1)
        self.assertGreater(out["generated_token_count"], 0)

    def test_controller_config_validation(self):
        with self.assertRaises(ValueError):
            KouunConfig.from_preset("0.05b").with_overrides(compute_controller=True, moe_mode="lora")


class TitansLiteTest(unittest.TestCase):
    def test_forward_backward_and_state_update(self):
        model, cfg = make_tiny_model(seed=15, vocab_size=256, use_titans_lite=True, titans_dim=16)
        self.assertIsInstance(model.layers[0].titans, TitansLite)
        model.train()
        ids = torch.randint(4, 250, (2, 14))
        logits, mtp = model(ids)
        self.assertEqual(tuple(logits.shape), (2, 14, 256))
        loss = logits.float().pow(2).mean() + mtp.float().pow(2).mean()
        loss.backward()
        tit = model.layers[0].titans
        self.assertIsNotNone(tit.key_proj.weight.grad)
        self.assertIsNotNone(tit.out_proj.weight.grad)
        # state update: state changes after tokens, forget/write gates keep it finite
        x = torch.randn(2, 5, cfg.d_model)
        y, st = tit(x)
        self.assertEqual(tuple(y.shape), (2, 5, cfg.d_model))
        self.assertEqual(tuple(st["S"].shape), (2, 16, 16))
        self.assertGreater(float(st["S"].abs().sum()), 0.0)
        self.assertTrue(torch.isfinite(st["S"]).all())
        # feeding another token with state continues (state differs from fresh)
        y2, st2 = tit(torch.randn(2, 1, cfg.d_model), state=st)
        self.assertFalse(torch.allclose(st2["S"], st["S"]))
        # cached decode equivalence vs full forward
        model.eval()
        with torch.no_grad():
            full, _ = model(ids)
            cache = KouunCache(model)
            cat = [model.forward_with_cache(ids[:, :6], cache)]
            for t in range(6, 14):
                cat.append(model.forward_with_cache(ids[:, t:t + 1], cache))
            cached = torch.cat(cat, dim=1)
        self.assertLess((full - cached).abs().max().item(), 1e-4)

    def test_titans_cached_generation_equivalence(self):
        tok = build_tiny_tokenizer(vocab_size=160)
        V = len(tok.get_vocab())
        model, cfg = make_tiny_model(seed=17, vocab_size=V, use_titans_lite=True, titans_dim=16)
        mask = build_allowed_mask(tok, cfg.vocab_size, torch.device("cpu"), bos_id=0, eos_id=1, pad_id=2)
        prompt = format_prompt("こんにちは。", "qa_ja")
        kw = dict(max_new_tokens=10, temperature=0, repetition_penalty=1.0, allowed_mask=mask,
                  device=torch.device("cpu"), bos_id=0, eos_id=-1)
        a = generate(model, tok, prompt, **kw)
        b = generate_cached(model, tok, prompt, **kw)
        self.assertEqual(a["generated_ids"], b["generated_ids"])
        sp = generate_speculative(model, tok, prompt, verify_greedy=True, **kw)
        self.assertEqual(sp["generated_ids"], b["generated_ids"])


class CombinedV3TrainTest(unittest.TestCase):
    def test_tiny_train_with_engram_mhc2_titans_controller(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            corpus = td / "c.jsonl"
            corpus.write_text("".join(
                json.dumps({"text": f"日本語の百科事典の記事 {i}。京都の歴史と文化について説明します。" * 2},
                           ensure_ascii=False) + "\n" for i in range(30)), encoding="utf-8")
            out = td / "out"
            out.mkdir()
            res = run([sys.executable, str(ROOT / "scripts" / "train_tokenizer.py"),
                       "--data", str(corpus), "--out", str(out / "tokenizer.json"), "--vocab-size", "400"])
            self.assertEqual(res.returncode, 0, res.stderr)
            res = run([sys.executable, str(ROOT / "scripts" / "train.py"),
                       "--data", str(corpus), "--tokenizer", str(out / "tokenizer.json"), "--out", str(out),
                       "--tiny-model", "--vocab-size", "auto", "--steps", "3", "--seq-len", "20",
                       "--micro-batch", "2", "--warmup-steps", "1", "--save-every", "0", "--log-every", "1",
                       "--engram", "--engram-buckets", "128", "--engram-dim", "16",
                       "--residual-mode", "mhc2", "--titans-lite", "--titans-dim", "16",
                       "--compute-controller", "--seed", "3"])
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
            self.assertTrue(cfg["use_engram"])
            self.assertEqual(cfg["residual_mode"], "mhc2")
            self.assertTrue(cfg["use_titans_lite"])
            self.assertTrue(cfg["compute_controller"])
            meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["engram"]["type"], "engram_lite")
            self.assertEqual(meta["engram"]["buckets"], 128)
            # chat.py loads and runs with these flags
            res = run([sys.executable, str(ROOT / "scripts" / "chat.py"), "--bundle", str(out),
                       "--prompt", "こんにちは", "--max-new-tokens", "5", "--temperature", "0"])
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)


if __name__ == "__main__":
    unittest.main()
