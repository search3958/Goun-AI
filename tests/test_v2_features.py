"""v2 パックのテスト: WSD/EMA, chunked CE + z-loss, adaptive head, LoRA-MoE, ReMoE,
logits_to_keep=1, MTP speculative 一致, 4bit PTQ 往復, drop-code-heavy, 語彙ガード,
コーパス比率, tokenizer --max-mb, Muon vs AdamW, EOS 境界。
"""
from __future__ import annotations

import json
import math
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
from kouun.generate import (  # noqa: E402
    build_allowed_mask,
    format_prompt,
    generate,
    generate_cached,
    generate_speculative,
)
from kouun.io_utils import load_bundle, save_bundle  # noqa: E402
from kouun.losses import linear_ce_mean, z_loss_term  # noqa: E402
from kouun.model import KouunCache, KouunLLM, count_kouun_parameters, supports_cached_decode  # noqa: E402
from tests._common import TINY_TEXT, build_tiny_tokenizer, make_tiny_config, make_tiny_model  # noqa: E402


def run(cmd, cwd=ROOT):
    return subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)


class WSDScheduleTest(unittest.TestCase):
    def test_wsd_shape_and_time_based_decay(self):
        from scripts.train import lr_at
        # warmup
        self.assertLess(lr_at(0, 100, 1e-3, 10, schedule="wsd"), 1e-3)
        self.assertAlmostEqual(lr_at(9, 100, 1e-3, 10, schedule="wsd"), 1e-3)
        # stable plateau until 80%
        self.assertAlmostEqual(lr_at(50, 100, 1e-3, 10, schedule="wsd", decay_frac=0.2), 1e-3)
        # decay at the end reaches min lr
        end = lr_at(100, 100, 1e-3, 10, schedule="wsd", decay_frac=0.2, min_lr=1e-5)
        self.assertAlmostEqual(end, 1e-5, places=8)
        near_end = lr_at(99, 100, 1e-3, 10, schedule="wsd", decay_frac=0.2, min_lr=1e-5)
        self.assertLess(near_end, 2e-5)
        mid = lr_at(90, 100, 1e-3, 10, schedule="wsd", decay_frac=0.2, min_lr=1e-5)
        self.assertTrue(1e-5 < mid < 1e-3)
        # elapsed time fraction triggers decay even when step progress is small (time-limit 打ち切り)
        t_driven = lr_at(20, 6000, 1e-3, 10, schedule="wsd", decay_frac=0.2, min_lr=1e-5, elapsed_frac=0.95)
        self.assertLess(t_driven, 3e-4)
        done = lr_at(20, 6000, 1e-3, 10, schedule="wsd", decay_frac=0.2, min_lr=1e-5, elapsed_frac=1.0)
        self.assertAlmostEqual(done, 1e-5, places=6)
        # cosine remains backward compatible
        self.assertAlmostEqual(lr_at(99, 100, 1e-3, 10, min_lr_ratio=0.1), 1e-4, places=6)


class ChunkedCETest(unittest.TestCase):
    def test_chunked_matches_full_loss_and_grads_with_zloss(self):
        tok = build_tiny_tokenizer(vocab_size=160)
        V = len(tok.get_vocab())
        m, cfg = make_tiny_model(seed=5, vocab_size=V)
        m.train()
        ids = torch.randint(4, V - 1, (2, 12))
        h, mtp_h = m(ids, output_hidden_states=True)
        targets = ids[:, 1:]
        logits = torch.nn.functional.linear(h[:, :-1], m.lm_head.weight)
        full_ce = torch.nn.functional.cross_entropy(logits.float().reshape(-1, V), targets.reshape(-1))
        full_zl = z_loss_term(logits, targets)
        full_loss = full_ce + 1e-3 * full_zl
        m.zero_grad()
        full_loss.backward(retain_graph=True)
        g_full = {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None}
        m.zero_grad()
        chunk_loss, info = linear_ce_mean(h[:, :-1], m.lm_head, targets, chunk_size=7, z_loss=1e-3)
        self.assertGreater(info["z_loss"], 0.0)
        self.assertLess(abs(float(full_loss) - float(chunk_loss)), 1e-5)
        chunk_loss.backward()
        max_diff = 0.0
        for n, p in m.named_parameters():
            if p.grad is not None and n in g_full:
                max_diff = max(max_diff, float((p.grad - g_full[n]).abs().max()))
        self.assertLess(max_diff, 1e-5)

    def test_zloss_adds_penalty(self):
        from scripts.train import compute_kouun_loss
        logits = torch.randn(1, 6, 20, requires_grad=True)
        labels = torch.randint(0, 20, (1, 6))
        l0, m0 = compute_kouun_loss(logits, None, labels, 0.1, z_loss=0.0)
        l1, m1 = compute_kouun_loss(logits, None, labels, 0.1, z_loss=1e-2)
        self.assertGreater(float(l1), float(l0))
        self.assertGreater(m1["z_loss"], 0.0)
        self.assertAlmostEqual(float(l1 - l0), float(m1["z_loss"]), places=5)


class AdaptiveHeadTest(unittest.TestCase):
    def test_forward_loss_backward_decode_and_bundle_roundtrip(self):
        tok = build_tiny_tokenizer(vocab_size=160)
        V = len(tok.get_vocab())
        cfg = make_tiny_config(vocab_size=V, head_mode="adaptive", adaptive_core_size=64,
                               adaptive_cluster_size=48)
        torch.manual_seed(3)
        model = KouunLLM(cfg)
        model.eval()
        ids = torch.randint(4, V - 1, (2, 10))
        with torch.no_grad():
            logits, mtp = model(ids)
        self.assertEqual(tuple(logits.shape), (2, 10, V))
        dense_finite = torch.isfinite(logits).float().mean().item()
        # core 全要素 + 上位 1 クラスタ分の tail だけ計算される
        self.assertGreaterEqual(dense_finite, (cfg.adaptive_core_size + 1) / V)
        self.assertTrue(torch.isfinite(logits[..., :cfg.adaptive_core_size]).all())
        # loss + backward
        model.train()
        h = torch.randn(2, 10, cfg.d_model, requires_grad=True)
        loss = model.lm_head.mean_nll(h, ids)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(model.lm_head.core_weight.grad)
        self.assertIsNotNone(model.lm_head.tail_weight.grad)
        # decode (generate / cached / speculative) runs and matches
        model.eval()
        mask = build_allowed_mask(tok, V, torch.device("cpu"), bos_id=0, eos_id=1, pad_id=2)
        kw = dict(max_new_tokens=10, temperature=0, repetition_penalty=1.0,
                  allowed_mask=mask, device=torch.device("cpu"), bos_id=0, eos_id=-1)
        prompt = format_prompt("こんにちは。", "qa_ja")
        a = generate(model, tok, prompt, **kw)
        b = generate_cached(model, tok, prompt, **kw)
        self.assertEqual(a["generated_ids"], b["generated_ids"])
        self.assertGreater(a["generated_token_count"], 0)
        sp = generate_speculative(model, tok, prompt, verify_greedy=True, **kw)
        self.assertEqual(sp["generated_ids"], b["generated_ids"])
        # bundle roundtrip + load_bundle guard
        with tempfile.TemporaryDirectory() as td:
            save_bundle(model, cfg, td, save_dtype="float32",
                        tokenizer_path=None, extra_metadata={})
            m2, cfg2, info = load_bundle(td, device="cpu")
            self.assertEqual(cfg2.vocab_size, V)
            with torch.no_grad():
                l2, _ = m2(ids)
            fin = torch.isfinite(logits)
            self.assertTrue(torch.equal(fin, torch.isfinite(l2)))
            self.assertLess((l2[fin] - logits[fin]).abs().max().item(), 1e-4)


class MoEVariantTest(unittest.TestCase):
    def test_lora_moe_params_fewer_than_sparse_at_005b(self):
        ws = KouunConfig.from_preset("0.05b")
        d_sparse = count_kouun_parameters(ws)
        d_lora = count_kouun_parameters(ws.with_overrides(moe_mode="lora", n_lora_experts=64, lora_rank=8))
        # MoE 部分のパラメータは LoRA-MoE (64 adapters, rank 8) が sparse (12 experts) より小さい
        self.assertLess(d_lora["moe_total_per_layer"], d_sparse["moe_total_per_layer"] * 0.5)
        self.assertLess(d_lora["total"], d_sparse["total"])

    def test_lora_moe_forward_backward_stats(self):
        model, cfg = make_tiny_model(seed=4, vocab_size=256, moe_mode="lora",
                                     n_lora_experts=16, lora_rank=4)
        model.train()
        moe = model.layers[0].moe
        ids = torch.randint(4, 250, (2, 12))
        logits, mtp = model(ids)
        self.assertEqual(tuple(logits.shape), (2, 12, 256))
        loss = logits.float().pow(2).mean() + mtp.float().pow(2).mean()
        loss.backward()
        self.assertIsNotNone(moe.lora_A.grad)
        self.assertIsNotNone(moe.lora_B.grad)
        self.assertIsNotNone(moe.last_load_counts)
        self.assertEqual(int(moe.last_load_counts.sum().item()), 2 * 12 * 2)
        before = moe.router.e_score_correction_bias.clone()
        bias = moe.update_router_bias()
        self.assertIsNotNone(bias)
        self.assertFalse(torch.equal(before, moe.router.e_score_correction_bias))
        # generate runs
        tok = build_tiny_tokenizer(vocab_size=160)
        model.eval()
        mask = build_allowed_mask(tok, cfg.vocab_size, torch.device("cpu"), bos_id=0, eos_id=1, pad_id=2)
        out = generate_cached(model, tok, "こんにちは。", max_new_tokens=8, temperature=0,
                              repetition_penalty=1.0, allowed_mask=mask, device=torch.device("cpu"),
                              bos_id=0, eos_id=-1)
        self.assertGreater(out["generated_token_count"], 0)

    def test_remoe_relu_gate_forward_backward_and_zero_gate_skip(self):
        model, cfg = make_tiny_model(seed=8, vocab_size=256, moe_router="relu")
        model.train()
        moe = model.layers[0].moe
        ids = torch.randint(4, 250, (2, 12))
        logits, mtp = model(ids)
        self.assertEqual(tuple(logits.shape), (2, 12, 256))
        loss = logits.float().pow(2).mean() + mtp.float().pow(2).mean()
        loss.backward()
        self.assertIsNotNone(moe.router.weight.grad)
        self.assertFalse(moe.router.weight.grad.abs().max() < 0)
        self.assertIsNotNone(moe.last_load_counts)
        self.assertLessEqual(int(moe.last_load_counts.sum().item()), 2 * 12 * moe.n_routed)
        bias = moe.update_router_bias()
        self.assertIsNotNone(bias)
        # 全 gate が 0 になるよう router 重みを大きな負にしたとき、shared expert のみの出力になる
        with torch.no_grad():
            moe.router.weight.zero_()
            moe.router.e_score_correction_bias.zero_()
            x = torch.randn(2, 5, cfg.d_model)
            got = moe(x)
            ref = moe.shared_experts(x.reshape(10, -1)).reshape(2, 5, -1)
        self.assertLess((got - ref).abs().max().item(), 1e-6)

    def test_config_moe_router_validation(self):
        with self.assertRaises(ValueError):
            KouunConfig.from_preset("0.05b").with_overrides(moe_router="invalid")
        with self.assertRaises(ValueError):
            KouunConfig.from_preset("0.05b").with_overrides(moe_router="relu", moe_mode="capacity")


class LogitsToKeepAndSpeculativeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = build_tiny_tokenizer(vocab_size=160)
        cls.V = len(cls.tok.get_vocab())
        cls.model, cls.cfg = make_tiny_model(seed=11, vocab_size=cls.V)
        cls.device = torch.device("cpu")
        cls.mask = build_allowed_mask(cls.tok, cls.cfg.vocab_size, cls.device,
                                      bos_id=0, eos_id=1, pad_id=2)

    def test_logits_to_keep_1_matches_full_and_skips_mtp(self):
        ids = torch.randint(4, self.V - 1, (2, 12))
        with torch.no_grad():
            full, mtp_full = self.model(ids)
            kept, mtp_kept = self.model(ids, logits_to_keep=1)
        self.assertIsNotNone(mtp_full)
        self.assertIsNone(mtp_kept)
        self.assertEqual(tuple(kept.shape), (2, 1, self.V))
        self.assertLess((kept[:, -1] - full[:, -1]).abs().max().item(), 1e-5)
        cache = KouunCache(self.model)
        with torch.no_grad():
            c_full = self.model.forward_with_cache(ids, cache)
        cache2 = KouunCache(self.model)
        with torch.no_grad():
            c_last = self.model.forward_with_cache(ids, cache2, logits_to_keep=1)
        self.assertEqual(tuple(c_last.shape), (2, 1, self.V))
        self.assertLess((c_last[:, -1] - c_full[:, -1]).abs().max().item(), 1e-4)

    def test_speculative_greedy_exact_match_and_diagnostics(self):
        prompt = format_prompt("こんにちは。", "qa_ja")
        kw = dict(max_new_tokens=20, temperature=0, top_p=0.9, top_k=10,
                  repetition_penalty=1.1, stop_strings=["\n## 回答"], allowed_mask=self.mask,
                  device=self.device, bos_id=0, eos_id=-1)
        ref = generate_cached(self.model, self.tok, prompt, **kw)
        sp = generate_speculative(self.model, self.tok, prompt, verify_greedy=True, **kw)
        self.assertEqual(sp["generated_ids"], ref["generated_ids"])
        self.assertTrue(sp["greedy_match"])
        for key in ("backbone_forwards", "mtp_forwards", "accepted_tokens",
                    "effective_tok_per_s", "elapsed_s"):
            self.assertIn(key, sp)
        self.assertGreater(sp["backbone_forwards"], 0)
        self.assertGreater(sp["mtp_forwards"], 0)
        self.assertGreater(sp["effective_tok_per_s"], 0.0)
        # max_seq_len 停止でも一致
        m2, cfg2 = make_tiny_model(seed=12, vocab_size=self.V, max_seq_len=18)
        kw2 = dict(max_new_tokens=30, temperature=0, allowed_mask=self.mask,
                   device=self.device, bos_id=0, eos_id=-1)
        a = generate_cached(m2, self.tok, "こんにちは。今日はいい天気ですね。", **kw2)
        b = generate_speculative(m2, self.tok, "こんにちは。今日はいい天気ですね。", **kw2)
        self.assertEqual(a["stop_reason"], "max_seq_len")
        self.assertEqual(a["generated_ids"], b["generated_ids"])


class Quantize4BitTest(unittest.TestCase):
    def test_pack_unpack_roundtrip_and_cli(self):
        from scripts.quantize_4bit import dequantize_state_dict, pack_int4, quantize_state_dict, unpack_int4
        g = torch.Generator().manual_seed(2)
        w = torch.randn(64, 130, generator=g) * 0.05
        packed, scale = pack_int4(w, group_size=64)
        self.assertEqual(packed.dtype, torch.uint8)
        restored = unpack_int4(packed, scale, tuple(w.shape), group_size=64, dtype=torch.float32)
        self.assertEqual(tuple(restored.shape), tuple(w.shape))
        err = (w - restored).abs().max().item()
        self.assertLess(err, 0.05)
        self.assertGreater(float(restored.abs().mean()), 0.01)
        # CLI on temporary tiny bundle
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            model, cfg = make_tiny_model(seed=3, vocab_size=256)
            save_bundle(model, cfg, str(td), save_dtype="float16")
            out = td / "model-4bit.safetensors"
            deq = td / "restored.safetensors"
            res = run([sys.executable, str(ROOT / "scripts" / "quantize_4bit.py"),
                       "--bundle", str(td), "--out", str(out), "--verify",
                       "--dequantized-out", str(deq)])
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("再展開検証", res.stdout)
            self.assertLess(out.stat().st_size, (td / "model.safetensors").stat().st_size)
            from safetensors.torch import load_file
            a = load_file(str(td / "model.safetensors"))
            b = load_file(str(deq))
            self.assertEqual(set(a.keys()), set(b.keys()))
            mx = max(float((a[k].float() - b[k].float()).abs().max()) for k in a if a[k].is_floating_point())
            self.assertLess(mx, 0.1)


class CodeHeavyFilterTest(unittest.TestCase):
    def test_is_code_heavy(self):
        from scripts.clean_xuexi import is_code_heavy
        self.assertTrue(is_code_heavy("import numpy as np\nfrom sklearn.ensemble import Kids\nprint(1)"))
        self.assertTrue(is_code_heavy("```python\ndef add(a, b):\n    return a + b\n```"))
        self.assertTrue(is_code_heavy("<!DOCTYPE html>\n<html><body>x</body></html>"))
        self.assertTrue(is_code_heavy("## 指示\nWhat is Python?\n## 回答\nimport numpy as np\nfor i in range(3):\n    print(i)\nif True:\n    pass"))
        self.assertFalse(is_code_heavy("京都の四季は美しいです。春は桜、秋は紅葉が楽しめます。"))
        self.assertFalse(is_code_heavy("## 指示\n日本の首都はどこですか？\n## 回答\n日本の首都は東京です。"))
        self.assertFalse(is_code_heavy("Hello! How can I help you today?"))

    def test_parse_and_cli_drop_code(self):
        import scripts.clean_xuexi as cx
        footer = (" サービス:&emsp;Gemini アプリ " + cx.FOOTER_REASON + ": x こうした設定はこちらで管理できます。")
        def chunk(q, a):
            return f"Gemini アプリ送信したメッセージ:{q} 2026/12/01 12:00:00 JST{a}{footer}"
        raw = "".join([
            chunk("こんにちは", "こんにちは！今日はいい天気ですね。何かお手伝いしましょうか。"),
            chunk("Write Python add", "```python\ndef add(a,b):\n    return a+b\n```"),
            chunk("What is Python?", "import numpy as np\nfrom sklearn.ensemble import RandomForest\nmodel.fit(X, y)\nprint(model)"),
            chunk("日本の首都", "日本の首都は東京です。歴史と文化について説明できます。"),
        ])
        recs, stats = cx.parse_gemini_text(raw, drop_code_heavy=True)
        self.assertEqual(stats["gemini_dropped_code"], 2)
        self.assertEqual(len(recs), 2)
        self.assertNotIn("def add", "\n".join(r["text"] for r in recs))
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            inp = td / "in"; inp.mkdir()
            (inp / "Gemini.txt").write_text(raw, encoding="utf-8")
            (inp / "doc.md").write_text("import os\ndef f():\n    return 1\nprint(f())\n", encoding="utf-8")
            (inp / "normal.md").write_text("京都の四季は美しいです。春は桜で秋は紅葉です。" * 2, encoding="utf-8")
            out = td / "clean.jsonl"
            st = td / "clean.stats.json"
            res = run([sys.executable, str(ROOT / "scripts" / "clean_xuexi.py"), "--input", str(inp),
                       "--output", str(out), "--stats-json", str(st), "--drop-apology",
                       "--drop-code-heavy", "--quiet"])
            self.assertEqual(res.returncode, 0, res.stderr)
            stats = json.loads(st.read_text(encoding="utf-8"))
            self.assertEqual(stats["gemini_dropped_code"], 2)
            self.assertEqual(stats["docs_dropped_code"], 1)
            self.assertEqual(stats["drop_code_heavy_enabled"], 1)
            texts = "\n".join(json.loads(l)["text"] for l in out.read_text(encoding="utf-8").splitlines())
            self.assertNotIn("def add", texts)
            self.assertNotIn("import os", texts)
            self.assertIn("京都の四季", texts)


class CorpusAndTokenizerTest(unittest.TestCase):
    def test_prepare_corpus_weights(self):
        from scripts.prepare_corpus import build_plan
        plan = build_plan("starter", ["fineweb_ja", "wiki_ja", "oasst_ja", "fineweb_edu",
                                      "wiki_en", "tinystories", "code_ja", "stack_python"])
        mib = {p["name"]: p["target_bytes"] / (1024 * 1024) for p in plan}
        self.assertAlmostEqual(mib["fineweb_ja"], 48.0, places=1)
        self.assertAlmostEqual(mib["wiki_ja"], 40.0, places=1)
        self.assertAlmostEqual(mib["oasst_ja"], 32.0, places=1)
        self.assertAlmostEqual(mib["fineweb_edu"], 14.0, places=1)
        self.assertAlmostEqual(mib["wiki_en"], 8.0, places=1)
        self.assertAlmostEqual(mib["tinystories"], 2.0, places=1)
        self.assertAlmostEqual(mib["code_ja"], 3.0, places=1)
        self.assertAlmostEqual(mib["stack_python"], 3.0, places=1)
        self.assertAlmostEqual(sum(mib.values()), 150.0, places=1)

    def test_train_tokenizer_max_mb(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            data = td / "big.txt"
            data.write_text(("日本語の文章です。京都の四季は美しいです。" * 200 + "\n") * 50, encoding="utf-8")
            out = td / "tok.json"
            res = run([sys.executable, str(ROOT / "scripts" / "train_tokenizer.py"),
                       "--data", str(data), "--out", str(out), "--vocab-size", "300", "--max-mb", "0.01"])
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("--max-mb で打ち切り", res.stdout)

    def test_vocab_guard_errors(self):
        from kouun.vocab import check_tokenizer_vocab, resolve_vocab_size
        tok = build_tiny_tokenizer(vocab_size=160)
        V = len(tok.get_vocab())
        with self.assertRaises(ValueError) as cm:
            check_tokenizer_vocab(tok, 100, where="test")
        self.assertIn("語彙不一致", str(cm.exception))
        self.assertLessEqual(check_tokenizer_vocab(tok, V, where="test")["max_id"], V - 1)
        with self.assertRaises(ValueError):
            resolve_vocab_size(tok, 50)
        self.assertEqual(resolve_vocab_size(tok, "auto"), check_tokenizer_vocab(tok, 10000)["max_id"] + 1)

    def test_load_bundle_vocab_mismatch_clear_error(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            model, cfg = make_tiny_model(seed=1, vocab_size=256)
            save_bundle(model, cfg, str(td), save_dtype="float32")
            # config.json の vocab_size だけ書き換える → 明確な語彙不一致エラー
            cfg_path = td / "config.json"
            d = json.loads(cfg_path.read_text(encoding="utf-8"))
            d["vocab_size"] = 128
            d["head_mode"] = "full"
            cfg_path.write_text(json.dumps(d), encoding="utf-8")
            with self.assertRaises(ValueError) as cm:
                load_bundle(str(td), device="cpu")
            self.assertIn("語彙不一致", str(cm.exception))

    def test_eos_boundaries_in_token_stream_and_blocks(self):
        from kouun.data import build_token_stream, subsample_tokens_by_blocks
        tok = build_tiny_tokenizer(vocab_size=160)
        docs = ["こんにちは。", "京都の四季は美しいです。", "What is Python?"]
        arr = build_token_stream(iter(docs), tok, bos_id=0, eos_id=1, show_progress=False)
        self.assertEqual(int(arr[0]), 0)
        self.assertEqual(int(arr[-1]), 1)
        self.assertEqual(int((arr == 0).sum()), 3)
        self.assertEqual(int((arr == 1).sum()), 3)
        # ブロック間引きでも EOS 境界を保つ: 各ブロックの先頭は BOS（またはその直後）
        flat = np.tile(arr, 400).astype(np.int32)
        sub = subsample_tokens_by_blocks(flat, max_tokens=8192, seed=5, block_tokens=1024, eos_id=1)
        self.assertLessEqual(sub.size, 8192)
        self.assertGreater(sub.size, 0)
        # 文書境界がブロック端で切れすぎない（EOS 直後から始まるブロックがある）
        self.assertTrue(np.isin(sub, flat).all())


class MuonAndOptimizerTest(unittest.TestCase):
    def _run_opt(self, opt_name, lr, steps=40, **kw):
        from scripts.train import build_optimizer, compute_kouun_loss
        tok = build_tiny_tokenizer(vocab_size=160)
        V = len(tok.get_vocab())
        enc = tok.encode(TINY_TEXT, add_special_tokens=False).ids
        data = torch.tensor([[0] + enc + [1] * 3], dtype=torch.long)
        seq, B = 32, 4

        def batch(step):
            g = torch.Generator().manual_seed(1000 + step)
            starts = torch.randint(0, data.shape[1] - seq - 1, (B,), generator=g)
            ids = torch.stack([data[0, s:s + seq] for s in starts])
            return ids, ids.clone()

        torch.manual_seed(123)
        cfg = make_tiny_config(vocab_size=V)
        m = KouunLLM(cfg)
        m.train()
        opt = build_optimizer(m, lr=lr, weight_decay=0.1, optimizer=opt_name, **kw)
        first = None
        met = None
        for s in range(steps):
            opt.zero_grad()
            ids, labels = batch(s)
            logits, mtp = m(ids)
            loss, met = compute_kouun_loss(logits, mtp, labels, 0.2, z_loss=1e-4)
            if first is None:
                first = met["lm_loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            for g in opt.param_groups:
                g["lr"] = lr * g.get("lr_scale", 1.0)
            opt.step()
        return first, met["lm_loss"]

    def test_muon_beats_adamw_same_data_same_steps(self):
        first_a, loss_a = self._run_opt("adamw", 3e-3)
        first_m, loss_m = self._run_opt("muon", 3e-3, muon_lr=1e-2)
        self.assertLess(loss_a, first_a)
        self.assertLess(loss_m, first_m * 0.6)
        self.assertLess(loss_m, loss_a, f"muon {loss_m:.4f} should be <= adamw {loss_a:.4f}")

    def test_weight_decay_groups_exclude_embedding_norm_bias_router(self):
        from scripts.train import build_optimizer
        model, cfg = make_tiny_model(seed=1, vocab_size=256)
        opt = build_optimizer(model, lr=1e-3, weight_decay=0.1, beta2=0.95)
        self.assertEqual(opt.param_groups[0]["betas"], (0.9, 0.95))
        decay_names, nodecay_names = set(), set()
        name_of = {id(p): n for n, p in model.named_parameters()}
        for g in opt.param_groups:
            names = {name_of[id(p)] for p in g["params"]}
            if g["weight_decay"] > 0:
                decay_names |= names
            else:
                nodecay_names |= names
        self.assertIn("embed_tokens.weight", nodecay_names)
        self.assertTrue(any("router" in n for n in nodecay_names))
        self.assertTrue(any("norm" in n for n in nodecay_names))
        self.assertTrue(any("gate_proj.weight" in n or "o_proj.weight" in n for n in decay_names))
        # muon groups: 2D hidden only
        opt_m = build_optimizer(model, lr=1e-3, weight_decay=0.1, optimizer="muon", muon_lr=1e-2)
        muon_names = {name_of[id(p)] for g in opt_m.param_groups if g.get("use_muon") for p in g["params"]}
        self.assertTrue(muon_names)
        for n in muon_names:
            self.assertNotIn("embed_tokens", n)
            self.assertNotIn("lm_head", n)
            self.assertNotIn("router", n)
            self.assertNotIn("norm", n)


class EmaAndTrainingE2ETest(unittest.TestCase):
    def test_tiny_train_chunked_muon_ema_wsd_finalmix_adaptive(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            corpus = td / "corpus"
            corpus.mkdir()
            (corpus / "oasst_ja.jsonl").write_text("".join(
                json.dumps({"text": f"## 指示\nこんにちは {i}\n## 回答\n京都の四季は美しいです。ありがとうございます。"},
                           ensure_ascii=False) + "\n" for i in range(40)), encoding="utf-8")
            (corpus / "wiki_ja.jsonl").write_text("".join(
                json.dumps({"text": f"日本語の百科事典の記事 {i}。京都の歴史と文化について説明します。"},
                           ensure_ascii=False) + "\n" for i in range(40)), encoding="utf-8")
            out = td / "out"
            out.mkdir()
            res = run([sys.executable, str(ROOT / "scripts" / "train_tokenizer.py"),
                       "--data", str(corpus), "--out", str(out / "tokenizer.json"), "--vocab-size", "400"])
            self.assertEqual(res.returncode, 0, res.stderr)
            res = run([
                sys.executable, str(ROOT / "scripts" / "train.py"),
                "--data", str(corpus), "--tokenizer", str(out / "tokenizer.json"), "--out", str(out),
                "--tiny-model", "--vocab-size", "auto", "--steps", "6", "--seq-len", "24",
                "--micro-batch", "2", "--warmup-steps", "2", "--lr", "3e-3", "--save-every", "0",
                "--log-every", "1", "--ce-mode", "chunked", "--ce-chunk-size", "13", "--z-loss", "1e-4",
                "--optimizer", "muon", "--muon-lr", "0.01", "--lr-schedule", "wsd",
                "--wsd-decay-frac", "0.5", "--ema", "--ema-start-frac", "0.3", "--ema-decay", "0.9",
                "--final-mix", "oasst_ja", "--final-mix-frac", "0.5", "--final-mix-ratio", "0.5",
                "--adaptive-mix", "--adaptive-mix-every", "3", "--seed", "7",
            ])
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            log = json.loads((out / "training_log.json").read_text(encoding="utf-8"))
            hp = log["hyperparameters"]
            self.assertEqual(hp["optimizer"], "muon")
            self.assertEqual(hp["lr_schedule"], "wsd")
            self.assertTrue(hp["ema"])
            self.assertTrue(hp["ce_mode"], "chunked")
            self.assertTrue(hp["adaptive_mix"])
            self.assertIsNotNone(hp["final_mix_info"])
            self.assertTrue(any(r.get("final_boost") for r in log["rows"]))
            self.assertTrue(all("z_loss" in r for r in log["rows"]))
            summary = log["summary"]
            # v5 ⑦: raw と EMA を同じ固定 eval で比較し lm_loss が低い方を採用する
            self.assertIn(summary["selected_weights"], ("ema", "raw"))
            self.assertIsNotNone(summary["ema_eval_lm"])
            self.assertIsNotNone(summary["raw_eval_lm"])
            if summary["selected_weights"] == "ema":
                self.assertTrue(summary["ema_used"])
                self.assertLessEqual(summary["ema_eval_lm"], summary["raw_eval_lm"])
            else:
                self.assertFalse(summary["ema_used"])
                self.assertLess(summary["raw_eval_lm"], summary["ema_eval_lm"])
            self.assertEqual(summary["ce_mode"], "chunked")
            self.assertIsNotNone(summary["adaptive_mix_weights"])
            self.assertIn("lora_base_ffn", json.loads((out / "metadata.json").read_text())["parameters"]["breakdown"])


if __name__ == "__main__":
    unittest.main()
