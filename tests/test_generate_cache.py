"""推論キャッシュ (KV + Mamba-2 状態) の等価性・速度テスト。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from kouun.generate import (  # noqa: E402
    build_allowed_mask,
    format_prompt,
    generate,
    generate_cached,
)
from kouun.model import KouunCache, supports_cached_decode  # noqa: E402
from tests._common import build_tiny_tokenizer, make_tiny_model  # noqa: E402


class GenerateCacheTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = build_tiny_tokenizer(vocab_size=160)
        cls.vocab = len(cls.tok.get_vocab())
        cls.model, cls.cfg = make_tiny_model(seed=11, vocab_size=cls.vocab)
        cls.device = torch.device("cpu")
        cls.mask = build_allowed_mask(
            cls.tok, cls.cfg.vocab_size, cls.device,
            bos_id=cls.cfg.bos_token_id, eos_id=cls.cfg.eos_token_id, pad_id=cls.cfg.pad_token_id,
        )

    def test_supports_cached_decode(self):
        self.assertTrue(supports_cached_decode(self.model))
        self.assertTrue(callable(getattr(self.model, "forward_with_cache", None)))

    def test_forward_cache_logits_match_full_chunked_prefill(self):
        g = torch.Generator().manual_seed(3)
        ids = torch.randint(4, self.cfg.vocab_size, (2, 20), generator=g)
        with torch.no_grad():
            full_logits, _ = self.model(ids)
        cache = KouunCache(self.model)
        chunks = []
        with torch.no_grad():
            # 5 + 5 + 1 トークンずつ入れて、最後まで 1 トークン decode も混ぜる
            chunks.append(self.model.forward_with_cache(ids[:, :5], cache))
            chunks.append(self.model.forward_with_cache(ids[:, 5:10], cache))
            for t in range(10, 20):
                chunks.append(self.model.forward_with_cache(ids[:, t:t + 1], cache))
        cat = torch.cat(chunks, dim=1)
        self.assertEqual(tuple(cat.shape), tuple(full_logits.shape))
        max_diff = (cat - full_logits).abs().max().item()
        self.assertLess(max_diff, 1e-4, f"cached vs full logits max|Δ|={max_diff}")
        self.assertEqual(cache.seen, 20)
        self.assertEqual(cache.layers[3].cache.k.shape[2], 20)          # attention KV 長
        self.assertIsNotNone(cache.layers[0].cache.ssm_state)           # Mamba-2 状態

    def test_mamba_cache_matches_full_step_by_step_single_token(self):
        g = torch.Generator().manual_seed(4)
        ids = torch.randint(4, self.cfg.vocab_size, (1, 10), generator=g)
        with torch.no_grad():
            full_logits, _ = self.model(ids)
        cache = KouunCache(self.model)
        out = []
        with torch.no_grad():
            for t in range(10):
                out.append(self.model.forward_with_cache(ids[:, t:t + 1], cache))
        cat = torch.cat(out, dim=1)
        self.assertLess((cat - full_logits).abs().max().item(), 1e-4)

    def test_generate_greedy_equivalence(self):
        prompt = format_prompt("こんにちは。", "qa_ja")
        kw = dict(max_new_tokens=24, temperature=0, top_p=0.9, top_k=0,
                  repetition_penalty=1.0, seed=None, allowed_mask=self.mask,
                  device=self.device, bos_id=self.cfg.bos_token_id, eos_id=self.cfg.eos_token_id)
        a = generate(self.model, self.tok, prompt, **kw)
        b = generate_cached(self.model, self.tok, prompt, **kw)
        self.assertEqual(a["generated_ids"], b["generated_ids"])
        self.assertEqual(a["generated_text"], b["generated_text"])
        self.assertEqual(a["stop_reason"], b["stop_reason"])
        self.assertEqual(a["generated_token_count"], b["generated_token_count"])

    def test_generate_greedy_with_penalty_topk_and_stop_strings(self):
        prompt = format_prompt("日本の首都は東京です。", "qa_ja")
        kw = dict(max_new_tokens=20, temperature=0, top_k=12, repetition_penalty=1.15,
                  stop_strings=["\n## 指示", "\n## 回答"], allowed_mask=self.mask,
                  device=self.device, bos_id=self.cfg.bos_token_id, eos_id=self.cfg.eos_token_id)
        a = generate(self.model, self.tok, prompt, **kw)
        b = generate_cached(self.model, self.tok, prompt, **kw)
        self.assertEqual(a["generated_ids"], b["generated_ids"])
        self.assertEqual(a["matched_stop"], b["matched_stop"])
        self.assertEqual(a["stop_reason"], b["stop_reason"])

    def test_generate_sampling_same_seed_equivalence(self):
        prompt = format_prompt("京都の四季は", "raw")
        kw = dict(max_new_tokens=16, temperature=0.7, top_p=0.9, top_k=20,
                  repetition_penalty=1.05, seed=1234, allowed_mask=self.mask,
                  device=self.device, bos_id=self.cfg.bos_token_id, eos_id=self.cfg.eos_token_id)
        a = generate(self.model, self.tok, prompt, **kw)
        b = generate_cached(self.model, self.tok, prompt, **kw)
        self.assertEqual(a["generated_ids"], b["generated_ids"])
        self.assertEqual(a["generated_text"], b["generated_text"])

    def test_generate_max_seq_len_stop_equivalence(self):
        # max_seq_len を小さくしたモデルで停止条件も一致するか
        model, cfg = make_tiny_model(seed=12, vocab_size=self.vocab, max_seq_len=18)
        prompt = "こんにちは。今日はいい天気ですね。"
        kw = dict(max_new_tokens=30, temperature=0, allowed_mask=self.mask,
                  device=self.device, bos_id=cfg.bos_token_id, eos_id=cfg.eos_token_id)
        a = generate(model, self.tok, prompt, **kw)
        b = generate_cached(model, self.tok, prompt, **kw)
        self.assertEqual(a["stop_reason"], "max_seq_len")
        self.assertEqual(a["stop_reason"], b["stop_reason"])
        self.assertEqual(a["generated_ids"], b["generated_ids"])

    def test_cached_generation_is_faster(self):
        prompt = "こんにちは。" * 4
        # eos_id=-1 で EOS 停止を無効化し、必ず max_new_tokens 個生成させる
        kw = dict(max_new_tokens=16, temperature=0, allowed_mask=self.mask,
                  device=self.device, bos_id=self.cfg.bos_token_id, eos_id=-1)
        import time
        t0 = time.perf_counter()
        a = generate(self.model, self.tok, prompt, **kw)
        t_full = time.perf_counter() - t0
        t0 = time.perf_counter()
        b = generate_cached(self.model, self.tok, prompt, **kw)
        t_cached = time.perf_counter() - t0
        self.assertEqual(a["generated_ids"], b["generated_ids"])
        self.assertGreaterEqual(a["generated_token_count"], 12)
        self.assertLess(t_cached, t_full, f"cached {t_cached:.4f}s vs full {t_full:.4f}s")


if __name__ == "__main__":
    unittest.main()
