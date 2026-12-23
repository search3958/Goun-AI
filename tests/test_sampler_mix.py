"""GPU 常駐サンプラー API / --mix 比率キャップのテスト (CPU 上で検証)。"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from kouun.data import (  # noqa: E402
    CorpusSampler,
    build_mixed_token_stream,
    gather_windows,
    parse_mix_spec,
    subsample_tokens_by_blocks,
)
from tests._common import build_tiny_tokenizer  # noqa: E402


class CorpusSamplerTest(unittest.TestCase):
    def test_cpu_fallback_api_and_reproducibility(self):
        flat = np.arange(2000, dtype=np.int32)
        s = CorpusSampler(flat, seq_len=12, seed=42, device="cpu", gpu_sampler="auto")
        self.assertEqual(s.mode, "cpu_fallback")
        self.assertIn("cpu", s.describe())
        ids1, labels1 = s.sample(4, torch.device("cpu"))
        self.assertEqual(tuple(ids1.shape), (4, 12))
        self.assertEqual(ids1.dtype, torch.int64)
        self.assertTrue(torch.equal(ids1, labels1))
        # 同じシードなら同じ順序
        s2 = CorpusSampler(flat, seq_len=12, seed=42, device="cpu")
        ids2, _ = s2.sample(4, torch.device("cpu"))
        self.assertTrue(torch.equal(ids1, ids2))
        # 別シードでは変わる
        s3 = CorpusSampler(flat, seq_len=12, seed=43, device="cpu")
        ids3, _ = s3.sample(4, torch.device("cpu"))
        self.assertFalse(torch.equal(ids1, ids3))
        # 窓の中身は連続した flat の値
        for row in ids1.tolist():
            self.assertEqual(row, list(range(row[0], row[0] + 12)))
            self.assertGreaterEqual(row[0], 0)
            self.assertLessEqual(row[-1], flat.size - 1)

    def test_gpu_sampler_on_cpu_and_mps_falls_back(self):
        flat = np.arange(500, dtype=np.int32)
        s = CorpusSampler(flat, seq_len=8, seed=1, device="cpu", gpu_sampler="on")
        self.assertNotEqual(s.mode, "cuda_resident")
        ids, labels = s.sample(2, torch.device("cpu"))
        self.assertEqual(tuple(ids.shape), (2, 8))
        self.assertTrue(torch.equal(ids, labels))

    def test_invalid_args(self):
        flat = np.arange(500, dtype=np.int32)
        with self.assertRaises(ValueError):
            CorpusSampler(flat, 8, gpu_sampler="invalid")
        with self.assertRaises(ValueError):
            CorpusSampler(flat[:5], 8)

    def test_gather_windows_helper(self):
        flat = torch.arange(100, dtype=torch.int32)
        starts = torch.tensor([0, 25, 90])
        offsets = torch.arange(6)
        got = gather_windows(flat, starts, offsets)
        expect = torch.stack([flat[s:s + 6] for s in starts.tolist()])
        self.assertTrue(torch.equal(got, expect))


class MixTest(unittest.TestCase):
    def test_parse_mix_spec(self):
        self.assertEqual(parse_mix_spec(None), [])
        self.assertEqual(parse_mix_spec("xuexi=0.12"), [("xuexi", 0.12)])
        self.assertEqual(parse_mix_spec(" a = 0.1 , b=0 "), [("a", 0.1), ("b", 0.0)])
        with self.assertRaises(ValueError):
            parse_mix_spec("bad")
        with self.assertRaises(ValueError):
            parse_mix_spec("x=1.5")
        with self.assertRaises(ValueError):
            parse_mix_spec("=0.1")

    def test_subsample_blocks(self):
        flat = np.arange(200_000, dtype=np.int32)
        out = subsample_tokens_by_blocks(flat, 50_000, seed=3, block_tokens=10_000)
        self.assertLessEqual(out.size, 50_000)
        self.assertGreaterEqual(out.size, 40_000)
        self.assertTrue(np.isin(out, flat).all())
        out2 = subsample_tokens_by_blocks(flat, 50_000, seed=3, block_tokens=10_000)
        self.assertTrue(np.array_equal(out, out2))
        out3 = subsample_tokens_by_blocks(flat, 50_000, seed=4, block_tokens=10_000)
        self.assertFalse(np.array_equal(out, out3))
        # 上限以上ならそのまま
        small = np.arange(100, dtype=np.int32)
        self.assertTrue(np.array_equal(subsample_tokens_by_blocks(small, 500), small))
        # 0 なら空
        self.assertEqual(subsample_tokens_by_blocks(small, 0).size, 0)

    def test_build_mixed_token_stream_caps_xuexi_share(self):
        tok = build_tiny_tokenizer(vocab_size=160)
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            corpus = td / "corpus.jsonl"
            with open(corpus, "w", encoding="utf-8") as f:
                for i in range(12):
                    f.write(json.dumps({"text": f"日本語の百科事典の記事 {i}。京都の歴史と文化を説明します。"}, ensure_ascii=False) + "\n")
            xuexi = td / "xuexi_clean.jsonl"
            with open(xuexi, "w", encoding="utf-8") as f:
                for i in range(120):
                    f.write(json.dumps({"text": f"## 指示\nこんにちは {i}\n## 回答\n定型応答テキスト {i}。繰り返しの文です。"}, ensure_ascii=False) + "\n")
            flat, info = build_mixed_token_stream(
                [str(corpus), str(xuexi)], tok, parse_mix_spec("xuexi=0.15"),
                bos_id=0, eos_id=1, verbose=False,
            )
            self.assertIsInstance(flat, np.ndarray)
            self.assertEqual(flat.dtype, np.int32)
            shares = {Path(s["path"]).name: s for s in info["sources"]}
            self.assertEqual(shares["corpus.jsonl"]["original_tokens"], shares["corpus.jsonl"]["final_tokens"])
            self.assertLess(shares["xuexi_clean.jsonl"]["final_tokens"],
                            shares["xuexi_clean.jsonl"]["original_tokens"])
            # 0.15 以下 (ブロック境界の切り捨てで少し余裕あり)
            actual_ratio = shares["xuexi_clean.jsonl"]["final_tokens"] / info["total_tokens"]
            self.assertLessEqual(actual_ratio, 0.15 + 1e-3)
            self.assertGreater(actual_ratio, 0.05)
            self.assertEqual(info["total_tokens"], int(flat.size))

    def test_mix_no_matching_pattern_keeps_all(self):
        tok = build_tiny_tokenizer(vocab_size=160)
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            p1 = td / "a.txt"
            p1.write_text("こんにちは。日本の首都は東京です。" * 5, encoding="utf-8")
            p2 = td / "b.txt"
            p2.write_text("京都の四季は美しいです。" * 5, encoding="utf-8")
            flat, info = build_mixed_token_stream(
                [str(p1), str(p2)], tok, parse_mix_spec("nomatch=0.1"), bos_id=0, eos_id=1, verbose=False)
            self.assertEqual(info["total_tokens"], sum(s["original_tokens"] for s in info["sources"]))
            self.assertEqual(int(flat.size), info["total_tokens"])


if __name__ == "__main__":
    unittest.main()
