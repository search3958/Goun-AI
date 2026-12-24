"""v6 機能テスト。

- Pillar A: 10分プリセット用フラグ (warmup-frac / ema-every / mtp-weight-end / progressive-seqlen /
  selective-loss / difficulty-sampling / data-prefetch / compile fallback・fused AdamW fallback)
  と語彙 fertility スクリプト
- Pillar B: ノイズ除去強化 (AI 自己紹介・過剰謝罪・相槌 / コードヘッダ・ライセンス・migration)、
  実用合成 SFT (自己認識・聞き返し・わからない・説明vsコード・四則演算・翻訳・事実Q&A)、
  新規外部データセット (jp_qa_reasoning / jp_curated_chat / smol_smoltalk / gsm8k_en)
- Pillar C: 5 種 MoE (①Micro-LoRA / ②Split-Dim / ③Dynamic Top-K / ④Shared Bank / ⑤Momentum Router)、
  Mixed INT4、MTP Speculative greedy 一致、ChatSession 多ターンキャッシュ、MLX export/chat ガード
- eval: fixed_eval_suite_v6.json (v5 16 問 + ユーザー実ログ 7 問)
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

import torch  # noqa: E402


def run(cmd, cwd=ROOT):
    return subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)


# ---------------------------------------------------------------------------
# DDP 用 worker (module スコープに置く / mp.spawn で picklable)
# ---------------------------------------------------------------------------
def _ddp_diff_worker(rank: int, world_size: int, init_file: str, out_file: str):
    import numpy as np
    import torch.distributed as dist
    from kouun.data import DifficultyBlockSampler

    dist.init_process_group("gloo", init_method=f"file://{init_file}",
                            rank=rank, world_size=world_size)
    try:
        flat = np.arange(400, dtype=np.int32)
        s = DifficultyBlockSampler(flat, seq_len=8, seed=100 + rank, device="cpu",
                                   repetition_aware=False, gamma=0.5, ema_decay=0.9)
        # 各 rank で別ブロックになるよう rng シードをずらしてサンプル
        s.rng = np.random.default_rng(1000 + rank)
        s._weights = np.full(s.n_blocks, 1.0 / s.n_blocks)
        s._take_blocks = lambda batch_size: np.array([rank * 10 + i for i in range(batch_size)], dtype=np.int64)
        _ids, _labels = s.sample(4, torch.device("cpu"))
        s.update([float(rank + 1)] * 4)
        s.sync_dist(device="cpu")
        torch.save({"ema": torch.tensor(s.loss_ema), "obs": torch.tensor(s.obs_count),
                    "sum": float(s._sum.sum()), "cnt": float(s._cnt.sum())}, f"{out_file}.{rank}")
    finally:
        dist.destroy_process_group()


class _SpawnStub:
    """DifficultyBlockSampler._take_blocks を差し替えても __init__ が壊れないようにする。"""
    pass


# ---------------------------------------------------------------------------
# Pillar A: スケジュール / EMA / Progressive / Selective / Difficulty / prefetch
# ---------------------------------------------------------------------------
class V6ScheduleAndEffTests(unittest.TestCase):
    def test_warmup_frac_lr_short_warmup_and_cooldown(self):
        from scripts.train import lr_at, lr_at_tokens

        base = 1e-3
        # progress 0 → 0, 2% → 2/3*base, 3% 到達で base 付近、終盤は min_lr へ
        lr0 = lr_at(0, 100, base, warmup_steps=0, schedule="wsd", decay_frac=0.35,
                    warmup_frac=0.03, min_lr=1e-4)
        lr1 = lr_at(2, 100, base, warmup_steps=0, schedule="wsd", decay_frac=0.35,
                    warmup_frac=0.03, min_lr=1e-4)
        lr3 = lr_at(3, 100, base, warmup_steps=0, schedule="wsd", decay_frac=0.35,
                    warmup_frac=0.03, min_lr=1e-4)
        lr50 = lr_at(50, 100, base, warmup_steps=0, schedule="wsd", decay_frac=0.35,
                     warmup_frac=0.03, min_lr=1e-4)
        lr99 = lr_at(99, 100, base, warmup_steps=0, schedule="wsd", decay_frac=0.35,
                     warmup_frac=0.03, min_lr=1e-4)
        self.assertAlmostEqual(lr0, 0.0, places=8)
        self.assertGreater(lr1, 0.0)
        self.assertLess(lr1, base)
        self.assertAlmostEqual(lr3, base, places=6)
        self.assertAlmostEqual(lr50, base, places=6)          # 安定区間
        self.assertLess(lr99, base)                            # 終盤 cooldown
        self.assertGreaterEqual(lr99, 1e-4 - 1e-12)
        # token 基準も委譲で同じ値
        tps = 64
        self.assertAlmostEqual(
            lr_at_tokens(3 * tps, 100 * tps, tps, base, 0, schedule="wsd", decay_frac=0.35,
                         warmup_frac=0.03, min_lr=1e-4),
            lr3, places=10)
        # 既定 (warmup_frac=0) は従来通り
        self.assertAlmostEqual(lr_at(9, 100, base, 10, schedule="wsd"), base)

    def test_mtp_weight_end_and_progress_schedule(self):
        from scripts.train import mtp_loss_weight
        self.assertAlmostEqual(mtp_loss_weight(0, 100, 0.3, 0.05), 0.3)
        self.assertAlmostEqual(mtp_loss_weight(99, 100, 0.3, 0.05), 0.05)
        self.assertAlmostEqual(mtp_loss_weight(0, 100, 0.3, 0.05, progress=0.5), 0.175)

    def test_selective_loss_downweights_easy_tokens_and_matches_manual(self):
        from kouun.losses import linear_ce_terms
        from scripts.train import _causal_terms

        torch.manual_seed(0)
        N, D, V = 12, 8, 16
        h = torch.randn(N, D, requires_grad=True)
        head = torch.nn.Linear(D, V, bias=False)
        tgt = torch.randint(0, V, (N,))

        base, _, _, _ = linear_ce_terms(h, head, tgt)
        zero_a, _, _, _ = linear_ce_terms(h, head, tgt, selective_loss_alpha=0.0)
        self.assertAlmostEqual(float(base.detach()), float(zero_a.detach()), places=6)

        alpha = 0.3
        tok_buf = []
        sel, _, _, _ = linear_ce_terms(h, head, tgt, selective_loss_alpha=alpha,
                                       token_ce_out=tok_buf)
        logits = head(h).float()
        ce = torch.nn.functional.cross_entropy(logits, tgt, reduction="none")
        w = 1.0 - alpha * torch.exp(-ce.detach())
        expect = (ce * w).sum() / w.sum()
        self.assertAlmostEqual(float(sel), float(expect), places=5)
        self.assertGreater(float(sel), float(base))      # 簡単トークンの重みを下げると平均は上がる
        self.assertEqual(len(tok_buf), 1)
        self.assertLess((tok_buf[0] - ce.detach()).abs().max().item(), 1e-5)
        sel.backward()
        self.assertTrue(torch.isfinite(h.grad).all().item())

        # chunked でも同じ値
        torch.manual_seed(1)
        h2 = h.detach().clone().requires_grad_(True)
        sel_c, _, _, _ = linear_ce_terms(h2, head, tgt, selective_loss_alpha=alpha, chunk_size=5)
        self.assertAlmostEqual(float(sel_c), float(expect), places=5)

        # logits 経路 (_causal_terms) も同じ定義
        torch.manual_seed(2)
        logits2 = head(torch.randn(2, 4, D)).float().detach().requires_grad_(True)
        labels2 = torch.randint(0, V, (2, 4))
        ce2, _ = _causal_terms(logits2, labels2, selective_loss_alpha=alpha)
        ce_tok = torch.nn.functional.cross_entropy(
            logits2.reshape(-1, V), labels2.reshape(-1), reduction="none")
        w2 = 1.0 - alpha * torch.exp(-ce_tok.detach())
        self.assertAlmostEqual(float(ce2), float((ce_tok * w2).sum() / w2.sum()), places=5)

    def test_difficulty_block_sampler_bias_and_epoch_coverage(self):
        import numpy as np
        from kouun.data import DifficultyBlockSampler

        flat = np.arange(400, dtype=np.int32)
        # i.i.d. 採様: 高 loss のブロック 0 が多く選ばれる
        s = DifficultyBlockSampler(flat, seq_len=8, seed=0, device="cpu",
                                   repetition_aware=False, gamma=1.0, ema_decay=0.5)
        counts = np.zeros(s.n_blocks, dtype=np.int64)
        for _ in range(80):
            ids, labels = s.sample(8, torch.device("cpu"))
            self.assertEqual(tuple(ids.shape), (8, 8))
            self.assertTrue(torch.equal(ids, labels))
            losses = [10.0 if int(b) == 0 else 1.0 for b in s.last_rows]
            s.update(losses)
            for b in s.last_rows:
                counts[int(b)] += 1
        self.assertGreater(counts[0], counts[1:].mean() * 1.3)
        self.assertGreater(s.loss_ema[0], float(s.loss_ema[1:].mean()))
        # repetition_aware: 1 エポック (n_blocks 件) で全ブロックが 1 回ずつ
        s2 = DifficultyBlockSampler(flat, seq_len=8, seed=1, device="cpu",
                                    repetition_aware=True, gamma=0.5)
        seen = []
        for _ in range(3):
            _ids, _ = s2.sample(s2.n_blocks, torch.device("cpu"))
            seen.extend(int(b) for b in s2.last_rows)
        self.assertEqual(len(set(seen[:s2.n_blocks])), s2.n_blocks)
        # set_seq_len で窓長を変えられる
        s2.set_seq_len(16)
        ids, _ = s2.sample(2, torch.device("cpu"))
        self.assertEqual(tuple(ids.shape), (2, 16))
        # 非分散なら sync_dist は 0
        self.assertEqual(s2.sync_dist(device="cpu"), 0)

    def test_difficulty_sampler_ddp_sync_averages_all_ranks(self):
        import torch.multiprocessing as mp

        with tempfile.TemporaryDirectory() as td:
            init_file = os.path.join(td, "init")
            out_file = os.path.join(td, "state")
            mp.spawn(_ddp_diff_worker, args=(2, init_file, out_file), nprocs=2, join=True)
            r0 = torch.load(f"{out_file}.0", weights_only=True)
            r1 = torch.load(f"{out_file}.1", weights_only=True)
        # 全 rank が同じ EMA / 観測数を持つ
        self.assertLess((r0["ema"] - r1["ema"]).abs().max().item(), 1e-6)
        self.assertTrue(torch.equal(r0["obs"], r1["obs"]))
        # rank0 はブロック 0-3 に loss=1, rank1 はブロック 10-13 に loss=2 → 合計 8 件
        self.assertEqual(int(r0["obs"].sum()), 8)
        self.assertEqual(int(r0["obs"][0]), 1)
        self.assertEqual(int(r0["obs"][10]), 1)
        self.assertAlmostEqual(float(r0["ema"][0]), 1.0, places=5)
        self.assertAlmostEqual(float(r0["ema"][10]), 2.0, places=5)
        self.assertAlmostEqual(float(r0["sum"]), 12.0, places=4)   # 4*1 + 4*2

    def test_mixer_difficulty_with_curriculum_and_set_seq_len(self):
        import numpy as np
        from kouun.mixer import AdaptiveMixer

        arrays = {
            "wiki_ja": np.random.default_rng(0).integers(4, 100, 2000).astype(np.int32),
            "oasst_ja": np.random.default_rng(1).integers(4, 100, 2000).astype(np.int32),
        }
        mixer = AdaptiveMixer(arrays, seq_len=16, seed=0, device="cpu", curriculum=True,
                              repetition_aware=True, difficulty_sampling=True,
                              difficulty_gamma=0.5, difficulty_ema=0.9)
        self.assertIn("wiki_ja", mixer.diff_samplers)
        ids, labels = mixer.sample(4, torch.device("cpu"))
        self.assertEqual(tuple(ids.shape), (4, 16))
        self.assertEqual(sum(c for _, c in mixer.last_sample_ranges), 4)
        n = mixer.update_difficulty(torch.tensor([5.0, 5.0, 1.0, 1.0])[:4])
        self.assertEqual(n, 4)
        mixer.apply_curriculum(0.8)
        self.assertEqual(mixer.last_stage, "sft")
        mixer.set_seq_len(24)
        ids2, _ = mixer.sample(2, torch.device("cpu"))
        self.assertEqual(tuple(ids2.shape), (2, 24))
        mixer.sync_difficulty_dist(device="cpu")   # 非分散なら no-op で落ちない

    def test_corpus_sampler_set_seq_len_and_prefetch_sampler(self):
        import numpy as np
        from kouun.data import CorpusSampler, PrefetchSampler

        flat = np.arange(600, dtype=np.int32)
        s = CorpusSampler(flat, seq_len=16, seed=5, device="cpu", repetition_aware=True)
        s.set_seq_len(32)
        ids, labels = s.sample(2, torch.device("cpu"))
        self.assertEqual(tuple(ids.shape), (2, 32))
        pf = PrefetchSampler(s, batch_size=2, device=torch.device("cpu"), depth=2)
        try:
            a, _ = pf.sample(2, torch.device("cpu"))
            b, _ = pf.sample(2, torch.device("cpu"))
            self.assertEqual(tuple(a.shape), (2, 32))
            self.assertEqual(tuple(b.shape), (2, 32))
        finally:
            pf.close()

    def test_fused_adamw_fallback_on_cpu(self):
        from unittest import mock
        from kouun.model import KouunLLM
        from scripts.train import build_optimizer
        from tests._common import make_tiny_config

        import warnings as _warnings
        cfg = make_tiny_config(vocab_size=256)
        torch.manual_seed(0)
        model = KouunLLM(cfg)
        real_adamw = torch.optim.AdamW

        def fake_adamw(*a, **kw):
            if kw.get("fused"):
                raise RuntimeError("fused AdamW is not supported on this device")
            return real_adamw(*a, **kw)

        with mock.patch("torch.optim.AdamW", side_effect=fake_adamw):
            with _warnings.catch_warnings(record=True) as w:
                _warnings.simplefilter("always")
                opt = build_optimizer(model, lr=1e-3, weight_decay=0.0, use_fused=True)
        self.assertFalse(getattr(opt, "_kouun_fused", False))
        self.assertIsInstance(opt, real_adamw)
        self.assertTrue(any("フォールバック" in str(x.message) for x in w))


# ---------------------------------------------------------------------------
# Pillar A: 語彙 fertility スクリプト
# ---------------------------------------------------------------------------
class VocabFertilityTests(unittest.TestCase):
    def test_analyze_and_verdict_with_small_tokenizers(self):
        from scripts.check_vocab_fertility import (
            DEFAULT_SAMPLE_TEXTS, analyze_tokenizer, summarize_vocab_report,
            train_bpe, verdict_16k_vs_8k,
        )
        from tests._common import TINY_TEXT

        texts = ["Hello", "Python", "日本語の首都は東京です"]
        tok_small = train_bpe([TINY_TEXT], vocab_size=260, max_bytes=10 ** 6)
        tok_big = train_bpe([TINY_TEXT], vocab_size=600, max_bytes=10 ** 6)
        r_small = analyze_tokenizer(tok_small, texts)
        r_big = analyze_tokenizer(tok_big, texts)
        self.assertEqual(len(r_small), 3)
        for r in r_small + r_big:
            self.assertEqual(r["n_tokens"], len(r["tokens"]))
            self.assertEqual(r["n_tokens"], len(r["ids"]))
            self.assertGreater(r["chars_per_token"], 0.0)
        s = summarize_vocab_report(r_small)
        self.assertEqual(s["samples"], 3)
        self.assertEqual(s["total_tokens"], sum(r["n_tokens"] for r in r_small))
        v = verdict_16k_vs_8k(r_small, r_big)
        self.assertIn("conclusion", v)
        self.assertIn("recommend_16k_default", v)
        self.assertIn("Hello", DEFAULT_SAMPLE_TEXTS)
        self.assertIn("Python", DEFAULT_SAMPLE_TEXTS)
        self.assertIn("日本語の首都は東京です", DEFAULT_SAMPLE_TEXTS)

    def test_script_help_and_py_compile(self):
        res = run([sys.executable, str(ROOT / "scripts" / "check_vocab_fertility.py"), "--help"])
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("8192", res.stdout)
        res = run([sys.executable, "-m", "py_compile",
                   str(ROOT / "scripts" / "check_vocab_fertility.py")])
        self.assertEqual(res.returncode, 0, res.stderr)


# ---------------------------------------------------------------------------
# Pillar B: ノイズ除去 / 実用 SFT / 新データセット
# ---------------------------------------------------------------------------
class NoiseFilterAndDataTests(unittest.TestCase):
    def test_dialogue_boilerplate_filter(self):
        from kouun.dedup import dialogue_noise_reason, is_noisy_text

        self.assertEqual(dialogue_noise_reason("## 指示\n誰？\n## 回答\n私はオープンアシスタントです。"),
                         "ai_identity")
        self.assertEqual(dialogue_noise_reason("## Instruction\nWho?\n## Response\nAs an AI language model, I can help."),
                         "ai_identity")
        self.assertEqual(dialogue_noise_reason("## Instruction\nX\n## Response\nI'm sorry, but I don't have that information."),
                         "over_apology")
        self.assertEqual(dialogue_noise_reason("## 指示\nX\n## 回答\n申し訳ありませんが、私はその情報を持っていません。"),
                         "over_apology")
        self.assertEqual(dialogue_noise_reason("## 指示\nX\n## 回答\n確かに！それは重要な点です。"), "backchannel")
        self.assertIsNone(dialogue_noise_reason("## 指示\n日本の首都は？\n## 回答\n日本の首都は東京です。"))
        self.assertIsNone(dialogue_noise_reason("## 指示\nPythonとは？\n## 回答\n読みやすさを重視した言語です。"))
        self.assertFalse(is_noisy_text("日本の首都は東京です。京都の四季は美しいです。歴史と文化があります。"))

    def test_code_noise_header_license_migration(self):
        from kouun.dedup import clean_code_text, is_code_migration_noise

        code = ("#!/usr/bin/env python3\n# -*- coding: utf-8 -*-\n# Copyright 2021 Example Corp.\n"
                "# Licensed under the Apache License, Version 2.0\nimport os\n\nprint(os.name)\n")
        cleaned = clean_code_text(code)
        self.assertNotIn("#!/usr/bin/env", cleaned)
        self.assertNotIn("Copyright", cleaned)
        self.assertNotIn("coding: utf-8", cleaned)
        self.assertNotIn("Licensed under", cleaned)
        self.assertIn("import os", cleaned)
        self.assertIn("print(os.name)", cleaned)
        mig = ("from django.db import migrations, models\n\nclass Migration(migrations.Migration):\n"
               "    operations = [migrations.AddField('a', 'b', models.IntegerField())]\n")
        self.assertTrue(is_code_migration_noise(mig))
        self.assertEqual(clean_code_text(mig), "")

    def test_near_duplicate_filter_drops_boilerplate_as_noise(self):
        from kouun.dedup import NearDuplicateFilter

        f = NearDuplicateFilter(enabled=True, near_dup=False, min_chars=16)
        keep, reason = f.accept("## 指示\nあなたは誰？\n## 回答\n私はオープンアシスタントです。よろしくお願いします。")
        self.assertFalse(keep)
        self.assertEqual(reason, "noise")
        keep2, reason2 = f.accept("## 指示\n日本の首都は？\n## 回答\n日本の首都は東京です。四季があります。")
        self.assertTrue(keep2)
        self.assertEqual(reason2, "ok")

    def test_practical_sft_covers_required_behaviors(self):
        from scripts.build_practical_sft import iter_practical_examples

        items = list(iter_practical_examples())
        self.assertGreater(len(items), 150)
        cats = {it["category"] for it in items}
        for c in ("self_identity", "clarifying", "abstention", "explain_vs_code",
                  "explain_vs_code_code", "arithmetic", "translation", "factual_qa"):
            self.assertIn(c, cats)
        by_prompt = {}
        for it in items:
            t = it["text"]
            if "## 指示\n" in t:
                q = t.split("## 指示\n", 1)[1].split("\n## 回答\n", 1)[0]
                a = t.split("\n## 回答\n", 1)[1]
            else:
                q = t.split("## Instruction\n", 1)[1].split("\n## Response\n", 1)[0]
                a = t.split("\n## Response\n", 1)[1]
            by_prompt.setdefault(q.strip(), []).append(a.strip())
            self.assertTrue(t.strip())

        def ans(q):
            self.assertIn(q, by_prompt)
            return by_prompt[q][0]

        self.assertIn("孤雲LLM", ans("あなたは誰？"))
        self.assertIn("孤雲LLM", ans("Who are you?"))
        self.assertIn("どこの国", ans("首都はどこ？"))
        self.assertIn("何について", ans("それは何？"))
        self.assertIn("わかりません", ans("先週の会議の内容は？"))
        self.assertIn("don't know", ans("What is my birthday?"))
        html = ans("HTMLとは？")
        self.assertIn("マークアップ言語", html)
        self.assertNotIn("```", html)
        py = ans("Pythonとは？")
        self.assertIn("プログラミング言語", py)
        self.assertNotIn("```", py)
        code = ans("Pythonで2つの数を足す関数 add を書いてください。")
        self.assertIn("```python", code)
        self.assertIn("def add", code)
        self.assertIn("2", ans("1+1を計算して"))
        self.assertEqual(ans("Hello を日本語で？"), "こんにちは")
        self.assertEqual(ans("英語でこんにちはは？"), "Hello")
        self.assertIn("東京", ans("日本の首都はどこですか？"))
        # 全件にテンプレート形式 (## 指示/## 回答 or ## Instruction/## Response) が付く
        for it in items:
            t = it["text"]
            self.assertTrue(("## 指示\n" in t and "## 回答\n" in t)
                            or ("## Instruction\n" in t and "## Response\n" in t))

    def test_practical_sft_cli_writes_jsonl(self):
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "practical.jsonl")
            res = run([sys.executable, str(ROOT / "scripts" / "build_practical_sft.py"),
                       "--out", out, "--quiet"])
            self.assertEqual(res.returncode, 0, res.stderr)
            lines = [json.loads(x) for x in Path(out).read_text(encoding="utf-8").splitlines() if x.strip()]
            self.assertGreater(len(lines), 150)
            self.assertTrue(all(x.get("source") == "practical_sft" for x in lines))
            self.assertTrue(os.path.exists(os.path.join(td, "practical_sft_manifest.json")))

    def test_prepare_sft_includes_practical_and_filters_noise_and_code_headers(self):
        from scripts.prepare_sft import prepare_sft, sft_texts_from_record, SFT_SOURCES

        # 新規ソースの登録確認 (ライセンス・非 gated 確認済み)
        for name, lic in (("jp_qa_reasoning", "ODC-By 1.0"), ("jp_curated_chat", "CC-BY-4.0"),
                          ("smol_smoltalk", "Apache-2.0"), ("gsm8k_en", "MIT")):
            self.assertIn(name, SFT_SOURCES)
            self.assertEqual(SFT_SOURCES[name]["license"], lic)
        # extractor 単体
        mp = sft_texts_from_record({"messages": [
            {"role": "user", "content": "日本の首都は？"}, {"role": "assistant", "content": "東京です。"}]},
            "messages_pairs")
        self.assertEqual(len(mp), 1)
        self.assertIn("## 指示\n日本の首都は？\n## 回答\n東京です。", mp[0])
        g = sft_texts_from_record({"question": "1+1?", "answer": "1+1 = <<1+1=2>>2\n#### 2"}, "gsm8k")
        self.assertIn("## Instruction\n1+1?\n## Response\n", g[0])
        self.assertNotIn("<<", g[0])
        self.assertNotIn("####", g[0])
        self.assertIn("2", g[0])

        fake = {
            "hotchpotch/japanese-qa-reasoning-100k": [
                {"question": "日本の首都はどこ？", "answer": "東京です。", "reasoning": "..."},
                {"question": "X？", "answer": "申し訳ありませんが、私はその情報を持っていません。詳しくは資料をご覧ください。"},
            ],
            "Takenoko12345678/Japanese-SFT-Tengentoppa-Curated-12K": [
                {"messages": [{"role": "user", "content": "京都の四季は？"},
                              {"role": "assistant", "content": "春は桜、秋は紅葉が美しいです。"}]},
            ],
            "sahil2801/CodeAlpaca-20k": [
                {"instruction": "Show a Python script", "output": "#!/usr/bin/env python3\n# Copyright 2020 X\nprint('hi')"},
            ],
        }

        def loader(name, config, split):
            return iter(fake.get(name, []))

        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "sft.jsonl")
            m = prepare_sft(out, sources="jp_qa_reasoning,jp_curated_chat,code_en,dolly_en",
                            max_per_source=None, loader=loader, verbose=False,
                            include_practical=True)
            rows = [json.loads(x) for x in Path(out).read_text(encoding="utf-8").splitlines() if x.strip()]
            texts = [r["text"] for r in rows]
            self.assertGreater(m["practical_docs"], 150)
            self.assertEqual(m["total_docs"], len(rows))
            # 過剰謝罪はノイズとして落ちる
            self.assertFalse(any("申し訳ありませんが、私はその情報" in t for t in texts))
            # コードヘッダが除去されている
            self.assertTrue(any("print('hi')" in t for t in texts))
            self.assertFalse(any("#!/usr/bin/env" in t for t in texts))
            self.assertFalse(any("Copyright 2020" in t for t in texts))
            # 日本語 QA・チャットが入る
            self.assertTrue(any("東京です。" in t for t in texts))
            self.assertTrue(any("春は桜、秋は紅葉" in t for t in texts))
            # 実用 SFT が自動統合される
            self.assertTrue(any("孤雲LLM" in t and "あなたは誰" in t for t in texts))
            # --no-practical なら入らない
            out2 = os.path.join(td, "noprac.jsonl")
            m2 = prepare_sft(out2, sources="jp_curated_chat", max_per_source=None, loader=loader,
                             verbose=False, include_practical=False)
            texts2 = [json.loads(x)["text"] for x in Path(out2).read_text(encoding="utf-8").splitlines() if x.strip()]
            self.assertFalse(any("あなたは誰" in t for t in texts2))
            self.assertEqual(m2["practical_docs"], 0)
            # CLI --dry-run --include-practical (既定 on)
            res = run([sys.executable, str(ROOT / "scripts" / "prepare_sft.py"), "--dry-run",
                       "--out", os.path.join(td, "cli", "sft.jsonl")])
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("practical_sft", res.stdout)

    def test_prepare_corpus_new_sources_and_extractors(self):
        from scripts.prepare_corpus import (
            SOURCES, _format_gsm8k_text, _format_messages_pairs_text, build_plan,
            parse_weights,
        )
        for name in ("jp_qa_reasoning", "jp_curated_chat", "smol_smoltalk", "gsm8k_en"):
            self.assertIn(name, SOURCES)
            self.assertGreater(SOURCES[name]["weight"], 0.0)
        self.assertEqual(SOURCES["jp_qa_reasoning"]["license"], "ODC-By 1.0")
        self.assertEqual(SOURCES["jp_curated_chat"]["license"], "CC-BY-4.0")
        self.assertIn("gsm8k", SOURCES["gsm8k_en"]["dataset"])
        self.assertEqual(SOURCES["gsm8k_en"]["config"], "main")
        # コード系ソースは生ヘッダ除去フラグ
        for c in ("stack_python", "code_ja", "code_en"):
            self.assertTrue(SOURCES[c].get("clean_code"))
        # extractor
        txt = _format_messages_pairs_text({"messages": [
            {"role": "user", "content": "What is Python?"}, {"role": "assistant", "content": "A language."}]})
        self.assertIn("## Instruction\nWhat is Python?\n## Response\nA language.", txt)
        g = _format_gsm8k_text({"question": "Q?", "answer": "step <<2+2=4>>4\n#### 4"})
        self.assertNotIn("<<", g)
        self.assertIn("The answer is", g)
        # 10分プリセット用の weights 上書きが計画に反映される
        w = parse_weights("wiki_ja=36,fineweb_ja=28,jp_qa_reasoning=12,jp_curated_chat=10,code_ja=5")
        plan = build_plan("starter", ["wiki_ja", "fineweb_ja", "jp_qa_reasoning", "jp_curated_chat",
                                      "code_ja"], scale=0.01, weights_override=w)
        shares = {p["name"]: p["target_bytes"] for p in plan}
        total = sum(shares.values())
        self.assertAlmostEqual(shares["jp_qa_reasoning"] / total, 12 / (36 + 28 + 12 + 10 + 5), places=3)
        # CLI dry-run が通る
        with tempfile.TemporaryDirectory() as td:
            res = run([sys.executable, str(ROOT / "scripts" / "prepare_corpus.py"),
                       "--profile", "starter", "--dry-run", "--out-dir", td,
                       "--weights", "wiki_ja=36,jp_qa_reasoning=12"])
            self.assertEqual(res.returncode, 0, res.stderr)


# ---------------------------------------------------------------------------
# Pillar C: 5 種 MoE
# ---------------------------------------------------------------------------
class FiveMoETests(unittest.TestCase):
    def _tiny(self, **kw):
        from kouun.model import KouunLLM, summarize_parameters
        from tests._common import make_tiny_config
        cfg = make_tiny_config(vocab_size=256, **kw)
        torch.manual_seed(0)
        m = KouunLLM(cfg)
        return m, cfg, summarize_parameters(m, cfg)

    def _fwd_bwd(self, model, cfg):
        ids = torch.randint(4, 256, (2, 16))
        ids[:, 0] = 0
        ids[:, 8] = 0
        doc = (ids == 0).to(torch.int32).cumsum(dim=1)
        model.train()
        out, mtp = model(ids, doc_ids=doc)
        self.assertTrue(torch.isfinite(out).all().item())
        out.float().pow(2).mean().backward()
        for p in model.parameters():
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all().item())
        model.eval()
        with torch.no_grad():
            out2, _ = model(ids, doc_ids=doc)
        self.assertTrue(torch.isfinite(out2).all().item())
        self.assertEqual(model.update_router_bias(1e-3, sync_dist=False), cfg.n_layers)

    def test_01_micro_lora_experts(self):
        from kouun.moe import MicroLoRAMoE
        m, cfg, s = self._tiny(moe_micro_lora=True, moe_micro_lora_experts=16, moe_micro_lora_rank=4)
        moe0 = m.layers[0].moe
        self.assertIsInstance(moe0, MicroLoRAMoE)
        self.assertEqual(tuple(moe0.lora_A.shape), (16, cfg.d_model, 4))
        self.assertEqual(tuple(moe0.lora_B.shape), (16, 4, cfg.d_model))
        self.assertTrue(s["matches_design_total"])
        self.assertTrue(s["matches_design_active"])
        self._fwd_bwd(m, cfg)

    def test_02_split_dim_multi_head_moe(self):
        from kouun.moe import SplitDimMoE
        m, cfg, s = self._tiny(moe_split_heads=2)
        moe0 = m.layers[0].moe
        self.assertIsInstance(moe0, SplitDimMoE)
        self.assertEqual(len(moe0.routers), 2)
        self.assertEqual(len(moe0.experts), 2)
        self.assertEqual(tuple(moe0.routers[0].weight.shape), (cfg.n_routed_experts, cfg.d_model // 2))
        self.assertIsNot(moe0.routers[0], moe0.routers[1])
        # パラメータ数・active は通常 MoE と同等 (FLOPs 同等・ルーター bias 分だけ僅かに増)
        self.assertTrue(s["matches_design_total"])
        self.assertTrue(s["matches_design_active"])
        _m_base, _c_base, s_base = self._tiny()
        self.assertEqual(s["breakdown"]["routed_experts_total"], s_base["breakdown"]["routed_experts_total"])
        self._fwd_bwd(m, cfg)

    def test_03_dynamic_topk_easy_zero_normal_one_hard_two(self):
        from kouun.config import KouunConfig
        from kouun.moe import DeepSeekMoE
        from tests._common import make_tiny_config

        cfg = make_tiny_config(vocab_size=64, n_routed_experts=4, n_expert_groups=2,
                               top_k_groups=2, top_k=2, capacity_factor=None,
                               moe_dynamic_topk=True, moe_dynamic_topk_easy_thr=0.85,
                               moe_dynamic_topk_hard_thr=0.62)
        torch.manual_seed(0)
        moe = DeepSeekMoE(cfg)
        moe.train()
        with torch.no_grad():
            moe.router.weight.zero_()
            # dim0: e0=+5, e1/e2/e3=-5 → w0≈0.993 (easy)
            moe.router.weight[0, 0] = 0.5
            moe.router.weight[1, 0] = -0.5
            moe.router.weight[2, 0] = -0.5
            moe.router.weight[3, 0] = -0.5
            # dim1: e0=e1=0, 他 -5 → w0=0.5 (hard)
            moe.router.weight[2, 1] = -5.0
            moe.router.weight[3, 1] = -5.0
            # dim2: e0=+0.8, e1=-0.8, 他 -5 → w0≈0.69 (normal)
            moe.router.weight[0, 2] = 0.08
            moe.router.weight[1, 2] = -0.08
            moe.router.weight[2, 2] = -0.5
            moe.router.weight[3, 2] = -0.5
        x = torch.zeros(1, 3, 64)
        x[0, 0, 0] = 10.0   # easy
        x[0, 1, 1] = 10.0   # hard
        x[0, 2, 2] = 10.0   # normal
        out = moe(x)
        self.assertTrue(torch.isfinite(out).all().item())
        st = moe.last_dynamic_stats
        self.assertAlmostEqual(float(st["easy_frac"]), 1/3, places=5)
        self.assertAlmostEqual(float(st["normal_frac"]), 1/3, places=5)
        self.assertAlmostEqual(float(st["hard_frac"]), 1/3, places=5)
        # easy=0 expert, normal=1, hard=2 → 合計 active = 3
        self.assertAlmostEqual(float(st["active_experts_per_token"]), 1.0, places=5)
        self.assertEqual(float(moe.last_load_counts.sum()), 3.0)
        out.float().pow(2).mean().backward()
        self.assertIsNotNone(moe.router.weight.grad)
        self.assertTrue(torch.isfinite(moe.router.weight.grad).all().item())
        moe.eval()
        with torch.no_grad():
            out_e = moe(x)
        self.assertTrue(torch.isfinite(out_e).all().item())

    def test_04_cross_layer_shared_expert_bank(self):
        from kouun.model import KouunLLM
        from kouun.io_utils import load_bundle, save_bundle

        m, cfg, s = self._tiny(moe_shared_bank_size=2)
        self.assertIs(m.layers[1].moe.experts, m.layers[0].moe.experts)
        self.assertIs(m.layers[3].moe.experts, m.layers[2].moe.experts)
        self.assertIsNot(m.layers[2].moe.experts, m.layers[0].moe.experts)
        _m2, _c2, s_off = self._tiny()
        self.assertLess(s["total_parameters"], s_off["total_parameters"])
        self.assertTrue(s["matches_design_total"])
        self.assertTrue(s["matches_design_active"])
        self._fwd_bwd(m, cfg)
        # 保存 → 再読込でも共有が維持され、問題なく forward できる
        with tempfile.TemporaryDirectory() as td:
            cfg2 = cfg.with_overrides(vocab_size=256)
            save_bundle(m, cfg2, td, save_dtype="float32")
            lm, _lc, _info = load_bundle(td, device="cpu")
            self.assertIs(lm.layers[1].moe.experts, lm.layers[0].moe.experts)
            lm.eval()
            with torch.no_grad():
                o, _ = lm(torch.tensor([[0, 5, 6, 7, 1]]))
            self.assertTrue(torch.isfinite(o).all().item())

    def test_05_momentum_router_smooths_previous_token_scores(self):
        from kouun.moe import DeepSeekMoE
        from tests._common import make_tiny_config

        def make(seed_mom):
            cfg = make_tiny_config(vocab_size=64, n_routed_experts=4, n_expert_groups=2,
                                   top_k_groups=2, top_k=2, capacity_factor=None,
                                   moe_router_momentum=seed_mom)
            torch.manual_seed(0)
            moe = DeepSeekMoE(cfg)
            with torch.no_grad():
                moe.router.weight.zero_()
                moe.router.weight[0, 0] = 2.0      # dim0 → e0
                moe.router.weight[1, 1] = 2.0      # dim1 → e1
                moe.router.weight[2, 0] = -2.0
                moe.router.weight[3, 0] = -2.0
                moe.router.weight[2, 1] = -2.0
                moe.router.weight[3, 1] = -2.0
            moe.train()
            return moe

        x = torch.zeros(1, 2, 64)
        x[0, 0, 0] = 5.0   # t0 は e0 を好む
        x[0, 1, 1] = 5.0   # t1 は e1 を好む
        m0 = make(0.0)
        m9 = make(0.9)
        _ = m0(x)
        _ = m9(x)
        # momentum なし: t0→e0, t1→e1
        self.assertEqual(int(m0.last_topk_idx[0, 0]), 0)
        self.assertEqual(int(m0.last_topk_idx[1, 0]), 1)
        # momentum 0.9: t1 の選択は直前 t0 の e0 に引き寄せられる
        self.assertEqual(int(m9.last_topk_idx[0, 0]), 0)
        self.assertEqual(int(m9.last_topk_idx[1, 0]), 0)
        # T=1 (decode) は momentum を使わない → 同じ選択
        for mom in (0.0, 0.9):
            mm = make(mom)
            mm.eval()
            with torch.no_grad():
                _ = mm(x[:, 1:2])
            # eval では last_topk_idx を更新しないため、直接 router の結果と一致することを確認
            sc = mm.router.scores(x[:, 1:2].reshape(1, 64))
            idx, _w = mm.router.select_from_scores(sc)
            self.assertEqual(int(idx[0, 0]), 1)
        # 全モデルでも momentum 付き forward/backward が動く
        from kouun.model import KouunLLM
        cfg = make_tiny_config(vocab_size=256, moe_router_momentum=0.5)
        torch.manual_seed(0)
        mdl = KouunLLM(cfg)
        ids = torch.tensor([[0, 5, 6, 7, 8, 1]])
        mdl.train()
        o, _ = mdl(ids)
        o.float().pow(2).mean().backward()
        self.assertTrue(torch.isfinite(o).all().item())

    def test_config_validation_for_v6_flags(self):
        from kouun.config import KouunConfig
        from tests._common import make_tiny_config

        with self.assertRaises(ValueError):
            make_tiny_config(moe_split_heads=3)          # 64 % 3 != 0
        with self.assertRaises(ValueError):
            make_tiny_config(moe_shared_bank_size=3)     # 4 layers % 3 != 0
        with self.assertRaises(ValueError):
            make_tiny_config(moe_router_momentum=1.0)
        with self.assertRaises(ValueError):
            make_tiny_config(moe_dynamic_topk=True, moe_dynamic_topk_easy_thr=0.5,
                             moe_dynamic_topk_hard_thr=0.6)
        with self.assertRaises(ValueError):
            make_tiny_config(compute_controller=True, moe_dynamic_topk=True)
        # 既定は v6 フラグすべて off
        cfg = KouunConfig.from_preset("0.05b")
        self.assertFalse(cfg.moe_micro_lora)
        self.assertEqual(cfg.moe_split_heads, 0)
        self.assertFalse(cfg.moe_dynamic_topk)
        self.assertEqual(cfg.moe_shared_bank_size, 0)
        self.assertEqual(cfg.moe_router_momentum, 0.0)


# ---------------------------------------------------------------------------
# Pillar C: Mixed INT4 / Speculative / ChatSession / MLX guard
# ---------------------------------------------------------------------------
class InferenceV6Tests(unittest.TestCase):
    def test_mixed_fp16_int4_quantize_and_dequantize(self):
        from scripts.quantize_4bit import (
            dequantize_state_dict, quantize_state_dict, quantization_report,
        )
        torch.manual_seed(0)
        sd = {
            "embed_tokens.weight": torch.randn(32, 16),
            "layers.0.mixer.q_proj.weight": torch.randn(16, 16),
            "layers.0.norm1.weight": torch.randn(16),
            "layers.0.moe.router.weight": torch.randn(4, 16),
            "layers.0.moe.router.e_score_correction_bias": torch.zeros(4),
        }
        qsd, meta = quantize_state_dict(sd, group_size=64, mixed_fp16=True)
        self.assertIn("embed_tokens.weight", qsd)
        self.assertEqual(qsd["embed_tokens.weight"].dtype, torch.float16)
        self.assertNotIn("embed_tokens.weight.q4_packed", qsd)
        self.assertNotIn("layers.0.moe.router.weight.q4_packed", qsd)
        self.assertEqual(qsd["layers.0.moe.router.weight"].dtype, torch.float16)
        self.assertEqual(qsd["layers.0.norm1.weight"].dtype, torch.float16)
        self.assertIn("layers.0.mixer.q_proj.weight.q4_packed", qsd)
        self.assertEqual(meta["layers.0.mixer.q_proj.weight"]["group_size"], 64)
        kept = meta["__mixed_fp16_kept__"]
        self.assertIn("embed_tokens.weight", kept)
        self.assertIn("layers.0.moe.router.weight", kept)
        # ルーターの補正バイアスは FP32 維持
        self.assertEqual(qsd["layers.0.moe.router.e_score_correction_bias"].dtype, torch.float32)
        restored = dequantize_state_dict(qsd, meta)
        self.assertEqual(tuple(restored["layers.0.mixer.q_proj.weight"].shape), (16, 16))
        rep = quantization_report(sd, restored, meta)
        self.assertEqual(rep["quantized_tensors"], 1)
        self.assertLess(rep["mean_abs_rel_error"], 0.2)

    def test_quantize_4bit_cli_mixed_fp16_on_bundle(self):
        from kouun.io_utils import save_bundle
        from tests._common import make_tiny_model

        model, cfg = make_tiny_model(seed=3, vocab_size=256)
        with tempfile.TemporaryDirectory() as td:
            save_bundle(model, cfg, td, save_dtype="float16")
            res = run([sys.executable, str(ROOT / "scripts" / "quantize_4bit.py"),
                       "--bundle", td, "--mixed-fp16", "--verify"])
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertIn("mixed-fp16", res.stdout)
            self.assertIn("group_size=64", res.stdout)
            self.assertIn("重みサイズ", res.stdout)
            out_file = os.path.join(td, "model-4bit-mixed-fp16.safetensors")
            self.assertTrue(os.path.exists(out_file))
            from safetensors.torch import load_file
            qsd = load_file(out_file, device="cpu")
            self.assertEqual(qsd["embed_tokens.weight"].dtype, torch.float16)

    def test_speculative_greedy_matches_cached_and_reports_forwards(self):
        from kouun.generate import (
            build_allowed_mask, format_prompt, generate_cached, generate_speculative,
        )
        from tests._common import build_tiny_tokenizer, make_tiny_model

        tok = build_tiny_tokenizer(vocab_size=160)
        vocab = len(tok.get_vocab())
        model, cfg = make_tiny_model(seed=11, vocab_size=vocab)
        mask = build_allowed_mask(tok, cfg.vocab_size, torch.device("cpu"),
                                  bos_id=cfg.bos_token_id, eos_id=cfg.eos_token_id,
                                  pad_id=cfg.pad_token_id)
        kw = dict(max_new_tokens=16, temperature=0, top_p=0.9, top_k=0, repetition_penalty=1.0,
                  seed=None, allowed_mask=mask, device=torch.device("cpu"),
                  bos_id=cfg.bos_token_id, eos_id=cfg.eos_token_id)
        prompt = format_prompt("こんにちは。", "qa_ja")
        normal = generate_cached(model, tok, prompt, **kw)
        spec = generate_speculative(model, tok, prompt, verify_greedy=True, **kw)
        self.assertTrue(spec["greedy_match"])
        self.assertEqual(normal["generated_ids"], spec["generated_ids"])
        self.assertEqual(normal["generated_text"], spec["generated_text"])
        self.assertIn("backbone_forwards", spec)
        self.assertIn("mtp_forwards", spec)
        # v6 fast greedy は host 同期 1 回
        self.assertEqual(normal.get("decode_syncs"), 1)

    def test_chat_session_reuses_cache_and_matches_full_context(self):
        from kouun.generate import (
            ChatSession, build_allowed_mask, format_prompt, generate_cached,
        )
        from tests._common import build_tiny_tokenizer, make_tiny_model

        tok = build_tiny_tokenizer(vocab_size=160)
        vocab = len(tok.get_vocab())
        model, cfg = make_tiny_model(seed=11, vocab_size=vocab)
        device = torch.device("cpu")
        mask = build_allowed_mask(tok, cfg.vocab_size, device, bos_id=cfg.bos_token_id,
                                  eos_id=cfg.eos_token_id, pad_id=cfg.pad_token_id)
        sess = ChatSession(model, tok, device=device, allowed_mask=mask,
                           bos_id=cfg.bos_token_id, eos_id=cfg.eos_token_id)
        kw = dict(temperature=0.0, top_p=0.9, top_k=0, repetition_penalty=1.0, seed=None,
                  stop_strings=None)
        t1 = format_prompt("こんにちは。", "qa_ja")
        t2 = format_prompt("日本の首都は？", "qa_ja")
        r1 = sess.generate_turn(t1, max_new_tokens=0, **kw)
        self.assertEqual(r1["generated_token_count"], 0)
        self.assertTrue(r1["cache_reset"])
        # 2 ターン目: 前回の prompt トークンを再利用して差分だけ feed する
        r2 = sess.generate_turn(t2, max_new_tokens=8, **kw)
        self.assertGreater(r2["cache_reused_tokens"], 0)
        self.assertFalse(r2["cache_reset"])
        self.assertEqual(sess.turn, 2)
        # 全履歴を一括で feed した場合と完全一致 (greedy)
        ctx2 = t1 + "\n" + t2
        ref = generate_cached(model, tok, ctx2, max_new_tokens=8, temperature=0.0, top_p=0.9,
                              top_k=0, repetition_penalty=1.0, seed=None, stop_strings=None,
                              allowed_mask=mask, device=device, bos_id=cfg.bos_token_id,
                              eos_id=cfg.eos_token_id)
        self.assertEqual(ref["generated_ids"], r2["generated_ids"])
        # 回答が非空のターンのあとも、次のターンは全履歴と一致する (prefix 不一致なら自動リセット)
        sess.reset()
        ta = sess.generate_turn(format_prompt("京都の四季は？", "qa_ja"), max_new_tokens=6, **kw)
        tb = sess.generate_turn(format_prompt("東京は？", "qa_ja"), max_new_tokens=6, **kw)
        ctx_b = format_prompt("京都の四季は？", "qa_ja") + ta["generated_text"] + "\n" + \
            format_prompt("東京は？", "qa_ja")
        ref_b = generate_cached(model, tok, ctx_b, max_new_tokens=6, temperature=0.0, top_p=0.9,
                                top_k=0, repetition_penalty=1.0, seed=None, stop_strings=None,
                                allowed_mask=mask, device=device, bos_id=cfg.bos_token_id,
                                eos_id=cfg.eos_token_id)
        self.assertEqual(ref_b["generated_ids"], tb["generated_ids"])

    def test_export_mlx_converts_bundle_and_quantize_guard(self):
        from kouun.io_utils import save_bundle
        from kouun.mlx_model import MLX_AVAILABLE
        from tests._common import make_tiny_model

        model, cfg = make_tiny_model(seed=4, vocab_size=256)
        with tempfile.TemporaryDirectory() as td:
            bundle = os.path.join(td, "bundle")
            mlx_out = os.path.join(td, "mlx")
            save_bundle(model, cfg, bundle, save_dtype="float16")
            # 量子化なし変換 (MLX 未導入でも動く)
            res = run([sys.executable, str(ROOT / "scripts" / "export_mlx.py"),
                       "--bundle", bundle, "--out", mlx_out, "--dtype", "float16"])
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertIn("ok=True", res.stdout)
            for fn in ("model.safetensors", "config.json", "mlx_metadata.json"):
                self.assertTrue(os.path.exists(os.path.join(mlx_out, fn)), fn)
            meta = json.loads(Path(mlx_out, "mlx_metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["format"], "mlx")
            self.assertIsNone(meta["quantization"])
            from safetensors.torch import load_file
            w = load_file(os.path.join(mlx_out, "model.safetensors"), device="cpu")
            self.assertNotIn("lm_head.weight", w)
            self.assertEqual(w["embed_tokens.weight"].dtype, torch.float16)
            # INT4 変換は MLX 未導入なら明快な案内で exit 2
            out_q = os.path.join(td, "mlx-int4")
            res_q = run([sys.executable, str(ROOT / "scripts" / "export_mlx.py"),
                         "--bundle", bundle, "--out", out_q, "--quantize", "int4"])
            if not MLX_AVAILABLE:
                self.assertEqual(res_q.returncode, 2)
                self.assertIn("pip install mlx", res_q.stderr)
                self.assertIn("Apple Silicon", res_q.stderr)
            # chat_mlx も MLX 未導入なら exit 2 + 案内
            res_c = run([sys.executable, str(ROOT / "scripts" / "chat_mlx.py"),
                         "--bundle", mlx_out, "--prompt", "こんにちは"])
            if not MLX_AVAILABLE:
                self.assertEqual(res_c.returncode, 2)
                self.assertIn("pip install mlx", res_c.stderr)
                self.assertIn("Apple Silicon", res_c.stderr)
            res_help = run([sys.executable, str(ROOT / "scripts" / "chat_mlx.py"), "--help"])
            self.assertEqual(res_help.returncode, 0, res_help.stderr)


# ---------------------------------------------------------------------------
# 学習ループ統合 (v6 フラグ一括) + eval v6 スイート
# ---------------------------------------------------------------------------
class V6TrainingIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.TemporaryDirectory()
        td = Path(cls.td.name)
        cls.corpus = td / "corpus"
        cls.corpus.mkdir()
        with open(cls.corpus / "a.jsonl", "w", encoding="utf-8") as f:
            for i in range(40):
                f.write(json.dumps({
                    "text": f"日本語の百科事典の記事 {i}。京都の歴史と文化について説明します。四季は美しいです。Python is a language.",
                    "source": "wiki_ja"}, ensure_ascii=False) + "\n")
        cls.tok_dir = td / "tok"
        cls.tok_dir.mkdir()
        res = run([sys.executable, str(ROOT / "scripts" / "train_tokenizer.py"),
                   "--data", str(cls.corpus), "--out", str(cls.tok_dir / "tokenizer.json"),
                   "--vocab-size", "300"])
        if res.returncode != 0:
            raise RuntimeError(res.stdout + res.stderr)

    @classmethod
    def tearDownClass(cls):
        cls.td.cleanup()

    def test_tiny_train_with_all_v6_flags(self):
        td = Path(self.td.name)
        out = td / "out_v6"
        out.mkdir()
        res = run([
            sys.executable, str(ROOT / "scripts" / "train.py"),
            "--data", str(self.corpus), "--tokenizer", str(self.tok_dir / "tokenizer.json"),
            "--out", str(out), "--tiny-model", "--vocab-size", "auto",
            "--steps", "6", "--seq-len", "32", "--micro-batch", "2", "--grad-accum", "1",
            "--lr", "1e-3", "--save-every", "0", "--log-every", "1",
            "--ema", "--ema-decay", "0.9", "--ema-start-frac", "0.2", "--ema-every", "2",
            "--warmup-frac", "0.2", "--mtp-weight-end", "0.05",
            "--progressive-seqlen", "16,24,32", "--selective-loss-alpha", "0.2",
            "--difficulty-sampling", "auto", "--data-prefetch", "off",
            "--compile", "auto", "--seed", "3",
        ])
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        log = json.loads((out / "training_log.json").read_text(encoding="utf-8"))
        hp = log["hyperparameters"]
        self.assertEqual(hp["warmup_frac"], 0.2)
        self.assertEqual(hp["ema_every"], 2)
        self.assertAlmostEqual(hp["mtp_weight_end"], 0.05, places=6)
        self.assertEqual(hp["progressive_seqlen"], [16, 24, 32])
        self.assertEqual(hp["selective_loss_alpha"], 0.2)
        self.assertEqual(hp["difficulty_sampling"], "auto")
        self.assertFalse(hp["data_prefetch"])
        rows = log["rows"]
        self.assertEqual(len(rows), 6)
        self.assertEqual([r["seq_len"] for r in rows], [16, 16, 24, 24, 32, 32])
        # tokens_seen は実際の seq_len に追従 (2 * sum(seq_len) = 288)
        self.assertEqual(rows[-1]["tokens_seen"], 2 * (16 + 16 + 24 + 24 + 32 + 32))
        self.assertAlmostEqual(rows[0]["mtp_weight"], 0.3, places=5)
        self.assertAlmostEqual(rows[-1]["mtp_weight"], 0.05, places=5)
        # warmup_frac: step0 は base 未満、中央は base に近い
        self.assertLess(rows[0]["lr"], 1e-3)
        self.assertGreater(max(r["lr"] for r in rows), 5e-4)
        s = log["summary"]
        self.assertEqual(s["difficulty_sampling"], True)
        self.assertEqual(s["ema_every"], 2)
        self.assertIn(s["selected_weights"], ("ema", "raw"))
        self.assertGreaterEqual(s["ema_updates"], 1)
        self.assertLessEqual(s["ema_updates"], 3)
        self.assertIn("compile_active", s)

    def test_tiny_train_prefetch_on_and_compile_skip_log(self):
        td = Path(self.td.name)
        out = td / "out_pf"
        out.mkdir()
        res = run([
            sys.executable, str(ROOT / "scripts" / "train.py"),
            "--data", str(self.corpus), "--tokenizer", str(self.tok_dir / "tokenizer.json"),
            "--out", str(out), "--tiny-model", "--vocab-size", "auto",
            "--steps", "2", "--seq-len", "24", "--micro-batch", "2",
            "--warmup-steps", "1", "--lr", "1e-3", "--save-every", "0", "--log-every", "1",
            "--data-prefetch", "on", "--compile", "auto", "--seed", "5",
        ])
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("data-prefetch : on", res.stdout)
        self.assertIn("[compile] スキップ", res.stdout)
        log = json.loads((out / "training_log.json").read_text(encoding="utf-8"))
        self.assertTrue(log["hyperparameters"]["data_prefetch"])
        self.assertTrue(all(r.get("loss") is not None for r in log["rows"]))

    def test_eval_suite_v6_contains_user_log_questions(self):
        from scripts.eval_suite import load_suite

        suite = load_suite(str(ROOT / "eval" / "fixed_eval_suite_v6.json"))
        items = suite["items"]
        self.assertEqual(len(items), 23)
        prompts = {it["prompt"] for it in items}
        for q in ("首都はどこ？", "HTMLとは", "Pythonとは", "1+1を計算して",
                  "Hello を日本語で？", "英語でこんにちはは？", "あなたは誰？"):
            self.assertIn(q, prompts)
        ids = [it["id"] for it in items]
        self.assertEqual(len(ids), len(set(ids)))
        # 元の v5 16 問も残っている
        v5 = load_suite(str(ROOT / "eval" / "fixed_eval_suite.json"))
        self.assertGreaterEqual(len(items), len(v5["items"]))
        for it in v5["items"]:
            self.assertIn(it["id"], ids)
        self.assertEqual(suite.get("version"), 2)


if __name__ == "__main__":
    unittest.main()
