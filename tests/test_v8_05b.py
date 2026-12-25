"""孤雲LLM v8 (0.25b 主役 / 0.5b 調整 / grad-checkpoint / 省メモリ optimizer /
2 段仕上げ SFT / v8 高密度データ / scale30g ストリーミングシャード) のテスト。"""
from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402


def run(cmd, cwd=None, env=None):
    e = dict(os.environ)
    if env:
        e.update(env)
    return subprocess.run([str(c) for c in cmd], cwd=cwd, env=e, capture_output=True, text=True)


# ---------------------------------------------------------------------------
# 1) 0.25b プリセット / 0.5b 調整 / 理論 VRAM
# ---------------------------------------------------------------------------
class V8PresetAndVRAMTests(unittest.TestCase):
    def test_025b_preset_params_and_validity(self):
        from kouun.config import KouunConfig
        from kouun.model import count_kouun_parameters

        cfg = KouunConfig.from_preset("0.25b")
        self.assertEqual(cfg.name, "0.25b")
        self.assertEqual(cfg.vocab_size, 16384)
        self.assertTrue(cfg.tie_word_embeddings)
        self.assertEqual(cfg.n_layers, 20)
        self.assertEqual(cfg.n_ssm_layers, 15)
        self.assertEqual(cfg.n_attn_layers, 5)
        self.assertEqual((cfg.d_model, cfg.n_q_heads, cfg.n_kv_heads, cfg.head_dim), (768, 12, 3, 64))
        self.assertEqual((cfg.n_routed_experts, cfg.n_shared_experts, cfg.top_k, cfg.expert_ff),
                         (12, 1, 2, 288))
        d = count_kouun_parameters(cfg)
        self.assertGreaterEqual(d["total"], 240e6)
        self.assertLessEqual(d["total"], 270e6)
        self.assertGreaterEqual(d["active"], 90e6)
        self.assertLessEqual(d["active"], 125e6)
        # 既存プリセットの後方互換
        self.assertEqual(KouunConfig.from_preset("0.05b").n_layers, 4)
        self.assertEqual(KouunConfig.from_preset("0.1b").n_layers, 12)
        self.assertEqual(KouunConfig.from_preset("0.05b").vocab_size, 65536)
        c05 = KouunConfig.from_preset("0.5b")
        self.assertEqual(c05.vocab_size, 16384)
        d05 = count_kouun_parameters(c05)
        self.assertGreaterEqual(d05["total"], 450e6)
        self.assertLessEqual(d05["total"], 550e6)
        self.assertGreaterEqual(d05["active"], 190e6)
        self.assertLessEqual(d05["active"], 240e6)

    def test_vram_estimator(self):
        from kouun.config import KouunConfig
        from scripts.vram_estimate import (estimate_vram, recommended_configs,
                                            time_estimate, T4_VRAM_GIB)

        cfg = KouunConfig.from_preset("0.25b")
        good = estimate_vram(cfg, 16, 512, grad_checkpoint=True, optimizer_bits=8)
        self.assertTrue(good["fits_t4"])
        self.assertLess(good["total_gib"], T4_VRAM_GIB * 0.9)
        comp = good["weights_gib"] + good["grads_gib"] + good["optimizer_gib"] + \
            good["activations_gib"] + good["workspace_gib"]
        self.assertAlmostEqual(comp, good["total_gib"], places=6)
        # 勾配チェックポイント無しの mb16 seq512 は T4 に収まらない -> 必要性の裏付け
        bad = estimate_vram(cfg, 16, 512, grad_checkpoint=False, optimizer_bits=8)
        self.assertFalse(bad["fits_t4"])
        self.assertGreater(bad["total_gib"], good["total_gib"])
        # 8bit optimizer は 32bit より小さい
        o32 = estimate_vram(cfg, 8, 256, grad_checkpoint=False, optimizer_bits=32)
        o8 = estimate_vram(cfg, 8, 256, grad_checkpoint=False, optimizer_bits=8)
        self.assertLess(o8["optimizer_gib"], o32["optimizer_gib"])
        rows = recommended_configs()
        self.assertTrue(any(r["preset"] == "0.25b" and r["fits_t4"] for r in rows))
        self.assertTrue(any(r["preset"] == "0.5b" and r["fits_t4"] for r in rows))
        t = time_estimate(30.0)
        self.assertGreater(t["tokens_estimate"], 7e9)
        self.assertLess(t["tokens_estimate"], 12e9)
        self.assertGreater(t["days_range"][1], 3.0)

    def test_eval_windows_file_readable_for_025b_05b(self):
        from kouun.config import KouunConfig
        from kouun.eval_windows import make_eval_windows, save_eval_windows, load_eval_windows
        from tests._common import make_tiny_model

        arr = np.arange(1, 600, dtype=np.int64) % 200 + 4
        ew = make_eval_windows(arr, seq_len=16, batch=2)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "fixed_eval_windows.pt")
            save_eval_windows(path, ew)
            loaded = load_eval_windows(path)
            self.assertEqual(tuple(loaded["ids"].shape), (2, 16))
            for name in ("0.25b", "0.5b"):
                cfg = KouunConfig.from_preset(name)
                self.assertGreaterEqual(cfg.max_seq_len, 16)
            # 窓はモデル非依存でそのまま forward に渡せる (極小モデルで確認)
            model, _ = make_tiny_model(vocab_size=400)
            logits, _ = model(loaded["ids"].to(torch.long), include_mtp=False)
            self.assertEqual(tuple(logits.shape[:2]), (2, 16))


# ---------------------------------------------------------------------------
# 2) Gradient Checkpointing / 省メモリ optimizer / 2 段 SFT パイプライン
# ---------------------------------------------------------------------------
class V8GradientCheckpointTests(unittest.TestCase):
    def test_grad_checkpoint_matches_forward_backward(self):
        from tests._common import make_tiny_model

        model, _ = make_tiny_model(seed=11, vocab_size=128)
        model.train()
        torch.manual_seed(3)
        ids = torch.randint(4, 120, (2, 12))
        labels = torch.randint(4, 120, (2, 12))

        def _loss(gc):
            model.zero_grad(set_to_none=True)
            logits, mtp = model(ids, grad_checkpoint=gc)
            loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)),
                                                     labels[:, 1:].reshape(-1))
            loss.backward()
            grads = [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]
            return logits.detach().clone(), (mtp[0].detach().clone() if torch.is_tensor(mtp) else None), \
                float(loss.detach()), grads

        l0, m0, loss0, g0 = _loss(False)
        l1, m1, loss1, g1 = _loss(True)
        self.assertAlmostEqual(loss0, loss1, places=5)
        self.assertTrue(torch.allclose(l0, l1, atol=1e-5, rtol=1e-4))
        if m0 is not None and m1 is not None:
            self.assertTrue(torch.allclose(m0, m1, atol=1e-5, rtol=1e-4))
        self.assertEqual(len(g0), len(g1))
        for a, b in zip(g0, g1):
            self.assertTrue(torch.allclose(a, b, atol=1e-4, rtol=1e-3))

    def test_low_memory_adamw_updates_and_memory(self):
        from kouun.optim import LowMemoryAdamW

        torch.manual_seed(7)
        base = torch.randn(64, 32)
        torch.manual_seed(21)
        gs = [torch.randn(64, 32) for _ in range(6)]
        results = {}
        refs = {}
        for bits in (16, 8):
            w_ref = torch.nn.Parameter(base.detach().clone())
            opt_ref = torch.optim.AdamW([w_ref], lr=1e-2, betas=(0.9, 0.95), weight_decay=0.0)
            w = torch.nn.Parameter(base.detach().clone())
            opt = LowMemoryAdamW([w], lr=1e-2, betas=(0.9, 0.95), weight_decay=0.0, bits=bits)
            for _ in range(6):
                opt_ref.zero_grad(); w_ref.grad = gs[_].clone(); opt_ref.step()
                opt.zero_grad(); w.grad = gs[_].clone(); opt.step()
            results[bits] = (w.detach(), opt.state_bytes())
            refs[bits] = w_ref.detach()
        self.assertTrue(torch.isfinite(results[8][0]).all())
        self.assertTrue(torch.allclose(results[16][0], refs[16], atol=5e-3))
        self.assertTrue(torch.allclose(results[8][0], refs[8], atol=2e-2))
        self.assertLess(results[8][1]["bytes"], results[16][1]["bytes"])
        # 標準 AdamW (exp_avg + exp_avg_sq を FP32 = 8 B/param) より大幅に軽い
        self.assertLess(results[8][1]["bytes"], 64 * 32 * 8 * 0.4)
        self.assertAlmostEqual(LowMemoryAdamW.bytes_per_param(32), 8.0)
        self.assertAlmostEqual(LowMemoryAdamW.bytes_per_param(16), 4.0)
        self.assertLess(LowMemoryAdamW.bytes_per_param(8), 2.2)

    def test_build_optimizer_optimizer_bits(self):
        from scripts.train import build_optimizer
        from kouun.optim import LowMemoryAdamW
        from tests._common import make_tiny_model

        model, _ = make_tiny_model(seed=1)
        o32 = build_optimizer(model, lr=1e-3, optimizer_bits=32)
        self.assertIsInstance(o32, torch.optim.AdamW)
        o8 = build_optimizer(model, lr=1e-3, optimizer_bits=8)
        self.assertIsInstance(o8, LowMemoryAdamW)
        self.assertEqual(o8.bits, 8)
        o16 = build_optimizer(model, lr=1e-3, optimizer_bits=16)
        self.assertIsInstance(o16, LowMemoryAdamW)
        self.assertEqual(o16.bits, 16)
        # 1 step 回る
        logits, _ = model(torch.randint(4, 100, (1, 8)))
        logits.float().sum().backward()
        o8.step()

    def test_tiny_train_grad_checkpoint_optimizer_bits_and_two_stage_sft(self):
        from tests._common import build_tiny_tokenizer
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            corpus = td / "corpus"
            corpus.mkdir()
            with open(corpus / "a.jsonl", "w", encoding="utf-8") as f:
                for i in range(60):
                    f.write(json.dumps({"text": f"質問{i}は？答え{i}です。京都の四季は美しいです。Python is a language.",
                                        "source": "wiki_ja"}, ensure_ascii=False) + "\n")
            sft = td / "sft.jsonl"
            with open(sft, "w", encoding="utf-8") as f:
                for i in range(40):
                    prio = (i % 2 == 0)
                    f.write(json.dumps({"text": f"## 指示\n{i}+2=\n## 回答\n{i + 2} です。",
                                        "source": "v8_dense_sft", "category": "math_step",
                                        "subcategory": "short_expr", "priority": prio},
                                       ensure_ascii=False) + "\n")
            out = td / "out"
            out.mkdir()
            build_tiny_tokenizer(vocab_size=400, save_path=out / "tokenizer.json")
            res = run([
                sys.executable, str(ROOT / "scripts" / "train.py"),
                "--data", str(corpus), "--tokenizer", str(out / "tokenizer.json"), "--out", str(out),
                "--tiny-model", "--vocab-size", "auto", "--steps", "4", "--seq-len", "16",
                "--micro-batch", "2", "--grad-accum", "1", "--lr", "1e-3",
                "--grad-checkpoint", "--optimizer-bits", "8",
                "--sft-data", str(sft), "--sft-frac", "0.5", "--sft-ratio", "0.5",
                "--sft-final-frac", "0.3", "--sft-dense-ratio", "0.5",
                "--save-every", "0", "--log-every", "1", "--eval-batch", "2", "--save-state", "off",
                "--data-prefetch", "off", "--curriculum", "off", "--difficulty-sampling", "off",
                "--compile", "off", "--ce-mode", "full", "--seed", "3",
            ])
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            log = json.loads((out / "training_log.json").read_text(encoding="utf-8"))
            hp = log["hyperparameters"]
            self.assertTrue(hp["grad_checkpoint"])
            self.assertEqual(hp["optimizer_bits"], 8)
            self.assertAlmostEqual(hp["sft_final_frac"], 0.3)
            self.assertAlmostEqual(hp["sft_dense_ratio"], 0.5)
            self.assertIsNotNone(hp["sft_dense_info"])
            self.assertGreater(hp["sft_dense_info"]["docs"], 0)
            s = log["summary"]
            self.assertTrue(s["grad_checkpoint"])
            self.assertEqual(s["optimizer_bits"], 8)
            self.assertTrue(s["sft_dense_used"])
            self.assertGreaterEqual(s["sft_dense_steps"], 1)
            self.assertTrue(any(r.get("dense_sft_phase") for r in log["rows"]))
            self.assertIn("grad_checkpoint: on", res.stdout)


# ---------------------------------------------------------------------------
# 3) v8 高密度 SFT データ (品質・件数・対比ペア・1+2=・Abstention)
# ---------------------------------------------------------------------------
class V8DenseSFTDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scripts.build_v8_dense_sft import iter_v8_dense_examples
        cls.items = list(iter_v8_dense_examples(weight=1.0))

    def _cats(self):
        cats = {}
        for it in self.items:
            cats[it["category"]] = cats.get(it["category"], 0) + 1
        return cats

    def test_counts_format_priority_and_unique(self):
        # v8.1: abstention を 100〜140 件 (全体の ~2%) に絞り、知識・対話・IT 用語を増厚した
        cats = self._cats()
        self.assertGreaterEqual(cats["knowledge_qa"], 2000)
        self.assertGreaterEqual(cats["math_step"], 1500)
        self.assertGreaterEqual(cats["logic_puzzle"], 400)
        self.assertGreaterEqual(cats["dialogue"], 300)
        self.assertGreaterEqual(cats["abstention"], 100)
        self.assertLessEqual(cats["abstention"], 140)
        self.assertLessEqual(cats["abstention"] / float(len(self.items)), 0.03)
        self.assertGreaterEqual(cats["explain_vs_code"], 150)
        self.assertGreaterEqual(sum(1 for it in self.items if it["priority"]), 4000)
        texts = [it["text"] for it in self.items]
        self.assertEqual(len(texts), len(set(texts)))
        for it in self.items:
            self.assertTrue(it["text"].startswith("## 指示\n") or it["text"].startswith("## Instruction\n"))
            self.assertEqual(it["source"], "v8_dense_sft")
            self.assertIsInstance(it["priority"], bool)
        subs = {}
        for it in self.items:
            subs[it["subcategory"]] = subs.get(it["subcategory"], 0) + 1
        self.assertGreaterEqual(subs.get("capital", 0), 400)
        self.assertGreaterEqual(subs.get("prefecture", 0), 120)
        self.assertGreaterEqual(subs.get("chemistry", 0), 80)
        self.assertGreaterEqual(subs.get("element", 0), 80)
        self.assertGreaterEqual(subs.get("history", 0), 70)
        self.assertGreaterEqual(subs.get("it_term", 0), 90)
        self.assertGreaterEqual(subs.get("short_expr", 0), 550)
        self.assertGreaterEqual(subs.get("sentence_expr", 0), 350)
        self.assertGreaterEqual(subs.get("weekday", 0), 80)

    def test_math_short_expr_and_sentence_accuracy(self):
        texts = {it["text"] for it in self.items}
        self.assertIn("## 指示\n1+2=\n## 回答\n3 です。", texts)
        self.assertIn("## 指示\n3*4=\n## 回答\n12 です。", texts)
        self.assertIn("## 指示\n15 + 27 はいくつですか？\n## 回答\n15 + 27 = 42 です。", texts)
        checked_short = 0
        checked_sent = 0
        for it in self.items:
            if it["category"] != "math_step":
                continue
            m = re.match(r"## 指示\n(.+?)\n## 回答\n(.+)$", it["text"], re.S)
            self.assertIsNotNone(m)
            q, a = m.group(1), m.group(2)
            self.assertNotIn("```", a)
            ms = re.match(r"^(\d+)([+\-*/])(\d+)=$", q)
            if ms and checked_short < 80:
                x, op, y = int(ms.group(1)), ms.group(2), int(ms.group(3))
                expect = {"+": x + y, "-": x - y, "*": x * y, "/": None}[op]
                if op == "/":
                    expect = None
                if expect is not None:
                    self.assertIn(f"{expect} です。", a)
                    checked_short += 1
            mt = re.match(r"^(\d+) \+ (\d+) はいくつですか？$", q)
            if mt and checked_sent < 40:
                self.assertIn(f"= {int(mt.group(1)) + int(mt.group(2))} です。", a)
                checked_sent += 1
        self.assertGreaterEqual(checked_short, 50)
        self.assertGreaterEqual(checked_sent, 20)

    def test_explain_vs_code_contrast_pairs(self):
        exp = [it for it in self.items if it["category"] == "explain_vs_code" and it["subcategory"] == "explain"]
        code = [it for it in self.items if it["category"] == "explain_vs_code" and it["subcategory"] == "code"]
        self.assertGreaterEqual(len(exp), 100)
        self.assertGreaterEqual(len(code), 60)
        for it in exp:
            ans = it["text"].split("## 回答\n")[-1]
            self.assertNotIn("```", ans)       # 説明はコードを書かない
        for it in code:
            ans = it["text"].split("## 回答\n")[-1]
            self.assertIn("```", ans)          # コード依頼はコードで返す
        by_text = {it["text"]: it for it in self.items}
        py_q = "## 指示\nPythonとは？\n## 回答\nPythonは、読みやすく書きやすい文法が特徴のプログラミング言語です。データ分析やAI、Web開発などに使われます。"
        self.assertIn(py_q, by_text)
        html_q = "## 指示\nHTMLとは？\n## 回答\nHTMLは、Webページの構造をタグで記述するマークアップ言語です。見出しや段落、リンク、画像などを表します。"
        self.assertIn(html_q, by_text)
        self.assertIn("## 指示\nHTMLでボタンを作って。\n## 回答\n```html\n<button>クリック</button>\n```\nbuttonタグでボタンを作ります。",
                      by_text)
        # 同じトピックの説明とコード依頼が両方存在する
        self.assertTrue(any("Pythonで" in it["text"] and "コードを書いて" in it["text"] for it in code))

    def test_abstention_patterns_and_short_answers(self):
        abst = [it for it in self.items if it["category"] == "abstention"]
        self.assertGreaterEqual(len(abst), 100)
        self.assertLessEqual(len(abst), 140)
        self.assertTrue(any("ギンガムキャット" in it["text"] for it in abst))
        self.assertTrue(any("2027年のノーベル賞" in it["text"] for it in abst))
        self.assertTrue(any("分かりません。" in it["text"] for it in abst))
        self.assertTrue(any("確認できません" in it["text"] for it in abst))
        self.assertTrue(any("答えられません" in it["text"] for it in abst))
        for it in abst:
            if "## 回答\n" in it["text"]:
                ans = it["text"].split("## 回答\n")[-1]
            else:
                ans = it["text"].split("## Response\n")[-1]
            self.assertLessEqual(len(ans), 60, ans)
            self.assertTrue(("分かりません" in ans or "確認できません" in ans or "答えられません" in ans
                             or "I don't know" in ans or "can't answer" in ans), ans)

    def test_oversampling_weight(self):
        from scripts.build_v8_dense_sft import iter_v8_dense_examples
        w1 = list(iter_v8_dense_examples(weight=1.0))
        w2 = list(iter_v8_dense_examples(weight=2.0))
        self.assertEqual(len(w1), len(self.items))
        p1 = sum(1 for it in w1 if it["priority"])
        p2 = sum(1 for it in w2 if it["priority"])
        self.assertEqual(p2, p1 * 2)
        self.assertEqual(len(w2) - p2, len(w1) - p1)       # 非 priority は変わらない
        w15 = list(iter_v8_dense_examples(weight=1.5))
        self.assertGreater(len(w15), len(w1))
        self.assertLess(len(w15), len(w2))
        again = list(iter_v8_dense_examples(weight=2.0))
        self.assertEqual([x["text"] for x in w2], [x["text"] for x in again])

    def test_build_jsonl_manifest_and_cli(self):
        from scripts.build_v8_dense_sft import build_v8_dense_sft
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "v8.jsonl")
            m = build_v8_dense_sft(out, weight=1.0, verbose=False)
            lines = [json.loads(x) for x in Path(out).read_text(encoding="utf-8").splitlines() if x.strip()]
            self.assertEqual(len(lines), m["total_docs"])
            self.assertEqual(lines[0]["source"], "v8_dense_sft")
            self.assertIsInstance(lines[0]["priority"], bool)
            self.assertTrue(os.path.exists(os.path.join(td, "v8_dense_sft_manifest.json")))
            out2 = os.path.join(td, "dry", "v8.jsonl")
            m2 = build_v8_dense_sft(out2, dry_run=True, verbose=False)
            self.assertFalse(os.path.exists(out2))
            self.assertEqual(m2["total_docs"], m["total_docs"])
        res = run([sys.executable, str(ROOT / "scripts" / "build_v8_dense_sft.py"), "--dry-run",
                   "--v8-dense-weight", "2.0"])
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("v8 dense SFT", res.stdout)
        self.assertIn("explain_vs_code", res.stdout)

    def test_prepare_sft_v8_integration_and_weight(self):
        from scripts.prepare_sft import prepare_sft
        fake = {
            "Takenoko12345678/Japanese-SFT-Tengentoppa-Curated-12K": [
                {"messages": [{"role": "user", "content": "京都は？"},
                              {"role": "assistant", "content": "古い都で寺社が多いです。"}]},
            ],
        }

        def loader(name, config, split):
            return iter(fake.get(name, []))

        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "sft.jsonl")
            m = prepare_sft(out, sources="jp_curated_chat", max_per_source=None, loader=loader,
                            verbose=False, include_practical=False, include_v7_dense=False,
                            include_v8_dense=True, v8_dense_weight=1.0)
            self.assertGreater(m["v8_dense_docs"], 5000)
            self.assertTrue(m["include_v8_dense"])
            rows = [json.loads(x) for x in Path(out).read_text(encoding="utf-8").splitlines() if x.strip()]
            self.assertEqual(len(rows), m["total_docs"])
            v8_rows = [r for r in rows if r["source"] == "v8_dense_sft"]
            self.assertEqual(len(v8_rows), m["v8_dense_docs"])
            self.assertTrue(all("priority" in r for r in v8_rows))
            self.assertTrue(any(r["category"] == "math_step" and "1+2=" in r["text"] for r in v8_rows))
            # weight=2 で priority が 2 倍
            out2 = os.path.join(td, "sft2.jsonl")
            m2 = prepare_sft(out2, sources="jp_curated_chat", max_per_source=None, loader=loader,
                             verbose=False, include_practical=False, include_v7_dense=False,
                             include_v8_dense=True, v8_dense_weight=2.0)
            self.assertGreater(m2["v8_dense_docs"], m["v8_dense_docs"])
            # loader 差し替え時の既定は従来どおり v8 dense を統合しない
            out3 = os.path.join(td, "sft3.jsonl")
            m3 = prepare_sft(out3, sources="jp_curated_chat", max_per_source=None, loader=loader,
                             verbose=False, include_practical=False, include_v7_dense=False)
            self.assertEqual(m3["v8_dense_docs"], 0)
            self.assertFalse(m3["include_v8_dense"])


# ---------------------------------------------------------------------------
# 4) scale30g / ストリーミング・ローリングシャード
# ---------------------------------------------------------------------------
class V8CorpusAndStreamingTests(unittest.TestCase):
    def test_scale30g_profile_and_quality_weights(self):
        from scripts import prepare_corpus as pc
        self.assertIn("scale30g", pc.PROFILES)
        self.assertEqual(pc.PROFILES["scale30g"]["target_mib"], 30.0 * 1024.0)
        self.assertGreater(pc.V8_QUALITY_WEIGHTS["wiki_ja"], pc.V8_QUALITY_WEIGHTS["fineweb_ja"])
        self.assertGreaterEqual(pc.V8_QUALITY_WEIGHTS["jp_qa_reasoning"], 10.0)
        self.assertGreaterEqual(pc.V8_QUALITY_WEIGHTS["jp_curated_chat"], 10.0)
        self.assertGreaterEqual(pc.V8_QUALITY_WEIGHTS["smol_smoltalk"], 10.0)
        self.assertGreaterEqual(pc.V8_QUALITY_WEIGHTS["gsm8k_en"], 3.0)
        # scale30g は V8_QUALITY_WEIGHTS を使う
        plan = pc.build_plan("scale30g", ["wiki_ja", "fineweb_ja", "jp_qa_reasoning"], scale=0.001)
        self.assertAlmostEqual(sum(p["target_bytes"] for p in plan) / pc.MIB, 30.0 * 1024 * 0.001, places=1)
        by = {p["name"]: p for p in plan}
        self.assertGreater(by["wiki_ja"]["target_bytes"], by["fineweb_ja"]["target_bytes"])
        # 明示 weights 上書きが最優先
        plan2 = pc.build_plan("scale30g", ["wiki_ja", "fineweb_ja"], scale=0.001,
                              weights_override={"wiki_ja": 1, "fineweb_ja": 9})
        by2 = {p["name"]: p for p in plan2}
        self.assertGreater(by2["fineweb_ja"]["target_bytes"], by2["wiki_ja"]["target_bytes"])
        # 既存 profile は不変
        self.assertEqual(pc.PROFILES["starter"]["target_mib"], 150.0)
        self.assertEqual(pc.PROFILES["large"]["target_mib"], 2200.0)

    def test_stream_shards_rolling_delete_and_resume(self):
        from scripts.stream_shards import RollingShardManager

        def tok(path):
            with open(path, encoding="utf-8") as f:
                return np.array([len(line.strip()) for line in f], dtype=np.int32)

        with tempfile.TemporaryDirectory() as td:
            mgr = RollingShardManager(td, tokenize_fn=tok, shard_bytes=120, max_disk_bytes=200, verbose=False)
            docs = [f"doc{i} " + "あ" * 30 for i in range(12)]
            made = []

            def on(rec):
                made.append(rec)
                # 生テキストはシャードごとに即削除されている
                self.assertFalse(os.path.exists(os.path.join(td, "raw", f"shard_{rec['id']:06d}.txt")))
                mgr.mark_consumed(rec["id"])

            mgr.run_source("test", iter(docs), on_shard=on)
            self.assertGreaterEqual(len(made), 3)
            self.assertEqual(os.listdir(os.path.join(td, "raw")), [])
            shards = mgr.state["shards"]
            # ローリング削除で古いシャードが消え、最新だけ残る
            self.assertTrue(shards["1"]["deleted"])
            self.assertLessEqual(mgr.disk_usage_bytes(), 200)
            self.assertEqual(len(mgr.pending_shards()), 0)
            # 残っている最新シャードの .npy は読める
            latest = max(made, key=lambda r: r["id"])
            arr = np.load(mgr.shard_token_path(latest["id"]))
            self.assertGreater(arr.size, 0)
            # resume: docs_done までスキップし重複シャードを作らない
            made2 = []

            def on2(rec):
                made2.append(rec)

            mgr.run_source("test", iter(docs), on_shard=on2)
            self.assertEqual(len(made2), 0)
            self.assertEqual(mgr.source_docs_done("test"), len(docs))
            # state.json が保存され読み直せる
            with open(os.path.join(td, "state.json"), encoding="utf-8") as f:
                st = json.load(f)
            self.assertEqual(st["format"], "kouun_stream_shards_v8")
            mgr2 = RollingShardManager(td, tokenize_fn=tok, shard_bytes=120, max_disk_bytes=200, verbose=False)
            self.assertEqual(mgr2.source_docs_done("test"), len(docs))

    def test_stream_shards_dry_run_and_token_shard_loader(self):
        res = run([sys.executable, str(ROOT / "scripts" / "stream_shards.py"), "--profile", "scale30g",
                   "--max-disk-gb", "4", "--shard-mb", "512", "--dry-run"])
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("stream_shards", res.stdout)
        self.assertIn("30.00 GiB", res.stdout)
        self.assertIn("max_disk=4.00 GiB", res.stdout)
        self.assertIn("wiki_ja", res.stdout)
        self.assertIn("jp_qa_reasoning", res.stdout)
        # .npy トークンシャードを train.py が読める
        from kouun.data import token_shards_from_paths
        with tempfile.TemporaryDirectory() as td:
            a = np.array([1, 2, 3, 4, 5], dtype=np.int32)
            b = np.array([6, 7, 8], dtype=np.int32)
            np.save(os.path.join(td, "shard_000001.npy"), a)
            np.save(os.path.join(td, "shard_000002.npy"), b)
            joined = token_shards_from_paths([td])
            self.assertEqual(joined.tolist(), [1, 2, 3, 4, 5, 6, 7, 8])
            self.assertEqual(joined.dtype, np.int32)
            self.assertIsNone(token_shards_from_paths([os.path.join(td, "nonexistent.txt")]))


# ---------------------------------------------------------------------------
# 5) kaggle_train_t4x2.sh の 0.25b / 0.5b / 20分 / 既存互換
# ---------------------------------------------------------------------------
class V8KaggleScriptTests(unittest.TestCase):
    def _copy_script(self, td: Path) -> Path:
        scripts = td / "scripts"
        scripts.mkdir(parents=True, exist_ok=True)
        dst = scripts / "kaggle_train_t4x2.sh"
        shutil.copy(ROOT / "scripts" / "kaggle_train_t4x2.sh", dst)
        dst.chmod(dst.stat().st_mode | stat.S_IXUSR)
        return dst

    def test_025b_dry_run(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            self._copy_script(td)
            res = run(["bash", str(td / "scripts" / "kaggle_train_t4x2.sh"), "--ten-min",
                       "--v8-dense-weight", "2.0", "--dry-run"], cwd=td, env={"MODEL_SIZE": "0.25b"})
            self.assertEqual(res.returncode, 0, res.stderr)
            out = res.stdout
            for needle in (
                "--preset 0.25b", "--micro-batch 12", "--seq-len 256",
                "--optimizer-bits 8", "--dynamic-batch --dynamic-batch-first 8 --dynamic-batch-switch-frac 0.25",
                "--router-bias-schedule linear --router-bias-start-mult 4.0 --router-bias-end-mult 1.0",
                "--lr 8e-4", "--sft-final-frac 0.08",
                "--sft-dense-ratio 0.8", "--sft-dense-abstention-cap 0.04",
                "--weights-profile v8_1", "--include-v8-dense", "--v8-dense-weight 2.0",
                "--save-eval-windows", "mb=12/gc=1", "[v8 0.25b]",
            ):
                self.assertIn(needle, out, needle)
            self.assertIn("--time-limit 600", out)
            # v8.1: 0.25b は grad_checkpoint 既定 OFF (OOM 時のみ自動で ON へ降格)
            self.assertNotIn("--grad-checkpoint", out)

    def test_05b_dry_run(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            self._copy_script(td)
            res = run(["bash", str(td / "scripts" / "kaggle_train_t4x2.sh"), "--ten-min", "--dry-run"],
                      cwd=td, env={"MODEL_SIZE": "0.5b"})
            self.assertEqual(res.returncode, 0, res.stderr)
            out = res.stdout
            for needle in (
                "--preset 0.5b", "--micro-batch 8", "--seq-len 512", "--grad-checkpoint",
                "--optimizer-bits 8", "--dynamic-batch --dynamic-batch-first 4 --dynamic-batch-switch-frac 0.25",
                "--router-bias-schedule linear", "--lr 6e-4", "--sft-final-frac 0.08",
                "mb=4/gc=1", "mb=2/gc=1", "[v8 0.5b]",
            ):
                self.assertIn(needle, out, needle)
            # --model-size の CLI 指定も同じ
            res2 = run(["bash", str(td / "scripts" / "kaggle_train_t4x2.sh"), "--ten-min",
                        "--model-size", "0.5b", "--dry-run"], cwd=td)
            self.assertEqual(res2.returncode, 0, res2.stderr)
            self.assertIn("--preset 0.5b", res2.stdout)
            self.assertIn("--grad-checkpoint", res2.stdout)

    def test_default_and_twenty_min_backward_compat(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            self._copy_script(td)
            res = run(["bash", str(td / "scripts" / "kaggle_train_t4x2.sh"), "--dry-run"], cwd=td)
            self.assertEqual(res.returncode, 0, res.stderr)
            out = res.stdout
            for needle in ("--preset 0.1b", "--micro-batch 32", "--lr 8e-4", "--time-limit 2400",
                           "--boundary-mask auto", "--curriculum auto"):
                self.assertIn(needle, out, needle)
            self.assertNotIn("--grad-checkpoint", out)
            self.assertNotIn("--optimizer-bits", out)
            # 20分プリセット
            res20 = run(["bash", str(td / "scripts" / "kaggle_train_t4x2.sh"), "--twenty-min", "--dry-run"], cwd=td)
            self.assertEqual(res20.returncode, 0, res20.stderr)
            self.assertIn("--time-limit 1200", res20.stdout)
            self.assertIn("--preset 0.1b", res20.stdout)
            # --preset 0.25b (ten-min なし) でも推奨既定
            res025 = run(["bash", str(td / "scripts" / "kaggle_train_t4x2.sh"), "--preset", "0.25b",
                          "--dry-run"], cwd=td)
            self.assertEqual(res025.returncode, 0, res025.stderr)
            for needle in ("--preset 0.25b", "--optimizer-bits 8",
                           "--micro-batch 12", "--seq-len 256",
                           "--dynamic-batch --dynamic-batch-first 8",
                           "corpus_weights_profile=v8_1"):
                self.assertIn(needle, res025.stdout, needle)
            self.assertNotIn("--grad-checkpoint", res025.stdout)


if __name__ == "__main__":
    unittest.main()
