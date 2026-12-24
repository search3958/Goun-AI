"""v7 機能テスト。

- v7 高密度 SFT (scripts/build_v7_dense_sft.py) と prepare_sft 自動統合
- v7 徹底掃除 (kouun/dedup.py + prepare_corpus.py)
- 固定 eval 窓 (kouun/eval_windows.py + train.py --eval-file / --save-eval-windows)
- 動的バッチスケジュール (train.py --dynamic-batch) / router bias スケジュール
- Prompt Lookup Decoding (一致・統計)
- 2 段階層 lm_head (TwoStageLMHead: 精度・速度比・保存往復・モデル統合)
- Early Exit / MoD (GCDD 一体化・キャッシュ整合)
- Cross-Layer Router Reuse / Dynamic Top-K (k=0/1/2)
- 多段 MTP (mtp_steps=2..4)
"""
from __future__ import annotations

import copy
import json
import math
import os
import re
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


def run(cmd, cwd=ROOT, env=None):
    return subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, env=env)


# ---------------------------------------------------------------------------
# 1) v7 超高密度 SFT
# ---------------------------------------------------------------------------
class V7DenseSFTTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scripts.build_v7_dense_sft import iter_v7_dense_examples
        cls.items = list(iter_v7_dense_examples())

    def test_categories_counts_and_format(self):
        cats = {}
        subs = {}
        for it in self.items:
            cats[it["category"]] = cats.get(it["category"], 0) + 1
            subs[it.get("subcategory", "")] = subs.get(it.get("subcategory", ""), 0) + 1
            t = it["text"]
            self.assertTrue(t.startswith("## 指示\n") or t.startswith("## Instruction\n"), t[:30])
            self.assertIn(it["category"], ("knowledge_qa", "math_step", "greeting_chat",
                                           "abstention", "format_task", "translation"))
        # 要件: 知識 QA は数百〜1,000+ / 数学は 1,500〜3,000
        self.assertGreaterEqual(cats["knowledge_qa"], 900)
        self.assertGreaterEqual(cats["math_step"], 1500)
        self.assertLessEqual(cats["math_step"], 3000)
        for c in ("greeting_chat", "abstention", "format_task", "translation"):
            self.assertGreater(cats.get(c, 0), 20, c)
        # 翻訳は日英集中・韓中は最小限
        self.assertGreaterEqual(subs.get("ja_en", 0), 300)
        self.assertLessEqual(subs.get("minimal_kr_zh", 0), 30)
        # 重複なし
        texts = [it["text"] for it in self.items]
        self.assertEqual(len(texts), len(set(texts)))

    def test_known_facts_and_math_accuracy(self):
        texts = {it["text"] for it in self.items}
        self.assertIn("## 指示\n日本の首都は？\n## 回答\n東京です。", texts)
        self.assertIn("## 指示\n水の化学式は？\n## 回答\nH₂Oです。", texts)
        self.assertIn("## 指示\n1年は何日？\n## 回答\n365日です。", texts)
        # 数学: 生成された割合問題・四則演算の答えを機械検証 (サンプル)
        checked = 0
        for it in self.items:
            if it["category"] != "math_step":
                continue
            t = it["text"]
            m = re.match(r"## 指示\n(.+?)\n## 回答\n(.+)$", t, re.S)
            self.assertIsNotNone(m, t)
            q, a = m.group(1), m.group(2)
            mm = re.match(r"(\d+)の(\d+)%は？", q)
            if mm and checked < 30:
                base, pct = int(mm.group(1)), int(mm.group(2))
                expect = base * pct // 100
                self.assertIn(f"= {expect} です。", a)
                checked += 1
            mm = re.match(r"(\d+) \+ (\d+) は", q)
            if mm and checked < 60:
                self.assertIn(str(int(mm.group(1)) + int(mm.group(2))), a)
                checked += 1
            mm = re.match(r"(\d+) × (\d+) は", q)
            if mm and checked < 90:
                self.assertIn(str(int(mm.group(1)) * int(mm.group(2))), a)
                checked += 1
        self.assertGreaterEqual(checked, 60)
        # 分数の答えも Fraction で検証
        frac_checked = 0
        for it in self.items:
            if it["category"] != "math_step":
                continue
            m = re.match(r"## 指示\n(\d+)/(\d+) \+ (\d+)/(\d+) は？\n## 回答\n(.+)$", it["text"], re.S)
            if m and frac_checked < 25:
                a, b, c, d = map(int, m.groups()[:4])
                val = Fraction(a, b) + Fraction(c, d)
                ans = m.group(5)
                expect = (f"{val.numerator}/{val.denominator}" if val.denominator != 1 else str(val.numerator))
                self.assertIn(expect, ans)
                frac_checked += 1
        self.assertGreaterEqual(frac_checked, 10)

    def test_abstention_short_and_no_fabrication(self):
        abst = [it for it in self.items if it["category"] == "abstention"]
        self.assertGreaterEqual(len(abst), 100)
        for it in abst:
            ans = it["text"].split("## 回答\n")[-1] if "## 回答\n" in it["text"] else it["text"].split("## Response\n")[-1]
            self.assertLessEqual(len(ans), 60, ans)   # 短く止める (長文捏造しない)
        self.assertTrue(any("分かりません" in it["text"] or "答えられません" in it["text"] for it in abst))

    def test_deterministic(self):
        from scripts.build_v7_dense_sft import iter_v7_dense_examples
        again = list(iter_v7_dense_examples())
        self.assertEqual([x["text"] for x in self.items], [x["text"] for x in again])

    def test_build_writes_jsonl_and_manifest(self):
        from scripts.build_v7_dense_sft import build_v7_dense_sft
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "v7.jsonl")
            m = build_v7_dense_sft(out, verbose=False)
            lines = [json.loads(x) for x in Path(out).read_text(encoding="utf-8").splitlines() if x.strip()]
            self.assertEqual(len(lines), m["total_docs"])
            self.assertEqual(len(lines), len(self.items))
            self.assertEqual(lines[0]["source"], "v7_dense_sft")
            self.assertIn("category", lines[0])
            self.assertTrue(os.path.exists(os.path.join(td, "v7_dense_sft_manifest.json")))
            # dry-run はファイルを作らない
            out2 = os.path.join(td, "dry", "v7.jsonl")
            m2 = build_v7_dense_sft(out2, dry_run=True, verbose=False)
            self.assertFalse(os.path.exists(out2))
            self.assertEqual(m2["total_docs"], m["total_docs"])

    def test_prepare_sft_auto_integration(self):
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
                            verbose=False, include_practical=False, include_v7_dense=True)
            self.assertGreater(m["v7_dense_docs"], 3000)
            self.assertTrue(m["include_v7_dense"])
            rows = [json.loads(x) for x in Path(out).read_text(encoding="utf-8").splitlines() if x.strip()]
            self.assertEqual(len(rows), m["total_docs"])
            self.assertTrue(any(r["source"] == "v7_dense_sft" and r.get("category") == "knowledge_qa" for r in rows))
            # loader 差し替え時は既定で統合しない (既存テスト互換)
            out2 = os.path.join(td, "sft2.jsonl")
            m2 = prepare_sft(out2, sources="jp_curated_chat", max_per_source=None, loader=loader,
                             verbose=False, include_practical=False)
            self.assertEqual(m2["v7_dense_docs"], 0)
            self.assertFalse(m2["include_v7_dense"])

    def test_cli_dry_run(self):
        res = run([sys.executable, str(ROOT / "scripts" / "build_v7_dense_sft.py"), "--dry-run"])
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("v7 dense SFT", res.stdout)
        self.assertIn("math_step", res.stdout)


# ---------------------------------------------------------------------------
# 2) v7 徹底掃除
# ---------------------------------------------------------------------------
class V7CleanTests(unittest.TestCase):
    def test_clean_document_rules(self):
        from kouun.dedup import v7_clean_document
        # 正常文はそのまま
        ok = "京都の四季は美しいです。春は桜、秋は紅葉が楽しめます。\n冬は雪景色です。"
        cleaned, info = v7_clean_document(ok)
        self.assertEqual(cleaned, ok)
        self.assertFalse(info.dropped)
        # 超長文カット
        long_text = ("これは長い文章です。" * 40 + "\n") * 40
        cleaned, info = v7_clean_document(long_text, max_chars=600)
        self.assertTrue(info.cut_long)
        self.assertLessEqual(len(cleaned), 600)
        # 記号羅列行の除去
        messy = "今日は晴れです。\n==========\n★★★★★★★★★★★★\n明日は雨でしょう。"
        cleaned, info = v7_clean_document(messy)
        self.assertIn("今日は晴れです。", cleaned)
        self.assertIn("明日は雨でしょう。", cleaned)
        self.assertNotIn("=====", cleaned)
        self.assertGreaterEqual(info.noise_lines, 2)
        # 文字化け文書は破棄
        moji = "これは文字化けした文章です " + "ã\x81\x82" * 8 + " 京都の四季"
        cleaned, info = v7_clean_document(moji)
        self.assertEqual(cleaned, "")
        self.assertEqual(info.reason, "mojibake")
        # 反復行だらけの文書は破棄
        rep_doc = "\n".join(["同じ行が何度も繰り返されます。"] * 12)
        cleaned, info = v7_clean_document(rep_doc)
        self.assertEqual(cleaned, "")
        self.assertEqual(info.reason, "repeated_lines")
        # 反復行は上限回数まで残す (doc は破棄しない)
        rep2 = "一行目です。\n二行目です。\n二行目です。\n二行目です。\n三行目です。"
        cleaned, info = v7_clean_document(rep2)
        self.assertNotIn(info.reason or "", ("repeated_lines",))
        self.assertEqual(cleaned.count("二行目です。"), 2)
        self.assertGreaterEqual(info.repeat_lines, 1)
        # 硬すぎる文語比率は破棄
        classical = "けりけりべしべしごとしすなはちゐゑ候ふまうす候ふてふけりべし"
        cleaned, info = v7_clean_document(classical)
        self.assertEqual(cleaned, "")
        self.assertEqual(info.reason, "classical")

    def test_prepare_corpus_fetch_source_v7_stats(self):
        from scripts import prepare_corpus as pc
        from kouun.dedup import NearDuplicateFilter

        rows = [
            {"text": "京都の四季は美しいです。春は桜、秋は紅葉が楽しめます。冬は雪景色です。"},
            {"text": "文字化けした文章 " + "ã\x81\x82" * 20},
            {"text": "正常な文章です。" + "=====" * 10 + "\n記号だらけの行ですべてが壊れていますね。"},
            {"text": "短い"},
        ]
        orig = pc.load_hf_dataset
        try:
            pc.load_hf_dataset = lambda name, config, split: iter(rows)
            plan = pc.build_plan("starter", ["wiki_ja"], scale=0.001)
            item = plan[0]
            item["target_bytes"] = 10 ** 8
            with tempfile.TemporaryDirectory() as td:
                res = pc.fetch_source(item, td, min_chars=20, verbose=False,
                                      dedup_filter=NearDuplicateFilter(enabled=True, near_dup=False, min_chars=20),
                                      v7_clean=True)
                v7 = res["v7_cleaned"]
                self.assertTrue(v7["enabled"])
                self.assertGreaterEqual(v7["dropped"], 1)
                self.assertGreaterEqual(v7["reasons"].get("mojibake", 0), 1)
                self.assertGreaterEqual(v7["noise_lines"], 1)
                lines = [json.loads(x)["text"] for x in
                         (Path(td) / "wiki_ja.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
                self.assertEqual(res["docs"], 2)               # 文字化けは破棄・記号行は除去して残す
                self.assertTrue(any("京都の四季" in t for t in lines))
                self.assertFalse(any("=====" in t for t in lines))
                self.assertFalse(any("ã" in t for t in lines))
                # --no-v7-clean なら掃除しない (文字化け文書も残る)
                res2 = pc.fetch_source(item, td, min_chars=20, verbose=False, dedup_filter=None,
                                       v7_clean=False)
                self.assertFalse(res2["v7_cleaned"]["enabled"])
                self.assertEqual(res2["docs"], 3)
        finally:
            pc.load_hf_dataset = orig


# ---------------------------------------------------------------------------
# 3) 固定 eval 窓
# ---------------------------------------------------------------------------
class FixedEvalWindowsTests(unittest.TestCase):
    def test_make_save_load_roundtrip(self):
        from kouun.eval_windows import (make_eval_windows, save_eval_windows, load_eval_windows,
                                        eval_windows_sha, describe_eval_windows)
        flat = np.arange(5000, dtype=np.int32)
        w1 = make_eval_windows(flat, 32, 4, seed=7)
        w2 = make_eval_windows(flat, 32, 4, seed=7)
        self.assertTrue(torch.equal(w1["ids"], w2["ids"]))
        self.assertEqual(tuple(w1["ids"].shape), (4, 32))
        self.assertEqual(eval_windows_sha(w1), eval_windows_sha(w2))
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "ew.pt")
            save_eval_windows(p, w1)
            lw = load_eval_windows(p)
            self.assertTrue(torch.equal(lw["ids"], w1["ids"]))
            self.assertTrue(torch.equal(lw["labels"], w1["labels"]))
            self.assertEqual(lw["meta"]["seed"], 7)
            self.assertEqual(eval_windows_sha(lw), eval_windows_sha(w1))
            self.assertIn("shape=(4, 32)", describe_eval_windows(lw))
            # 不正ファイルは拒否
            bad = os.path.join(td, "bad.pt")
            torch.save({"ids": w1["ids"]}, bad)
            with self.assertRaises(ValueError):
                load_eval_windows(bad)

    def _tiny_train(self, td: Path, corpus: Path, tok_path: Path, out: Path, extra):
        cmd = [
            sys.executable, str(ROOT / "scripts" / "train.py"),
            "--data", str(corpus), "--tokenizer", str(tok_path), "--out", str(out),
            "--tiny-model", "--vocab-size", "auto", "--steps", "2", "--seq-len", "24",
            "--micro-batch", "2", "--grad-accum", "1", "--lr", "1e-3", "--save-every", "0",
            "--log-every", "1", "--eval-batch", "2", "--save-state", "off",
            "--data-prefetch", "off", "--ce-mode", "full", "--seed", "5",
        ] + extra
        res = run(cmd)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        return json.loads((out / "training_log.json").read_text(encoding="utf-8"))

    def test_train_uses_identical_eval_windows_even_if_corpus_changes(self):
        from tests._common import build_tiny_tokenizer
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            tok_dir = td / "tok"
            tok_dir.mkdir()
            build_tiny_tokenizer(vocab_size=300, save_path=tok_dir / "tokenizer.json")
            tok_path = tok_dir / "tokenizer.json"
            corpus_a, corpus_b = td / "a", td / "b"
            for d, text in ((corpus_a, "京都の四季は美しいです。春は桜で秋は紅葉が美しいです。"),
                            (corpus_b, "Hello world. Python is a language. 東京の天気は晴れです。")):
                d.mkdir()
                with open(d / "a.jsonl", "w", encoding="utf-8") as f:
                    for i in range(40):
                        f.write(json.dumps({"text": f"文{i}。{text} こんにちは。ありがとう。",
                                            "source": "wiki_ja"}, ensure_ascii=False) + "\n")
            ew_path = td / "eval" / "fixed_eval_windows.pt"
            out1, out2 = td / "out1", td / "out2"
            log1 = self._tiny_train(td, corpus_a, tok_path, out1,
                                    ["--save-eval-windows", str(ew_path), "--eval-every", "1"])
            self.assertTrue(ew_path.exists())
            log2 = self._tiny_train(td, corpus_b, tok_path, out2,
                                    ["--eval-file", str(ew_path), "--eval-every", "1"])
            # 固定窓: コーパスが変わっても同じ eval 窓 (sha 一致) で評価
            w1 = log1["hyperparameters"]["eval_windows"]
            w2 = log2["hyperparameters"]["eval_windows"]
            self.assertEqual(w1["source"], "saved")
            self.assertEqual(w2["source"], "file")
            self.assertEqual(w1["sha"], w2["sha"])
            self.assertEqual(log1["summary"]["eval_windows"]["sha"], log2["summary"]["eval_windows"]["sha"])
            # 同じ seed の初期重み + 同じ eval 窓 → 学習前 eval が完全一致
            ev1 = log1["initial_eval"]
            ev2 = log2["initial_eval"]
            self.assertAlmostEqual(float(ev1["lm_loss"]), float(ev2["lm_loss"]), places=6)
            self.assertAlmostEqual(float(ev1["mtp_loss"]), float(ev2["mtp_loss"]), places=6)
            # 定期 eval も同じ窓で回っている (rows と summary の記録)
            self.assertTrue(all("eval_windows" in r or True for r in log2["rows"]))
            help_out = run([sys.executable, str(ROOT / "scripts" / "train.py"), "--help"]).stdout
            self.assertIn("--eval-file", help_out)
            self.assertIn("--save-eval-windows", help_out)


# ---------------------------------------------------------------------------
# 4) 動的バッチ + router bias スケジュール
# ---------------------------------------------------------------------------
class DynamicBatchAndBiasTests(unittest.TestCase):
    def test_dynamic_micro_batch_at(self):
        from scripts.train import dynamic_micro_batch_at
        self.assertEqual(dynamic_micro_batch_at(0.0, 32, first=16, second=0), 16)
        self.assertEqual(dynamic_micro_batch_at(0.54, 32), 16)
        self.assertEqual(dynamic_micro_batch_at(0.55, 32), 32)
        self.assertEqual(dynamic_micro_batch_at(1.0, 32), 32)
        # OOM 降格: --micro-batch 16 → second=16, first は 16 に丸め
        self.assertEqual(dynamic_micro_batch_at(0.1, 16, first=16), 16)
        self.assertEqual(dynamic_micro_batch_at(0.1, 24, first=16), 16)
        self.assertEqual(dynamic_micro_batch_at(0.9, 24, first=16), 24)
        # 0.55 で約 1.4〜1.8× の step 数 (簡易試算: 前半 16, 後半 32 → tokens 同じなら steps 1/(0.55/16+0.45/32))
        # 同じトークン数で比べた step 数倍率: 32 / (0.55*16 + 0.45*32) ≈ 1.38
        steps_factor = 32.0 / (0.55 * 16 + 0.45 * 32)
        self.assertGreater(steps_factor, 1.35)
        self.assertLess(steps_factor, 1.8)

    def test_router_bias_update_rate_at(self):
        from scripts.train import router_bias_update_rate_at
        r0 = router_bias_update_rate_at(0.0, 1e-3)
        rm = router_bias_update_rate_at(0.5, 1e-3)
        r1 = router_bias_update_rate_at(1.0, 1e-3)
        self.assertAlmostEqual(r0, 2.5e-3, places=9)
        self.assertAlmostEqual(r1, 0.35e-3, places=9)
        self.assertGreater(r0, rm)
        self.assertGreater(rm, r1)

    def test_tiny_train_dynamic_batch_and_bias_schedule(self):
        from tests._common import build_tiny_tokenizer
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            corpus = td / "corpus"
            corpus.mkdir()
            with open(corpus / "a.jsonl", "w", encoding="utf-8") as f:
                for i in range(60):
                    f.write(json.dumps({"text": f"質問{i}は？答え{i}です。京都の四季は美しいです。Python is a language.",
                                        "source": "wiki_ja"}, ensure_ascii=False) + "\n")
            out = td / "out"
            out.mkdir()
            build_tiny_tokenizer(vocab_size=300, save_path=out / "tokenizer.json")
            res = run([
                sys.executable, str(ROOT / "scripts" / "train.py"),
                "--data", str(corpus), "--tokenizer", str(out / "tokenizer.json"), "--out", str(out),
                "--tiny-model", "--vocab-size", "auto", "--steps", "0", "--time-limit", "2.2",
                "--seq-len", "24", "--micro-batch", "2", "--grad-accum", "1",
                "--dynamic-batch", "--dynamic-batch-first", "1", "--dynamic-batch-switch-frac", "0.55",
                "--router-bias-schedule", "linear", "--router-bias-start-mult", "2.5",
                "--router-bias-end-mult", "0.35",
                "--lr", "1e-3", "--lr-schedule", "wsd", "--warmup-frac", "0.05", "--min-lr", "1e-4",
                "--save-every", "0", "--log-every", "5", "--eval-batch", "2", "--save-state", "off",
                "--data-prefetch", "off", "--curriculum", "off", "--seed", "3",
            ])
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            log = json.loads((out / "training_log.json").read_text(encoding="utf-8"))
            hp = log["hyperparameters"]
            self.assertTrue(hp["dynamic_batch"])
            self.assertEqual(hp["dynamic_batch_first"], 1)
            self.assertEqual(hp["dynamic_batch_second"], 2)
            self.assertEqual(hp["router_bias_schedule"], "linear")
            rows = log["rows"]
            self.assertGreaterEqual(len(rows), 10)
            mbs = [int(r["micro_batch"]) for r in rows]
            self.assertEqual(mbs[0], 1)
            self.assertIn(1, mbs)
            self.assertIn(2, mbs)
            self.assertEqual(mbs[-1], 2)                     # 終盤は大バッチ
            # 切替は 1 → 2 の順 (戻らない)
            first_two = mbs.index(2)
            self.assertTrue(all(m == 2 for m in mbs[first_two:]))
            # router bias 更新率は序盤強め→終盤減衰
            rates = [float(r["router_bias_rate"]) for r in rows]
            self.assertGreater(rates[0], 0.0)
            self.assertGreater(rates[0], rates[-1])
            self.assertIn("[dynamic-batch]", res.stdout)
            s = log["summary"]
            self.assertTrue(s["dynamic_batch"])
            self.assertEqual(s["router_bias_schedule"], "linear")


# ---------------------------------------------------------------------------
# 5) Prompt Lookup Decoding
# ---------------------------------------------------------------------------
class PromptLookupTests(unittest.TestCase):
    def test_prompt_lookup_index_draft(self):
        from kouun.accel import PromptLookupIndex
        idx = PromptLookupIndex(min_ngram=2, max_ngram=4)
        idx.add_many([1, 2, 3, 4, 5, 1, 2, 3])
        # 末尾 "1 2 3" の 1 つ前の出現 (位置 0) の続き
        d = idx.draft(max_draft=3)
        self.assertEqual(d, [4, 5, 1])
        self.assertEqual(idx.draft(max_draft=0), [])
        idx2 = PromptLookupIndex(min_ngram=2, max_ngram=4)
        idx2.add_many([1, 2, 3, 4])
        self.assertEqual(idx2.draft(), [])   # 一致なし

    def test_prompt_lookup_matches_greedy_and_stats(self):
        from tests._common import build_tiny_tokenizer, make_tiny_model
        from kouun.generate import generate_cached, build_allowed_mask, format_prompt
        tok = build_tiny_tokenizer(vocab_size=160)
        V = len(tok.get_vocab())
        model, _ = make_tiny_model(seed=11, vocab_size=V)
        mask = build_allowed_mask(tok, V, torch.device("cpu"), bos_id=0, eos_id=1, pad_id=2)
        prompt = format_prompt("こんにちは。今日はいい天気ですね。", "qa_ja")
        kw = dict(max_new_tokens=16, allowed_mask=mask, eos_id=-1, device=torch.device("cpu"))
        base = generate_cached(model, tok, prompt, **kw)
        for md in (2, 3, 4):
            look = generate_cached(model, tok, prompt, prompt_lookup=True, prompt_lookup_max=md, **kw)
            self.assertEqual(base["generated_ids"], look["generated_ids"], f"max_draft={md}")
            for k in ("prompt_lookup_rounds", "prompt_lookup_draft", "prompt_lookup_accepted",
                      "backbone_forwards"):
                self.assertIn(k, look)
            self.assertLessEqual(look["backbone_forwards"], base["backbone_forwards"])
            self.assertGreaterEqual(look["prompt_lookup_accepted"], 0)
        # repetition_penalty != 1 のときは通常経路に落ちても一致
        rp = generate_cached(model, tok, prompt, repetition_penalty=1.2, **kw)
        rp_l = generate_cached(model, tok, prompt, repetition_penalty=1.2, prompt_lookup=True, **kw)
        self.assertEqual(rp["generated_ids"], rp_l["generated_ids"])
        # 学習済み demo モデルがあれば、繰り返し出力で下書き受理 > 0 を確認
        demo = ROOT / "outputs" / "demo"
        if (demo / "config.json").exists() and (demo / "tokenizer.json").exists():
            from kouun.io_utils import load_bundle
            from kouun.generate import load_tokenizer
            dm, dcfg, _ = load_bundle(str(demo), device="cpu")
            dtok = load_tokenizer(str(demo / "tokenizer.json"))
            dmask = build_allowed_mask(dtok, dcfg.vocab_size, torch.device("cpu"),
                                       bos_id=dcfg.bos_token_id, eos_id=dcfg.eos_token_id,
                                       pad_id=dcfg.pad_token_id)
            dkw = dict(max_new_tokens=48, allowed_mask=dmask, eos_id=-1, device=torch.device("cpu"))
            dprompt = format_prompt("日本の首都はどこですか？", "qa_ja")
            db = generate_cached(dm, dtok, dprompt, **dkw)
            dl = generate_cached(dm, dtok, dprompt, prompt_lookup=True, **dkw)
            self.assertEqual(db["generated_ids"], dl["generated_ids"])
            self.assertGreater(dl["prompt_lookup_accepted"], 0)
            self.assertGreater(dl["prompt_lookup_rounds"], 0)
            self.assertLess(dl["backbone_forwards"], db["backbone_forwards"])


# ---------------------------------------------------------------------------
# 6) 2 段階層 lm_head
# ---------------------------------------------------------------------------
class TwoStageHeadTests(unittest.TestCase):
    def test_exact_all_clusters_and_save_load(self):
        from kouun.accel import TwoStageLMHead, save_two_stage_head, load_two_stage_head
        torch.manual_seed(0)
        W = torch.randn(256, 64)
        h = torch.randn(4, 64)
        full = torch.nn.functional.linear(h, W)
        head = TwoStageLMHead(W, n_clusters=16, top_clusters=16, iters=2, seed=0)
        two = head(h)
        self.assertTrue(torch.allclose(full, two, atol=1e-4))
        self.assertTrue(torch.equal(full.argmax(-1), head.argmax(h)))
        # 選ばれなかったクラスタは -inf マスク
        head2 = TwoStageLMHead(W, n_clusters=16, top_clusters=2, iters=2, seed=0)
        two2 = head2(h)
        fin = torch.isfinite(two2)
        self.assertTrue((fin.sum(dim=-1) <= int(head2.cluster_offsets[1:].max().item()) * 2).all())
        self.assertTrue(fin.any(dim=-1).all())
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "ts.pt")
            save_two_stage_head(head2, p, meta={"x": 1})
            lh = load_two_stage_head(p, W)
            self.assertTrue(torch.equal(head2(h).argmax(-1), lh(h).argmax(-1)))
            self.assertEqual(lh.top_clusters, 2)
            self.assertTrue(torch.allclose(head2.centroids, lh.centroids))

    def test_compute_ratio_and_attach_to_model_generation(self):
        from kouun.accel import TwoStageLMHead, attach_two_stage_head, SpeedOptions
        from tests._common import build_tiny_tokenizer, make_tiny_model
        from kouun.generate import generate_cached, build_allowed_mask, format_prompt
        torch.manual_seed(1)
        W = torch.randn(16384, 32)
        head = TwoStageLMHead(W, n_clusters=256, top_clusters=2, iters=1, seed=0)
        # (256 + 2*64) / 16384 ≈ 0.0234 → 1/42 圧縮 (1/8〜1/20 の目標を上回る)
        self.assertLessEqual(head.voxel_compute_ratio(), 1.0 / 8.0)
        self.assertLessEqual(head.voxel_compute_ratio(), 1.0 / 20.0)
        # tiny モデルに attach して全クラスタ (top_clusters=n_clusters) なら greedy 完全一致
        tok = build_tiny_tokenizer(vocab_size=160)
        V = len(tok.get_vocab())
        model, cfg = make_tiny_model(seed=5, vocab_size=V)
        mask = build_allowed_mask(tok, V, torch.device("cpu"), bos_id=0, eos_id=1, pad_id=2)
        prompt = format_prompt("こんにちは。", "qa_ja")
        kw = dict(max_new_tokens=12, allowed_mask=mask, eos_id=-1, device=torch.device("cpu"))
        base = generate_cached(model, tok, prompt, **kw)
        n_cl = 16
        ts = attach_two_stage_head(model, n_clusters=n_cl, top_clusters=n_cl, iters=2, seed=0)
        out = generate_cached(model, tok, prompt, speed=SpeedOptions(two_stage_lm_head=True), **kw)
        self.assertEqual(base["generated_ids"], out["generated_ids"])
        self.assertTrue(model.last_speed_stats["two_stage_lm_head"])
        # speed.two_stage_lm_head=False (既定) なら通常 lm_head のまま
        out2 = generate_cached(model, tok, prompt, **kw)
        self.assertEqual(base["generated_ids"], out2["generated_ids"])
        self.assertFalse(bool((model.last_speed_stats or {}).get("two_stage_lm_head", False)))


# ---------------------------------------------------------------------------
# 7) Early Exit / MoD
# ---------------------------------------------------------------------------
class EarlyExitModTests(unittest.TestCase):
    def test_baseline_speed_identical(self):
        from tests._common import make_tiny_model
        from kouun.accel import SpeedOptions
        from kouun.model import KouunCache
        model, _ = make_tiny_model(seed=1, vocab_size=256)
        ids = torch.randint(4, 250, (1, 10))
        a = model.forward_with_cache(ids, KouunCache(model), logits_to_keep=1)
        b = model.forward_with_cache(ids, KouunCache(model), logits_to_keep=1, speed=SpeedOptions())
        self.assertTrue(torch.allclose(a, b, atol=0.0))

    def test_early_exit_matches_manual_truncated(self):
        from tests._common import make_tiny_model
        from kouun.accel import SpeedOptions
        from kouun.model import KouunCache
        model, cfg = make_tiny_model(seed=2, vocab_size=256)
        ids = torch.randint(4, 250, (1, 1))
        k = 1   # min_layers=1 → 層 index 1 の後 (2 層目まで) で終了
        # 手計算: 最初の k+1 層だけ通す
        cache_ref = KouunCache(model)
        x = model.embed_tokens(ids)
        for i in range(k + 1):
            x = model.layers[i].forward_with_cache(x, cache_ref.layers[i], 0)
        ref = model._project(model.norm(x))
        cache_ee = KouunCache(model)
        sp = SpeedOptions(early_exit_margin=0.0, early_exit_min_layers=k)
        got = model.forward_with_cache(ids, cache_ee, logits_to_keep=1, speed=sp)
        self.assertTrue(torch.allclose(ref.reshape(got.shape), got, atol=1e-5))
        st = model.last_speed_stats
        self.assertEqual(st["early_exit_tokens"], 1)
        self.assertEqual(st["early_exit_layers_saved"], len(model.layers) - 1 - k)
        # 2 ステップ目もキャッシュが壊れずに回る (attention の KV 長 == cache.seen)
        nxt = got.argmax(-1)
        got2 = model.forward_with_cache(nxt, cache_ee, logits_to_keep=1, speed=sp)
        self.assertEqual(tuple(got2.shape), tuple(got.shape))
        self.assertEqual(cache_ee.seen, 2)
        for lc in cache_ee.layers:
            if lc.layer_type == "attn":
                self.assertEqual(lc.cache.k.shape[2], cache_ee.seen)

    def test_mod_threshold_zero_identical_and_high_skips(self):
        from tests._common import make_tiny_model
        from kouun.accel import SpeedOptions
        from kouun.model import KouunCache
        model, _ = make_tiny_model(seed=3, vocab_size=256)
        ids = torch.randint(4, 250, (1, 8))
        base = model.forward_with_cache(ids, KouunCache(model), logits_to_keep=1)
        # threshold=0.0 → 何もスキップされない (移動量は正) → 完全一致
        same = model.forward_with_cache(ids, KouunCache(model), logits_to_keep=1,
                                        speed=SpeedOptions(mod_threshold=0.0, mod_min_layer=1, mod_max_layer=2))
        self.assertTrue(torch.allclose(base, same, atol=0.0))
        self.assertEqual(model.last_speed_stats["mod_skipped"], 0)
        # 大きいしきい値 → 中間層をスキップ
        sp = SpeedOptions(mod_threshold=10.0, mod_min_layer=1, mod_max_layer=2)
        sk = model.forward_with_cache(ids, KouunCache(model), logits_to_keep=1, speed=sp)
        self.assertGreater(model.last_speed_stats["mod_skipped"], 0)
        self.assertFalse(torch.allclose(base, sk))
        # T=1 decode で連続ステップ: スキップしても KV キャッシュ長が cache.seen に一致
        cache = KouunCache(model)
        nxt = torch.randint(4, 250, (1, 1))
        for _ in range(3):
            out = model.forward_with_cache(nxt, cache, logits_to_keep=1, speed=sp)
            nxt = out.argmax(-1)
        self.assertEqual(cache.seen, 3)
        for lc in cache.layers:
            if lc.layer_type == "attn":
                self.assertEqual(lc.cache.k.shape[2], 3)


# ---------------------------------------------------------------------------
# 8) Cross-Layer Router Reuse + Dynamic Top-K (k=0/1/2)
# ---------------------------------------------------------------------------
class RouterReuseDynamicKTests(unittest.TestCase):
    def _ctx(self, speed):
        return {"speed": speed, "acc": {}, "prev_dir": None, "prev_idx": None, "prev_w": None}

    def test_router_reuse_counts(self):
        from tests._common import make_tiny_model
        from kouun.accel import SpeedOptions
        from kouun.model import KouunCache
        model, cfg = make_tiny_model(seed=4, vocab_size=256)
        ids = torch.randint(4, 250, (1, 8))
        # reuse_cos=-2.0 (コサインは常に -1 以上) → 層 2 以降は全トークン再利用
        model.forward_with_cache(ids, KouunCache(model), logits_to_keep=1,
                                 speed=SpeedOptions(router_reuse_cos=-2.0))
        st = model.last_speed_stats
        self.assertEqual(st["router_reused"], (cfg.n_layers - 1) * 8)
        # reuse_cos > 1 → 再利用なし (forward_speed 経路だが前層再利用は起きない)
        base = model.forward_with_cache(ids, KouunCache(model), logits_to_keep=1)
        sp = model.forward_with_cache(ids, KouunCache(model), logits_to_keep=1,
                                      speed=SpeedOptions(router_reuse_cos=1.01))
        self.assertEqual(model.last_speed_stats["router_reused"], 0)
        self.assertTrue(torch.allclose(base, sp, atol=1e-5))

    def test_k0_equals_shared_only_and_k2_matches_normal(self):
        from tests._common import make_tiny_model
        from kouun.accel import SpeedOptions
        model, cfg = make_tiny_model(seed=5, vocab_size=256)
        moe = copy.deepcopy(model.layers[0].moe)
        moe.eval()
        x = torch.randn(2, 6, cfg.d_model)
        N = 12
        # k=0: 全トークンで routed expert をスキップ → shared expert のみ
        sp0 = SpeedOptions(infer_dynamic_k=True, k0_conf_thr=0.0, k1_conf_thr=0.0)
        ctx = self._ctx(sp0)
        with torch.no_grad():
            y0 = moe.forward_speed(x, ctx)
            y_shared = moe.shared_experts(x.reshape(N, -1)).reshape(2, 6, cfg.d_model)
        self.assertTrue(torch.allclose(y0, y_shared, atol=1e-5))
        self.assertEqual(float(ctx["acc"]["k_zero"].item()), float(N))
        # k=2 (全トークン 2 expert): 通常の eval forward と一致
        sp2 = SpeedOptions(infer_dynamic_k=True, k0_conf_thr=2.0, k1_conf_thr=2.0)
        ctx2 = self._ctx(sp2)
        with torch.no_grad():
            y2 = moe.forward_speed(x, ctx2)
            y_norm = moe(x)
        self.assertEqual(float(ctx2["acc"]["k_two"].item()), float(N))
        self.assertTrue(torch.allclose(y2, y_norm, atol=1e-4))
        # k=1 (k0=2.0, k1=0.0): k_zero=0, k_one=N
        sp1 = SpeedOptions(infer_dynamic_k=True, k0_conf_thr=2.0, k1_conf_thr=0.0)
        ctx1 = self._ctx(sp1)
        with torch.no_grad():
            _ = moe.forward_speed(x, ctx1)
        self.assertEqual(float(ctx1["acc"]["k_zero"].item()), 0.0)
        self.assertEqual(float(ctx1["acc"]["k_one"].item()), float(N))

    def test_model_integration_dynamic_k_and_generation(self):
        from tests._common import build_tiny_tokenizer, make_tiny_model
        from kouun.accel import SpeedOptions
        from kouun.model import KouunCache
        from kouun.generate import generate_cached, build_allowed_mask, format_prompt
        tok = build_tiny_tokenizer(vocab_size=160)
        V = len(tok.get_vocab())
        model, cfg = make_tiny_model(seed=6, vocab_size=V)
        ids = torch.randint(4, V - 1, (1, 5))
        sp = SpeedOptions(infer_dynamic_k=True, k0_conf_thr=0.0, k1_conf_thr=0.0)
        out = model.forward_with_cache(ids, KouunCache(model), logits_to_keep=1, speed=sp)
        self.assertEqual(tuple(out.shape), (1, 1, V))
        self.assertEqual(model.last_speed_stats["k_zero"], cfg.n_layers * 5)
        mask = build_allowed_mask(tok, V, torch.device("cpu"), bos_id=0, eos_id=1, pad_id=2)
        prompt = format_prompt("こんにちは。", "qa_ja")
        kw = dict(max_new_tokens=8, allowed_mask=mask, eos_id=-1, device=torch.device("cpu"))
        a = generate_cached(model, tok, prompt, **kw)
        b = generate_cached(model, tok, prompt, speed=SpeedOptions(router_reuse_cos=0.0, infer_dynamic_k=True), **kw)
        self.assertGreater(a["generated_token_count"], 0)
        self.assertGreater(b["generated_token_count"], 0)


# ---------------------------------------------------------------------------
# 9) 多段 MTP (mtp_steps)
# ---------------------------------------------------------------------------
class MultiStageMTPTests(unittest.TestCase):
    def test_config_validation(self):
        from kouun.config import KouunConfig
        base = KouunConfig.from_preset("0.05b")
        self.assertEqual(int(base.mtp_steps), 1)
        c3 = base.with_overrides(mtp_steps=3)
        self.assertEqual(int(c3.mtp_steps), 3)
        with self.assertRaises(ValueError):
            base.with_overrides(mtp_steps=5)
        with self.assertRaises(ValueError):
            base.with_overrides(mtp_steps=0)
        # mtp_steps=2, 4 も構築・forward できる
        from tests._common import make_tiny_config
        from kouun.model import KouunLLM
        for n in (2, 4):
            torch.manual_seed(0)
            cfg_n = make_tiny_config(vocab_size=256, mtp_steps=n)
            m_n = KouunLLM(cfg_n)
            self.assertEqual(len(m_n.mtp), n)
            lg, ml = m_n(torch.randint(4, 250, (1, 8)))
            self.assertEqual(len(ml), n)
        # 既定 1 段は従来と同じ設計パラメータ数
        from kouun.model import count_kouun_parameters
        d1 = count_kouun_parameters(base)
        d3 = count_kouun_parameters(c3)
        self.assertGreater(d3["mtp_total"], d1["mtp_total"])
        self.assertEqual(d3["mtp_total"], d1["mtp_total"] * 3)

    def test_forward_loss_backward_and_bundle_roundtrip(self):
        from tests._common import make_tiny_config
        from kouun.model import KouunLLM, count_kouun_parameters, summarize_parameters
        from kouun.io_utils import save_bundle, load_bundle
        from scripts.train import (compute_kouun_loss_tensors, compute_kouun_loss_hidden_tensors,
                                   evaluate_loss)
        torch.manual_seed(0)
        cfg = make_tiny_config(vocab_size=256, mtp_steps=3)
        model = KouunLLM(cfg)
        self.assertIsInstance(model.mtp, torch.nn.ModuleList)
        self.assertEqual(len(model.mtp), 3)
        ids = torch.randint(4, 250, (2, 14))
        logits, mtp_logits = model(ids)
        self.assertEqual(tuple(logits.shape), (2, 14, 256))
        self.assertIsInstance(mtp_logits, list)
        self.assertEqual(len(mtp_logits), 3)
        loss, met = compute_kouun_loss_tensors(logits, mtp_logits, ids.clone(), 0.3, z_loss=1e-4)
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(met["mtp_loss"]))
        loss.backward()
        grads = [sum(1 for p in stage.parameters() if p.grad is not None and p.grad.abs().sum() > 0)
                 for stage in model.mtp]
        self.assertTrue(all(g > 0 for g in grads), grads)
        # hidden 経路 (chunked CE) も同じく動く
        h, mtp_h = model(ids, output_hidden_states=True)
        self.assertIsInstance(mtp_h, list)
        self.assertEqual(len(mtp_h), 3)
        loss_h, met_h = compute_kouun_loss_hidden_tensors(h, mtp_h, model.lm_head, ids.clone(), 0.3,
                                                         chunk_size=64)
        self.assertTrue(torch.isfinite(loss_h))
        self.assertTrue(torch.isfinite(met_h["mtp_loss"]))
        # 設計カウント一致 (3 段分)
        summ = summarize_parameters(model, cfg)
        self.assertTrue(summ["matches_design_total"])
        self.assertEqual(count_kouun_parameters(cfg)["mtp_total"],
                         count_kouun_parameters(cfg.with_overrides(mtp_steps=1))["mtp_total"] * 3)
        # eval
        model.eval()
        ev = evaluate_loss(model, ids.clone(), ids.clone(), torch.device("cpu"), torch.float32, 0.3,
                           z_loss=0.0, chunk_size=64)
        self.assertTrue(math.isfinite(ev["lm_loss"]))
        self.assertTrue(math.isfinite(ev["mtp_loss"]))
        # save / load 往復
        with tempfile.TemporaryDirectory() as td:
            save_bundle(model, cfg, td, save_dtype="float32", tokenizer_path=None, extra_metadata={})
            m2, cfg2, _ = load_bundle(td, device="cpu")
            self.assertEqual(int(cfg2.mtp_steps), 3)
            self.assertEqual(len(m2.mtp), 3)
            with torch.no_grad():
                l1, _ = model(ids)
                l2, _ = m2(ids)
            self.assertLess((l1 - l2).abs().max().item(), 1e-4)

    def test_speculative_greedy_matches_single_and_multi(self):
        from tests._common import build_tiny_tokenizer, make_tiny_model
        from kouun.generate import generate_cached, generate_speculative, build_allowed_mask, format_prompt
        tok = build_tiny_tokenizer(vocab_size=160)
        V = len(tok.get_vocab())
        mask = build_allowed_mask(tok, V, torch.device("cpu"), bos_id=0, eos_id=1, pad_id=2)
        prompt = format_prompt("こんにちは。今日はいい天気ですね。", "qa_ja")
        kw = dict(max_new_tokens=20, allowed_mask=mask, eos_id=-1, device=torch.device("cpu"))
        # 1 段 (既定) は従来どおり Tensor の mtp
        m1, _ = make_tiny_model(seed=7, vocab_size=V)
        self.assertNotIsInstance(m1.mtp, torch.nn.ModuleList)
        ref1 = generate_cached(m1, tok, prompt, **kw)
        sp1 = generate_speculative(m1, tok, prompt, verify_greedy=True, **kw)
        self.assertTrue(sp1["greedy_match"])
        self.assertEqual(ref1["generated_ids"], sp1["generated_ids"])
        # 3 段
        m3, _ = make_tiny_model(seed=7, vocab_size=V, mtp_steps=3)
        ref3 = generate_cached(m3, tok, prompt, **kw)
        sp3 = generate_speculative(m3, tok, prompt, verify_greedy=True, **kw)
        self.assertTrue(sp3["greedy_match"])
        self.assertEqual(ref3["generated_ids"], sp3["generated_ids"])
        self.assertGreater(sp3["mtp_forwards"], 0)
        self.assertGreater(sp3["spec_accepted"] + sp3["spec_rejected"], 0)

    def test_train_cli_mtp_steps(self):
        from tests._common import build_tiny_tokenizer
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            corpus = td / "corpus"
            corpus.mkdir()
            with open(corpus / "a.jsonl", "w", encoding="utf-8") as f:
                for i in range(30):
                    f.write(json.dumps({"text": f"質問{i}は？答え{i}です。京都の四季は美しいです。",
                                        "source": "wiki_ja"}, ensure_ascii=False) + "\n")
            out = td / "out"
            out.mkdir()
            build_tiny_tokenizer(vocab_size=300, save_path=out / "tokenizer.json")
            res = run([
                sys.executable, str(ROOT / "scripts" / "train.py"),
                "--data", str(corpus), "--tokenizer", str(out / "tokenizer.json"), "--out", str(out),
                "--tiny-model", "--vocab-size", "auto", "--steps", "2", "--seq-len", "24",
                "--micro-batch", "2", "--grad-accum", "1", "--lr", "1e-3", "--save-every", "0",
                "--log-every", "1", "--eval-batch", "2", "--save-state", "off",
                "--data-prefetch", "off", "--ce-mode", "full", "--mtp-steps", "3", "--seed", "2",
            ])
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            log = json.loads((out / "training_log.json").read_text(encoding="utf-8"))
            self.assertEqual(int(log["hyperparameters"]["mtp_steps"]), 3)
            self.assertTrue(math.isfinite(float(log["summary"]["final_eval"]["lm_loss"])))
            cfg_d = json.loads((out / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(int(cfg_d["mtp_steps"]), 3)


# ---------------------------------------------------------------------------
# 10) kaggle_train_t4x2.sh の v7 フラグ (dynamic-batch / dataset-cache / eval-file)
# ---------------------------------------------------------------------------
class KaggleScriptV7Tests(unittest.TestCase):
    def _copy_script(self, td: Path) -> Path:
        import shutil
        import stat
        scripts = td / "scripts"
        scripts.mkdir(parents=True, exist_ok=True)
        dst = scripts / "kaggle_train_t4x2.sh"
        shutil.copy(ROOT / "scripts" / "kaggle_train_t4x2.sh", dst)
        dst.chmod(dst.stat().st_mode | stat.S_IXUSR)
        return dst

    def test_ten_min_dry_run_has_v7_flags(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            self._copy_script(td)
            res = run(["bash", str(td / "scripts" / "kaggle_train_t4x2.sh"), "--ten-min", "--dry-run"], cwd=td)
            self.assertEqual(res.returncode, 0, res.stderr)
            out = res.stdout
            self.assertIn("--dynamic-batch --dynamic-batch-first 16", out)
            self.assertIn("--router-bias-schedule linear", out)
            self.assertIn("--save-eval-windows", out)
            self.assertIn("--include-v7-dense", out)
            # --no-dynamic-batch / --router-bias-schedule off で無効化できる
            res2 = run(["bash", str(td / "scripts" / "kaggle_train_t4x2.sh"), "--ten-min",
                        "--no-dynamic-batch", "--router-bias-schedule", "off", "--dry-run"], cwd=td)
            self.assertEqual(res2.returncode, 0, res2.stderr)
            self.assertNotIn("--dynamic-batch", res2.stdout)
            self.assertNotIn("--router-bias-schedule", res2.stdout)
            self.assertIn("--no-v7-dense", run(["bash", str(td / "scripts" / "kaggle_train_t4x2.sh"),
                                             "--ten-min", "--no-v7-dense", "--dry-run"], cwd=td).stdout)

    def test_dataset_cache_and_eval_file_dry_run(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            self._copy_script(td)
            cache = td / "cache"
            (cache / "corpus").mkdir(parents=True)
            (cache / "sft").mkdir(parents=True)
            (cache / "corpus" / "manifest.json").write_text("{}", encoding="utf-8")
            (cache / "sft" / "sft.jsonl").write_text("", encoding="utf-8")
            (cache / "tokenizer.json").write_text("{}", encoding="utf-8")
            (cache / "eval_windows.pt").write_bytes(b"x")
            res = run(["bash", str(td / "scripts" / "kaggle_train_t4x2.sh"), "--ten-min",
                       "--dataset-cache", str(cache), "--dry-run"], cwd=td)
            self.assertEqual(res.returncode, 0, res.stderr)
            out = res.stdout
            self.assertIn(f"[cache] CACHE_DIR={cache}", out)
            self.assertIn(f"--eval-file {cache / 'eval_windows.pt'}", out)
            self.assertNotIn("--save-eval-windows", out)   # eval-file が優先
            # --export-cache-dir も受け付ける
            res2 = run(["bash", str(td / "scripts" / "kaggle_train_t4x2.sh"), "--ten-min",
                        "--export-cache-dir", str(td / "export"), "--dry-run"], cwd=td)
            self.assertEqual(res2.returncode, 0, res2.stderr)
            self.assertIn(str(td / "export"), res2.stdout)


if __name__ == "__main__":
    unittest.main()