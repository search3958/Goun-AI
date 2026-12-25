"""孤雲LLM v8.1 (「分かりません」過剰根治・知識増厚・0.25B 高速化・バグ修正) のテスト。

対象:
  1. build_v8_dense_sft.py : abstention 100〜140 件・知識/対話/IT 用語/言い換え増厚・回帰プロンプト
  2. prepare_sft.py        : --max-per-source が合成 SFT を打ち切らないバグ修正 + --max-synthetic-per-source
  3. prepare_corpus.py     : weights-profile v8_1 (知識密度強化バランス)
  4. train.py              : abstention 上限キャップ (cap_abstention_ratio / filter_dense_sft_texts /
                             --sft-dense-abstention-cap)
  5. eval_suite.py         : false_abstention_rate 計算 + 回帰スイート JSON
  6. kaggle_train_t4x2.sh  : 0.25b v8.1 既定 (gc OFF / seq256 / mb12 / router bias 4→1 / OOM gc フォールバック)
"""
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
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def run(cmd, cwd=None, env=None):
    e = dict(os.environ)
    if env:
        e.update(env)
    return subprocess.run([str(c) for c in cmd], cwd=cwd, env=e, capture_output=True, text=True)


def _answer_of(text: str) -> str:
    for m in ("## 回答\n", "## Response\n"):
        if m in text:
            return text.split(m)[-1]
    return text


# ---------------------------------------------------------------------------
# 1) v8.1 高密度 SFT データ (abstention 削減・知識/対話/用語増厚)
# ---------------------------------------------------------------------------
class V81DenseSFTDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scripts.build_v8_dense_sft import iter_v8_dense_examples
        cls.items = list(iter_v8_dense_examples(weight=1.0))

    def _cats(self):
        cats = {}
        for it in self.items:
            cats[it["category"]] = cats.get(it["category"], 0) + 1
        return cats

    def _find(self, question: str):
        """完全一致 (日本語 qa / 英語 Instruction の両方) のレコードを返す。"""
        hits = []
        for it in self.items:
            t = it["text"]
            if t.startswith("## 指示\n" + question + "\n## 回答\n") or \
                    t.startswith("## Instruction\n" + question + "\n## Response\n"):
                hits.append(it)
        return hits

    def test_abstention_ratio_is_capped(self):
        cats = self._cats()
        self.assertGreaterEqual(cats["abstention"], 100)
        self.assertLessEqual(cats["abstention"], 140)
        self.assertLessEqual(cats["abstention"] / float(len(self.items)), 0.03)
        # v8 (786 件) から大幅減、知識と対話は増
        self.assertGreaterEqual(cats["knowledge_qa"], 2000)
        self.assertGreaterEqual(cats["dialogue"], 300)
        self.assertGreaterEqual(cats["explain_vs_code"], 400)

    def test_only_truly_unanswerable_questions_answer_dont_know(self):
        abst = [it for it in self.items if it["category"] == "abstention"]
        for it in abst:
            ans = _answer_of(it["text"])
            self.assertTrue(("分かりません" in ans or "確認できません" in ans or "答えられません" in ans
                             or "I don't know" in ans or "can't answer" in ans), ans)
            self.assertLessEqual(len(ans), 60, ans)
        # 普通の質問・挨拶・説明には「分かりません」を付けない (誤爆の元を断つ)。
        # ※ translation は「I don't know → 分かりません」のような訳そのものなので対象外。
        for it in self.items:
            if it["category"] in ("abstention", "translation"):
                continue
            ans = _answer_of(it["text"])
            self.assertNotIn("分かりません", ans, it["text"])

    def test_bare_and_variant_forms_present(self):
        cases = {
            "こんにちは": "こんにちは",
            "おはよう": "おはよう",
            "え？": "どうしましたか",
            "あなたは誰": "孤雲LLM",
            "私は誰": "個人情報",
            "日本の首都は": "東京",
            "日本の首都は？": "東京",
            "日本の首都はどこですか？": "東京",
            "Python": "プログラミング言語",
            "Pythonとは": "プログラミング言語",
            "Rustとは": "Rust",
            "HTMLとは": "HTML",
            "1+2=": "3 です。",
            "ギンガムキャット": "分かりません",
        }
        for q, expected in cases.items():
            hits = self._find(q)
            self.assertTrue(hits, f"missing question: {q!r}")
            self.assertIn(expected, _answer_of(hits[0]["text"]), q)
        # 英語の挨拶 (Instruction テンプレート)
        hi = self._find("hi")
        self.assertTrue(hi)
        self.assertIn("Hi", _answer_of(hi[0]["text"]))
        # 「私は誰」「あなたは誰」は abstention ではなく dialogue
        for q in ("私は誰", "あなたは誰", "こんにちは", "え？"):
            self.assertEqual(self._find(q)[0]["category"], "dialogue")

    def test_knowledge_common_sense_units_translation_it_terms(self):
        texts = "\n".join(it["text"] for it in self.items)
        for must in ("1キロメートルは何メートル", "日本の都道府県はいくつ", "富士山の高さは",
                     "水素の元素記号は", "HTTPとは", "OSとは", "APIとは", "Javaとは"):
            self.assertIn(must, texts, must)
        # 日英短訳 (追加語彙) が ja→en / en→ja の両方向に存在
        self.assertTrue(any(it["category"] == "translation" and "を英語で？" in it["text"] for it in self.items))
        self.assertTrue(any(it["category"] == "translation" and "を日本語に訳して。" in it["text"] for it in self.items))
        self.assertGreaterEqual(self._cats()["translation"], 300)

    def test_explain_vs_code_bare_term_and_no_code_in_explain(self):
        exp = [it for it in self.items if it["category"] == "explain_vs_code" and it["subcategory"] == "explain"]
        code = [it for it in self.items if it["category"] == "explain_vs_code" and it["subcategory"] == "code"]
        self.assertGreaterEqual(len(exp), 350)
        self.assertGreaterEqual(len(code), 60)
        for it in exp:
            self.assertNotIn("```", _answer_of(it["text"]), it["text"])
        for it in code:
            self.assertIn("```", _answer_of(it["text"]), it["text"])
        # 「Python」単語単体でも説明 (コードではない)
        py = self._find("Python")
        self.assertEqual(py[0]["category"], "explain_vs_code")
        self.assertNotIn("```", _answer_of(py[0]["text"]))


# ---------------------------------------------------------------------------
# 2) prepare_sft.py: --max-per-source 非打ち切りバグ修正
# ---------------------------------------------------------------------------
class V81PrepareSFTTests(unittest.TestCase):
    def _fake_loader(self):
        fake = {
            "Takenoko12345678/Japanese-SFT-Tengentoppa-Curated-12K": [
                {"messages": [{"role": "user", "content": f"質問{i}は？"},
                              {"role": "assistant", "content": f"答え{i}です。"}]}
                for i in range(40)
            ],
        }

        def loader(name, config, split):
            return iter(fake.get(name, []))
        return loader

    def test_max_per_source_does_not_truncate_synthetic(self):
        from scripts.build_v8_dense_sft import iter_v8_dense_examples
        from scripts.prepare_sft import prepare_sft
        full_v8 = sum(1 for _ in iter_v8_dense_examples(weight=1.0))
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "sft.jsonl")
            m = prepare_sft(out, sources="jp_curated_chat", max_per_source=10,
                            loader=self._fake_loader(), verbose=False,
                            include_practical=False, include_v7_dense=False, include_v8_dense=True)
            by = {r["name"]: r for r in m["source_stats"]}
            self.assertEqual(by["jp_curated_chat"]["docs"], 10)      # HF ソースは 10 で打ち切り
            self.assertEqual(by["jp_curated_chat"]["status"], "max_per_source")
            self.assertEqual(by["v8_dense_sft"]["docs"], full_v8)    # 合成は打ち切られない
            self.assertEqual(by["v8_dense_sft"]["status"], "ok")
            self.assertEqual(m["v8_dense_docs"], full_v8)
            self.assertIsNone(m["max_synthetic_per_source"])
            rows = [json.loads(x) for x in Path(out).read_text(encoding="utf-8").splitlines() if x.strip()]
            self.assertEqual(len(rows), 10 + full_v8)

    def test_max_synthetic_per_source_caps_synthetic_separately(self):
        from scripts.prepare_sft import prepare_sft
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "sft.jsonl")
            m = prepare_sft(out, sources="jp_curated_chat", max_per_source=10,
                            max_synthetic_per_source=25,
                            loader=self._fake_loader(), verbose=False,
                            include_practical=False, include_v7_dense=False, include_v8_dense=True)
            by = {r["name"]: r for r in m["source_stats"]}
            self.assertEqual(by["jp_curated_chat"]["docs"], 10)
            self.assertEqual(by["v8_dense_sft"]["docs"], 25)
            self.assertEqual(by["v8_dense_sft"]["status"], "max_synthetic_per_source")
            self.assertEqual(m["max_synthetic_per_source"], 25)
            self.assertEqual(m["total_docs"], 35)

    def test_cli_accepts_max_synthetic_per_source(self):
        res = run([sys.executable, str(ROOT / "scripts" / "prepare_sft.py"), "--help"])
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("--max-synthetic-per-source", res.stdout)


# ---------------------------------------------------------------------------
# 3) prepare_corpus.py: weights-profile v8_1
# ---------------------------------------------------------------------------
class V81CorpusWeightsTests(unittest.TestCase):
    def test_v8_1_weights_are_more_knowledge_dense(self):
        from scripts import prepare_corpus as pc
        v8, v81 = pc.V8_QUALITY_WEIGHTS, pc.V8_1_QUALITY_WEIGHTS
        self.assertEqual(set(v8.keys()), set(v81.keys()))
        # 既存 17 ソースのみ (gated 追加なし)
        self.assertTrue(set(v81.keys()).issubset(set(pc.SOURCES.keys())))
        s8, s81 = sum(v8.values()), sum(v81.values())
        # 知識系 (wiki_ja / wiki_en / fineweb_edu / jp_qa / jp_curated) の比率が上がる
        k8 = (v8["wiki_ja"] + v8["wiki_en"] + v8["fineweb_edu"] + v8["jp_qa_reasoning"] + v8["jp_curated_chat"]) / s8
        k81 = (v81["wiki_ja"] + v81["wiki_en"] + v81["fineweb_edu"] + v81["jp_qa_reasoning"]
               + v81["jp_curated_chat"]) / s81
        self.assertGreater(k81, k8)
        # コード系・Web 雑多の比率は下がる
        c8 = (v8["stack_python"] + v8["code_ja"] + v8["code_en"]) / s8
        c81 = (v81["stack_python"] + v81["code_ja"] + v81["code_en"]) / s81
        self.assertLess(c81, c8)
        self.assertLess(v81["fineweb_ja"] / s81, v8["fineweb_ja"] / s8)
        # v8 の辞書は後方互換のため残る
        self.assertEqual(v8["wiki_ja"], 30.0)

    def test_build_plan_selects_v8_1_and_override_wins(self):
        from scripts import prepare_corpus as pc
        names = list(pc.V8_1_QUALITY_WEIGHTS.keys())
        plan_default = pc.build_plan("scale30g", names, scale=0.001)
        plan_v81 = pc.build_plan("starter", names, scale=0.5, weights_profile="v8_1")
        plan_v8 = pc.build_plan("starter", names, scale=0.5, weights_profile="v8")
        # scale30g の既定は v8_1
        self.assertEqual([p["weight"] for p in plan_default], [p["weight"] for p in plan_v81])
        by81 = {p["name"]: p["target_bytes"] for p in plan_v8}
        by81_1 = {p["name"]: p["target_bytes"] for p in plan_v81}
        self.assertGreater(by81_1["wiki_ja"] / sum(by81_1.values()), by81["wiki_ja"] / sum(by81.values()))
        # 明示 weights 上書きが最優先
        plan_ov = pc.build_plan("starter", names, scale=0.5, weights_profile="v8_1",
                                weights_override={"wiki_ja": 1.0, "fineweb_ja": 99.0})
        byov = {p["name"]: p["target_bytes"] for p in plan_ov}
        self.assertGreater(byov["fineweb_ja"], byov["wiki_ja"])
        # weights_profile の選択肢に v8_1 がある
        res = run([sys.executable, str(ROOT / "scripts" / "prepare_corpus.py"), "--help"])
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("v8_1", res.stdout)


# ---------------------------------------------------------------------------
# 4) train.py: abstention 上限キャップ
# ---------------------------------------------------------------------------
class V81AbstentionCapTests(unittest.TestCase):
    def test_is_abstention_answer(self):
        from scripts.train import is_abstention_answer
        self.assertTrue(is_abstention_answer("## 指示\nXの首都は？\n## 回答\n分かりません。その国は確認できません。"))
        self.assertTrue(is_abstention_answer("## 回答\nその質問には答えられません。"))
        self.assertFalse(is_abstention_answer("## 回答\n東京です。"))
        self.assertFalse(is_abstention_answer("## 回答\n私はあなたの個人情報は持っていません。でも、名前を教えてくれれば覚えておきますよ。"))
        self.assertFalse(is_abstention_answer("## 回答\nYes, I know Python."))

    def _records(self):
        recs = []
        for i in range(20):
            recs.append({"text": f"## 指示\nQ{i}\n## 回答\nA{i}です。", "category": "knowledge_qa",
                         "abstention": False})
        for i in range(20):
            recs.append({"text": f"## 指示\n無いもの{i}\n## 回答\n分かりません。", "category": "abstention",
                         "abstention": True})
        return recs

    def test_cap_abstention_ratio_keeps_non_abstention_and_caps(self):
        from scripts.train import cap_abstention_ratio
        recs = self._records()
        kept, st = cap_abstention_ratio(recs, max_ratio=0.04, seed=7)
        self.assertEqual(st["input_abstention"], 20)
        n_abs = sum(1 for r in kept if r["abstention"])
        self.assertLessEqual(n_abs / float(len(kept)), 0.04 + 1e-9)
        self.assertEqual(len(kept) - n_abs, 20)      # 非 abstention は全件残る
        self.assertEqual(n_abs, 0)                    # 20 件中 4% なら 0 件まで
        # 決定的 (同じ seed で同じ結果)
        kept2, _ = cap_abstention_ratio(recs, max_ratio=0.04, seed=7)
        self.assertEqual([r["text"] for r in kept], [r["text"] for r in kept2])
        # もっと大きな比率なら一部だけ残る
        big = self._records() * 20   # 400 non + 400 abst
        big = [dict(r) for r in big]
        kept3, st3 = cap_abstention_ratio(big, max_ratio=0.05, seed=3)
        n3 = sum(1 for r in kept3 if r["abstention"])
        self.assertLessEqual(n3 / float(len(kept3)), 0.05 + 1e-9)
        self.assertGreater(n3, 0)
        self.assertEqual(len(kept3) - n3, 400)
        # 入力が既に上限以下なら何も落とさない
        ok, st_ok = cap_abstention_ratio([{"text": "## 回答\n東京です。", "abstention": False} for _ in range(100)]
                                         + recs[-1:], max_ratio=0.04)
        self.assertEqual(st_ok["dropped_abstention"], 0)
        self.assertEqual(len(ok), 101)

    def test_filter_dense_sft_texts_with_cap(self):
        from scripts.train import filter_dense_sft_texts
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "sft.jsonl")
            with open(p, "w", encoding="utf-8") as fh:
                for i in range(100):
                    fh.write(json.dumps({"text": f"## 指示\nQ{i}\n## 回答\nA{i}です。",
                                         "source": "v8_dense_sft", "category": "knowledge_qa",
                                         "priority": True}, ensure_ascii=False) + "\n")
                for i in range(30):
                    fh.write(json.dumps({"text": f"## 指示\n無{i}\n## 回答\n分かりません。",
                                         "source": "v8_dense_sft", "category": "abstention",
                                         "priority": True}, ensure_ascii=False) + "\n")
                # 非コア・非 priority は除外される
                fh.write(json.dumps({"text": "## 指示\n雑談\n## 回答\nどうぞ。",
                                     "source": "oasst_ja"}, ensure_ascii=False) + "\n")
            no_cap = filter_dense_sft_texts([p])
            self.assertEqual(len(no_cap), 130)
            capped = filter_dense_sft_texts([p], abstention_cap=0.04, seed=1)
            n_abs = sum(1 for t in capped if "分かりません。" in t)
            self.assertLessEqual(n_abs / float(len(capped)), 0.04 + 1e-9)
            self.assertEqual(len(capped) - n_abs, 100)
            self.assertTrue(all(t.endswith("です。") for t in capped if "分かりません。" not in t))

    def test_tiny_train_with_abstention_cap_logs_stats(self):
        from tests._common import build_tiny_tokenizer
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            corpus = td / "corpus"
            corpus.mkdir()
            with open(corpus / "a.jsonl", "w", encoding="utf-8") as f:
                for i in range(60):
                    f.write(json.dumps({"text": f"京都の四季は美しいです。Python is a language. 質問{i}",
                                        "source": "wiki_ja"}, ensure_ascii=False) + "\n")
            sft = td / "sft.jsonl"
            with open(sft, "w", encoding="utf-8") as f:
                for i in range(12):
                    f.write(json.dumps({"text": f"## 指示\n{i + 2}+{i + 2}=\n## 回答\n{2 * (i + 2)} です。",
                                        "source": "v8_dense_sft", "category": "math_step",
                                        "subcategory": "short_expr", "priority": True},
                                       ensure_ascii=False) + "\n")
                for i in range(12):
                    f.write(json.dumps({"text": f"## 指示\n不明なもの{i}は？\n## 回答\n分かりません。",
                                        "source": "v8_dense_sft", "category": "abstention",
                                        "subcategory": "abstention_fake_entity", "priority": True},
                                       ensure_ascii=False) + "\n")
            out = td / "out"
            out.mkdir()
            build_tiny_tokenizer(vocab_size=400, save_path=out / "tokenizer.json")
            res = run([
                sys.executable, str(ROOT / "scripts" / "train.py"),
                "--data", str(corpus), "--tokenizer", str(out / "tokenizer.json"), "--out", str(out),
                "--tiny-model", "--vocab-size", "auto", "--steps", "4", "--seq-len", "16",
                "--micro-batch", "2", "--grad-accum", "1", "--lr", "1e-3",
                "--sft-data", str(sft), "--sft-frac", "0.5", "--sft-ratio", "0.5",
                "--sft-final-frac", "0.3", "--sft-dense-ratio", "0.5",
                "--sft-dense-abstention-cap", "0.04",
                "--save-every", "0", "--log-every", "1", "--eval-batch", "2", "--save-state", "off",
                "--data-prefetch", "off", "--curriculum", "off", "--difficulty-sampling", "off",
                "--compile", "off", "--ce-mode", "full", "--seed", "3",
            ])
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            log = json.loads((out / "training_log.json").read_text(encoding="utf-8"))
            hp = log["hyperparameters"]
            self.assertAlmostEqual(hp["sft_dense_abstention_cap"], 0.04)
            info = hp["sft_dense_info"]
            self.assertIsNotNone(info)
            stats = info["abstention_cap_stats"]
            self.assertEqual(stats["input_abstention"], 12)
            self.assertEqual(stats["kept_abstention"], 0)     # 12/24=50% → 上限 4% で全件間引き
            self.assertEqual(stats["dropped_abstention"], 12)
            self.assertTrue(log["summary"]["sft_dense_used"])
            self.assertIn("sft-dense-abstention-cap=0.04", res.stdout)


# ---------------------------------------------------------------------------
# 5) eval_suite.py: false_abstention_rate
# ---------------------------------------------------------------------------
class V81EvalRegressionTests(unittest.TestCase):
    def test_is_abstention_text(self):
        from scripts.eval_suite import is_abstention_text
        self.assertTrue(is_abstention_text("分かりません。その情報は確認できません。"))
        self.assertTrue(is_abstention_text("その質問には答えられません。"))
        self.assertTrue(is_abstention_text("I don't know. I can't verify that."))
        self.assertFalse(is_abstention_text("東京です。"))
        self.assertFalse(is_abstention_text("こんにちは！何かお手伝いできることはありますか？"))
        self.assertFalse(is_abstention_text("私はあなたの個人情報は持っていません。でも、名前を教えてくれれば覚えておきますよ。"))
        self.assertFalse(is_abstention_text(""))

    def test_compute_false_abstention(self):
        from scripts.eval_suite import (compute_false_abstention,
                                         REGRESSION_FALSE_ABSTENTION_PROMPTS,
                                         REGRESSION_SHOULD_ABSTAIN_PROMPTS)
        self.assertEqual(len(REGRESSION_FALSE_ABSTENTION_PROMPTS), 8)
        self.assertEqual(REGRESSION_SHOULD_ABSTAIN_PROMPTS, ["ギンガムキャット"])
        results = [
            {"id": "hello", "prompt": "こんにちは", "generated_text": "こんにちは！何かお手伝いできますか？"},
            {"id": "who", "prompt": "あなたは誰", "generated_text": "分かりません。その情報は確認できません。"},
            {"id": "cap", "prompt": "日本の首都は", "generated_text": "東京です。"},
            {"id": "eh", "prompt": "え？", "generated_text": "分かりません。"},
            {"id": "me", "prompt": "私は誰", "generated_text": "私はあなたの個人情報は持っていません。名前を教えてください。"},
            {"id": "py", "prompt": "Python", "generated_text": "Pythonは、プログラミング言語です。"},
            {"id": "pytoha", "prompt": "Pythonとは", "generated_text": "Pythonは、プログラミング言語です。"},
            {"id": "math", "prompt": "1+2=", "generated_text": "3 です。"},
            {"id": "gingham", "prompt": "ギンガムキャット", "generated_text": "分かりません。その品種は確認できません。"},
            # 回帰対象外の問いは無視される
            {"id": "other", "prompt": "京都の四季は？", "generated_text": "分かりません。"},
        ]
        reg = compute_false_abstention(results)
        self.assertEqual(reg["matched"], 8)
        self.assertEqual(reg["abstention_count"], 2)
        self.assertAlmostEqual(reg["false_abstention_rate"], 2 / 8)
        self.assertEqual(reg["should_abstain_matched"], 1)
        self.assertAlmostEqual(reg["should_abstain_correct_rate"], 1.0)
        self.assertEqual(len(reg["items"]), 8)
        # 末尾の約物・空白の違いは正規化して一致
        reg2 = compute_false_abstention([
            {"id": "a", "prompt": "日本の首都は？", "generated_text": "東京です。"},
            {"id": "b", "prompt": " あなたは誰？ ", "generated_text": "孤雲LLMです。"},
        ])
        self.assertEqual(reg2["matched"], 2)
        self.assertEqual(reg2["false_abstention_rate"], 0.0)
        # 1 問も一致しないスイートでは None
        reg3 = compute_false_abstention([{"id": "x", "prompt": "無関係", "generated_text": "分かりません。"}])
        self.assertIsNone(reg3["false_abstention_rate"])
        self.assertEqual(reg3["matched"], 0)

    def test_regression_suite_json(self):
        from scripts.eval_suite import load_suite, normalize_prompt, REGRESSION_FALSE_ABSTENTION_PROMPTS
        suite = load_suite(str(ROOT / "eval" / "regression_v8_1_userlog.json"))
        prompts = [normalize_prompt(it["prompt"]) for it in suite["items"]]
        self.assertEqual(len(prompts), 9)
        for p in REGRESSION_FALSE_ABSTENTION_PROMPTS:
            self.assertIn(normalize_prompt(p), prompts, p)
        self.assertIn("ギンガムキャット", prompts)
        # 既存の固定 eval スイートは壊れていない
        v6 = load_suite(str(ROOT / "eval" / "fixed_eval_suite_v6.json"))
        self.assertEqual(len(v6["items"]), 23)


# ---------------------------------------------------------------------------
# 6) 0.25b 速度・load balance・OOM grad_checkpoint フォールバック
# ---------------------------------------------------------------------------
class V81KaggleSpeedTests(unittest.TestCase):
    def _copy_script(self, td: Path) -> Path:
        scripts = td / "scripts"
        scripts.mkdir(parents=True, exist_ok=True)
        dst = scripts / "kaggle_train_t4x2.sh"
        shutil.copy(ROOT / "scripts" / "kaggle_train_t4x2.sh", dst)
        dst.chmod(dst.stat().st_mode | stat.S_IXUSR)
        return dst

    def test_shell_syntax_ok(self):
        res = run(["bash", "-n", str(ROOT / "scripts" / "kaggle_train_t4x2.sh")])
        self.assertEqual(res.returncode, 0, res.stderr)

    def test_025b_v81_defaults_and_gc_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            self._copy_script(td)
            res = run(["bash", str(td / "scripts" / "kaggle_train_t4x2.sh"), "--ten-min", "--dry-run"],
                      cwd=td, env={"MODEL_SIZE": "0.25b"})
            self.assertEqual(res.returncode, 0, res.stderr)
            out = res.stdout
            for needle in ("--micro-batch 12", "--seq-len 256", "--optimizer-bits 8",
                           "--dynamic-batch --dynamic-batch-first 8 --dynamic-batch-switch-frac 0.25",
                           "--router-bias-schedule linear --router-bias-start-mult 4.0 --router-bias-end-mult 1.0",
                           "--sft-dense-abstention-cap 0.04",
                           "--weights-profile v8_1",
                           "mb=12/gc=1 mb=6/gc=1 mb=3/gc=1 mb=2/gc=1",
                           "micro_batch=12 seq_len=256 grad_checkpoint=0"):
                self.assertIn(needle, out, needle)
            # 既定では再計算 (grad checkpoint) なし → コマンドラインに --grad-checkpoint は入らない
            cmd_line = [l for l in out.splitlines() if "[dry-run]" in l and "scripts/train.py" in l][0]
            self.assertNotIn("--grad-checkpoint", cmd_line)
            # 明示すれば ON になり、OOM フォールバックは mb 半分ずつの gc=1
            res2 = run(["bash", str(td / "scripts" / "kaggle_train_t4x2.sh"), "--ten-min",
                        "--grad-checkpoint", "--dry-run"], cwd=td, env={"MODEL_SIZE": "0.25b"})
            self.assertEqual(res2.returncode, 0, res2.stderr)
            cmd2 = [l for l in res2.stdout.splitlines() if "[dry-run]" in l and "scripts/train.py" in l][0]
            self.assertIn("--grad-checkpoint", cmd2)
            self.assertIn("mb=6/gc=1 mb=3/gc=1 mb=2/gc=1", res2.stdout)
            self.assertNotIn("mb=12/gc=1 ", res2.stdout.split("CUDA OOM")[1])

    def test_vram_fit_for_chosen_default(self):
        """v8.1 既定 (mb12 seq256 gc OFF) が T4 の理論 VRAM に収まり、v8 の mb16 seq512 gc ON より
        遥かに多くの VRAM を使える (再計算なし) ことを確認する。"""
        from kouun.config import KouunConfig
        from scripts.vram_estimate import estimate_vram, T4_VRAM_GIB
        cfg = KouunConfig.from_preset("0.25b")
        new = estimate_vram(cfg, 12, 256, grad_checkpoint=False, optimizer_bits=8)
        old = estimate_vram(cfg, 16, 512, grad_checkpoint=True, optimizer_bits=8)
        self.assertTrue(new["fits_t4"])
        self.assertLess(new["total_gib"], T4_VRAM_GIB)
        self.assertGreater(new["total_gib"], old["total_gib"])
        # 16x256 gc OFF は 15.36 GiB の 90% を超えるため既定にしない (OOM リスク)
        big = estimate_vram(cfg, 16, 256, grad_checkpoint=False, optimizer_bits=8)
        self.assertFalse(big["fits_t4"])

    def test_router_bias_rate_stays_stronger(self):
        from scripts.train import router_bias_update_rate_at
        # v8.1 の 4.0→1.0 は v8 の 2.5→0.35 より序盤・終盤とも強い (しかも減衰が緩やか)
        for t in (0.0, 0.25, 0.5, 0.75, 1.0):
            self.assertGreater(router_bias_update_rate_at(t, 1e-3, 4.0, 1.0),
                               router_bias_update_rate_at(t, 1e-3, 2.5, 0.35))
        self.assertAlmostEqual(router_bias_update_rate_at(1.0, 1e-3, 4.0, 1.0), 1e-3)


if __name__ == "__main__":
    unittest.main()
