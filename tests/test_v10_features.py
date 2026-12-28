"""孤雲LLM v10 のテスト。

対象:
  1. scripts/build_v10_dense_sft.py : 位取り算数 (足し引き掛け割り) の答え整合・決定的生成・重み
  2. 基礎事実 / HTML 衛生 / 会話の例 (日本の首都=東京、HTMLとは→説明文、タグなし)
  3. kouun/runtime_tools.py : 安全な計算器 (日本語/英語/全角/括弧/小数/拒否ケース)、
     反復ガード、HTML タグ反復カット、lang ヒント
  4. prepare_sft.py : v10 統合 (--include-v10-dense / weight / max-synthetic) と
     HTML タグだらけ文書の除外 (is_markup_noisy_text)
  5. prepare_corpus.py : _is_markup_dump
  6. kouun/config.py : 0.1b_v10 プリセット (0.1b_turbo と同アーキ)
  7. kaggle_train_t4x2.sh : 0.1b_v10 プリセット (dry-run: SFT 重点・attn-window 128・
     v10 dense・runtime-tools 評価)
  8. eval_suite.py --runtime-tools / chat.py --tools の配線と py_compile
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


# ---------------------------------------------------------------------------
# 1) v10 dense SFT 生成
# ---------------------------------------------------------------------------
class V10DenseSftTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from scripts.build_v10_dense_sft import iter_v10_dense_examples
        cls.items = list(iter_v10_dense_examples(weight=1.0))

    def test_deterministic_and_categories(self):
        from scripts.build_v10_dense_sft import iter_v10_dense_examples
        again = list(iter_v10_dense_examples(weight=1.0))
        self.assertEqual(len(again), len(self.items))
        self.assertEqual([x["text"] for x in again], [x["text"] for x in self.items])
        cats = {x["category"] for x in self.items}
        for c in ("math_step", "knowledge_qa", "explain_vs_code", "dialogue"):
            self.assertIn(c, cats)
        prio = sum(1 for x in self.items if x["priority"])
        self.assertGreater(prio, 1500)
        self.assertGreater(len(self.items), 2000)
        self.assertTrue(all(x["source"] == "v10_dense_sft" for x in self.items))

    def test_arithmetic_step_answers_are_correct(self):
        checked = 0
        for it in self.items:
            if it["subcategory"] not in ("arith_add_step", "arith_sub_step", "arith_mul_step", "arith_div_step"):
                continue
            body = it["text"].split("## 回答\n", 1)[1]
            m = re.match(r"(\d+) ([+\-×÷]) (\d+) = (\d+)", body)
            self.assertIsNotNone(m, body[:80])
            x, op, y, r = int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4))
            if op == "+":
                self.assertEqual(x + y, r, body[:80])
            elif op == "-":
                self.assertEqual(x - y, r, body[:80])
            elif op == "×":
                self.assertEqual(x * y, r, body[:80])
            else:
                rem = re.search(r"あまり (\d+)", body)
                rr = int(rem.group(1)) if rem else 0
                self.assertEqual(x // y, r, body[:80])
                self.assertEqual(x % y, rr, body[:80])
                self.assertEqual(bool(rem), (x % y) != 0, body[:80])
                self.assertLess(rr, y, body[:80])
            checked += 1
        self.assertGreater(checked, 800)

    def test_step_helpers_show_place_value(self):
        from scripts.build_v10_dense_sft import add_steps_ja, sub_steps_ja, mul_steps_ja, div_steps_ja
        s = add_steps_ja(15, 27)
        self.assertIn("15 + 27 = 42", s)
        self.assertIn("一の位", s)
        self.assertIn("くり上が", s)
        self.assertIn("25", sub_steps_ja(52, 27))
        self.assertIn("かりて", sub_steps_ja(52, 27))
        self.assertIn("23 × 4 = 92", mul_steps_ja(23, 4))
        self.assertIn("あまり 2", div_steps_ja(17, 5, 3, 2))

    def test_facts_and_html_hygiene(self):
        texts = [x["text"] for x in self.items]
        self.assertTrue(any("## 指示\n日本の首都は\n## 回答\n東京です。" == t for t in texts))
        self.assertTrue(any("東京" in t and "日本の首都はどこですか？" in t for t in texts))
        html_rows = [t for t in texts if "## 指示\nHTMLとは\n## 回答\n" in t]
        self.assertEqual(len(html_rows), 1)
        answer = html_rows[0].split("## 回答\n", 1)[1]
        self.assertIn("マークアップ言語", answer)
        self.assertNotIn("<", answer)
        self.assertNotIn(">", answer)

    def test_identity_dialogue_and_translation_variants(self):
        texts = [x["text"] for x in self.items]
        # v10.1: 「あなたは誰」「私は誰」の ? なしでも自己認識を返す (priority=True でコアに入る)
        for q in ("あなたは誰", "あなたは誰？", "私は誰", "私の名前は"):
            pass
        self.assertTrue(any(t == "## 指示\nあなたは誰\n## 回答\n私は孤雲LLMです。質問に答えたり、文章を作ったりお手伝いします。" for t in texts))
        self.assertTrue(any(t.startswith("## 指示\n私は誰") and "分かりません" not in t for t in texts))
        tri = [x for x in self.items if x.get("subcategory") == "translation_v10"]
        self.assertGreater(len(tri), 250)
        self.assertTrue(all(x["priority"] for x in tri))
        self.assertTrue(any("Hello を日本語で？" in x["text"] and "こんにちは" in x["text"] for x in tri))
        dlg = [x for x in self.items if x["category"] == "dialogue"]
        self.assertTrue(dlg and all(x["priority"] for x in dlg))

    def test_weight_oversamples_priority_only(self):
        from scripts.build_v10_dense_sft import iter_v10_dense_examples
        w2 = list(iter_v10_dense_examples(weight=2.0))
        prio = sum(1 for x in self.items if x["priority"])
        non_prio = len(self.items) - prio
        self.assertEqual(len(w2), prio * 2 + non_prio)

    def test_build_writes_jsonl_and_manifest(self):
        from scripts.build_v10_dense_sft import build_v10_dense_sft
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "v10.jsonl")
            m = build_v10_dense_sft(out, verbose=False)
            self.assertEqual(m["total_docs"], len(self.items))
            rows = [json.loads(x) for x in Path(out).read_text(encoding="utf-8").splitlines() if x.strip()]
            self.assertEqual(len(rows), len(self.items))
            self.assertTrue(os.path.exists(os.path.join(td, "v10_dense_sft_manifest.json")))


# ---------------------------------------------------------------------------
# 2) runtime tools
# ---------------------------------------------------------------------------
class RuntimeToolsTests(unittest.TestCase):
    def test_extract_arithmetic_variants(self):
        from kouun.runtime_tools import extract_arithmetic
        cases = {
            "15 + 27 はいくつですか？": ("15 + 27", "42", "ja", "15 + 27 = 42 です。"),
            "1+1を計算して": ("1 + 1", "2", "ja", "1 + 1 = 2 です。"),
            "1+2=": ("1 + 2", "3", "ja_or_en", None),
            "100 - 37 はいくつですか？": ("100 - 37", "63", "ja", "100 - 37 = 63 です。"),
            "(2+3)*4を計算して": ("(2 + 3) * 4", "20", "ja", "(2 + 3) * 4 = 20 です。"),
            "What is 15 + 27?": ("15 + 27", "42", "en", "15 + 27 = 42."),
            "what is 12 times 3?": ("12 * 3", "36", "en", "12 * 3 = 36."),
            "１０＋８はいくつですか？": ("10 + 8", "18", "ja", "10 + 8 = 18 です。"),
            "3.5 + 2.25 を計算して": ("3.5 + 2.25", "5.75", "ja", "3.5 + 2.25 = 5.75 です。"),
            "10 ÷ 4 は？": ("10 / 4", "2.5", "ja", "10 / 4 = 2.5 です。"),
        }
        for prompt, (expr, vt, lang, ans) in cases.items():
            r = extract_arithmetic(prompt)
            self.assertIsNotNone(r, prompt)
            self.assertEqual(r["expression"], expr, prompt)
            self.assertEqual(r["value_text"], vt, prompt)
            if ans is not None:
                self.assertEqual(r["language"], lang, prompt)
                self.assertEqual(r["answer_text"], ans, prompt)
        # 数字だけの日本語コンテキストは lang ヒントで日本語回答
        r = extract_arithmetic("1+2=", lang="ja")
        self.assertEqual(r["answer_text"], "1 + 2 = 3 です。")
        r = extract_arithmetic("1+2=", lang="en")
        self.assertEqual(r["answer_text"], "1 + 2 = 3.")

    def test_extract_arithmetic_rejects_non_pure(self):
        from kouun.runtime_tools import extract_arithmetic
        for p in ["2026年は何年？", "x + 1 = 5 のとき x は？", "ギンガムキャット",
                  "京都はどの地方にありますか？", "10/0は？", "This is 3+4 please",
                  "## 指示\nりんごが5個、3個もらったら？\n## 回答\n", ""]:
            self.assertIsNone(extract_arithmetic(p), p)

    def test_extract_from_template_prompt(self):
        from kouun.runtime_tools import extract_arithmetic
        r = extract_arithmetic("## 指示\n15 + 27 はいくつですか？\n## 回答\n")
        self.assertIsNotNone(r)
        self.assertEqual(r["value_text"], "42")

    def test_sanitize_html_loop_and_ngram_loop(self):
        from kouun.runtime_tools import sanitize_generated_text
        v9_html = ("<html>\n  <head>\n    <title>Name</title>\n  </head>\n  <body>\n"
                   "    <h1>My Name</h1>\n  </body>\n  </body>\n  <h2>My Form</h1>\n  </body>")
        r = sanitize_generated_text(v9_html)
        self.assertEqual(r["text"], "")
        self.assertIn("html_tag_loop", r["reasons"])
        self.assertTrue(r["changed"])
        loop = "冬は秋は秋です。" * 12
        r2 = sanitize_generated_text(loop)
        self.assertIn("ngram_loop", r2["reasons"])
        self.assertLess(len(r2["text"]), len(loop))
        clean = "こんにちは。今日はいい天気ですね。"
        r3 = sanitize_generated_text(clean)
        self.assertFalse(r3["changed"])
        self.assertEqual(r3["text"], clean)
        # 文の後ろにタグが続く場合は文だけ残す
        r4 = sanitize_generated_text("見出しを作るタグです。<h1>a</h1><h1>b</h1><h1>c</h1><h1>d</h1>")
        self.assertIn("見出しを作るタグです。", r4["text"])
        self.assertNotIn("<h1>", r4["text"])

    def test_apply_runtime_tools(self):
        from kouun.runtime_tools import apply_runtime_tools
        r = apply_runtime_tools("15 + 27 はいくつですか？", "16 - 14 = 59 です。", lang="ja")
        self.assertTrue(r["calc_used"])
        self.assertEqual(r["text"], "15 + 27 = 42 です。")
        r2 = apply_runtime_tools("HTMLとは", "<html><body><h1>a</h1></body></html><html><body>b</body></html>")
        self.assertFalse(r2["calc_used"])
        self.assertNotIn("<html>", r2["text"])


# ---------------------------------------------------------------------------
# 3) prepare_sft / prepare_corpus の HTML フィルタと v10 統合
# ---------------------------------------------------------------------------
class V10PrepareTests(unittest.TestCase):
    def _fake_loader(self):
        docs = [
            {"messages": [{"role": "user", "content": "質問は？"},
                          {"role": "assistant", "content": "答えです。"}]},
            {"messages": [{"role": "user", "content": "HTMLの書き方は？"},
                          {"role": "assistant",
                           "content": "<div><span>a</span></div><div><span>b</span></div><div><span>c</span></div>"}]},
        ]

        def loader(name, config, split):
            return iter(docs)
        return loader

    def test_is_markup_noisy_text(self):
        from scripts.prepare_sft import is_markup_noisy_text
        self.assertTrue(is_markup_noisy_text("<div>a</div><div>b</div><div>c</div><div>d</div>"))
        self.assertFalse(is_markup_noisy_text("普通の日本語の文章です。HTMLのタグは含みません。"))
        self.assertFalse(is_markup_noisy_text("a < b かつ c > d の大小関係"))

    def test_prepare_sft_integrates_v10_and_filters_markup(self):
        from scripts.build_v10_dense_sft import iter_v10_dense_examples
        from scripts.prepare_sft import prepare_sft
        full_v10 = sum(1 for _ in iter_v10_dense_examples(weight=1.0))
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "sft.jsonl")
            m = prepare_sft(out, sources="jp_curated_chat", max_per_source=10,
                            loader=self._fake_loader(), verbose=False,
                            include_practical=False, include_v7_dense=False,
                            include_v8_dense=False, include_v10_dense=True)
            by = {r["name"]: r for r in m["source_stats"]}
            self.assertEqual(m["v10_dense_docs"], full_v10)
            self.assertEqual(by["v10_dense_sft"]["status"], "ok")
            # HTML タグだらけの 1 件は除外され、残り 1 件だけ入る
            self.assertEqual(by["jp_curated_chat"]["docs"], 1)
            self.assertTrue(m["include_v10_dense"])

    def test_prepare_sft_v10_default_off_with_custom_loader(self):
        from scripts.prepare_sft import prepare_sft
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "sft.jsonl")
            m = prepare_sft(out, sources="jp_curated_chat", max_per_source=10,
                            loader=self._fake_loader(), verbose=False,
                            include_practical=False, include_v7_dense=False,
                            include_v8_dense=False)
            self.assertFalse(m["include_v10_dense"])
            self.assertEqual(m["v10_dense_docs"], 0)

    def test_prepare_sft_v10_cap(self):
        from scripts.prepare_sft import prepare_sft
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "sft.jsonl")
            m = prepare_sft(out, sources="jp_curated_chat", max_per_source=10,
                            max_synthetic_per_source=25,
                            loader=self._fake_loader(), verbose=False,
                            include_practical=False, include_v7_dense=False,
                            include_v8_dense=False, include_v10_dense=True)
            by = {r["name"]: r for r in m["source_stats"]}
            self.assertEqual(by["v10_dense_sft"]["docs"], 25)
            self.assertEqual(by["v10_dense_sft"]["status"], "max_synthetic_per_source")

    def test_prepare_corpus_markup_dump(self):
        from scripts.prepare_corpus import _is_markup_dump
        self.assertTrue(_is_markup_dump("<p>a</p>" * 8))
        self.assertFalse(_is_markup_dump("普通の文章です。" * 20))

    def test_cli_flags_exist(self):
        res = run([sys.executable, str(ROOT / "scripts" / "prepare_sft.py"), "--help"])
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("--include-v10-dense", res.stdout)
        self.assertIn("--v10-dense-weight", res.stdout)
        res2 = run([sys.executable, str(ROOT / "scripts" / "eval_suite.py"), "--help"])
        self.assertIn("--runtime-tools", res2.stdout)
        res3 = run([sys.executable, str(ROOT / "scripts" / "chat.py"), "--help"])
        self.assertIn("--tools", res3.stdout)


# ---------------------------------------------------------------------------
# 4) プリセット / kaggle スクリプト
# ---------------------------------------------------------------------------
class V10PresetTests(unittest.TestCase):
    def test_config_preset_matches_turbo_arch(self):
        from kouun.config import KouunConfig
        cfg = KouunConfig.from_preset("0.1b_v10")
        turbo = KouunConfig.from_preset("0.1b_turbo")
        self.assertEqual(cfg.name, "0.1b_v10")
        self.assertEqual(cfg.n_layers, 12)
        self.assertEqual(cfg.n_attn_layers, 12)
        self.assertEqual(cfg.n_ssm_layers, 0)
        self.assertEqual(cfg.ffn_arch, "dense")
        self.assertEqual(cfg.dense_ff, 576)
        self.assertEqual(cfg.d_model, turbo.d_model)
        self.assertEqual(cfg.vocab_size, turbo.vocab_size)
        self.assertEqual(cfg.head_dim, turbo.head_dim)


class KaggleScriptV10Tests(unittest.TestCase):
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

    def test_v10_preset_dry_run(self):
        res = run(["bash", str(self.script), "--preset", "0.1b_v10", "--ten-min",
                   "--no-dynamic-batch", "--difficulty-sampling", "off", "--dry-run"],
                  cwd=self.td_path)
        self.assertEqual(res.returncode, 0, res.stderr)
        out = res.stdout
        self.assertIn("[v10 0.1b_v10]", out)
        self.assertIn("[ten-min] TIME_LIMIT=600", out)
        train_line = [l for l in out.splitlines() if "[dry-run]" in l and "scripts/train.py" in l][0]
        for needle in ("--preset 0.1b_v10", "--compile default", "--ce-fp16",
                       "--mtp-ce-every 4", "--attn-window 128",
                       "--sft-frac 0.38", "--sft-ratio 0.85",
                       "--sft-final-frac 0.15", "--sft-dense-ratio 0.90",
                       "--sft-dense-abstention-cap 0.03", "--time-limit 600",
                       "--ddp-bucket-cap-mb 100"):
            self.assertIn(needle, train_line, needle)
        self.assertIn("--include-v10-dense", out)
        self.assertIn("eval_suite_tools.json", out)
        self.assertIn("--runtime-tools", out)

    def test_v10_dense_can_be_disabled(self):
        res = run(["bash", str(self.script), "--preset", "0.1b_v10", "--ten-min",
                   "--no-v10-dense", "--dry-run"], cwd=self.td_path)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("--no-v10-dense", res.stdout)


# ---------------------------------------------------------------------------
# 5) py_compile
# ---------------------------------------------------------------------------
class V10FilesTests(unittest.TestCase):
    def test_py_compile(self):
        files = [ROOT / "scripts" / "build_v10_dense_sft.py",
                 ROOT / "scripts" / "prepare_sft.py",
                 ROOT / "scripts" / "prepare_corpus.py",
                 ROOT / "scripts" / "eval_suite.py",
                 ROOT / "scripts" / "chat.py",
                 ROOT / "kouun" / "runtime_tools.py",
                 ROOT / "kouun" / "config.py"]
        res = run([sys.executable, "-m", "py_compile", *[str(f) for f in files]])
        self.assertEqual(res.returncode, 0, res.stderr)


if __name__ == "__main__":
    unittest.main()
