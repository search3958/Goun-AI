"""clean_xuexi.py の --drop-apology (謝罪・定型応答フィルタ) テスト (合成データのみ)。"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import scripts.clean_xuexi as clean_xuexi_mod  # noqa: E402

FOOTER = (
    " サービス:&emsp;Gemini アプリ&emsp;詳細: https://gemini.google.com/app/0000000000000000 "
    "このアクティビティが記録されている理由: アプリのアクティビティを保存する設定になっているためです。"
    "こうした設定はこちらで管理できます。"
)


def make_chunk(question: str, answer: str) -> str:
    return f"Gemini アプリ送信したメッセージ:{question} 2026/12/01 12:00:00 JST{answer}{FOOTER}"


class ApologyFilterTest(unittest.TestCase):
    def test_is_apology_response(self):
        f = clean_xuexi_mod.is_apology_response
        self.assertTrue(f("大変失礼いたしました。ご指摘の通りです。"))
        self.assertTrue(f("申し訳ございません。確認いたします。"))
        self.assertTrue(f("申し訳ありませんでした。以後気をつけます。"))
        self.assertTrue(f("ご指摘の通りです。修正します。"))
        self.assertTrue(f("**申し訳ございません**\n修正いたします。"))
        self.assertTrue(f("はい、大変失礼いたしました。直します。"))
        self.assertTrue(f("「申し訳ございません」と謝る場面では…"))
        self.assertFalse(f("京都の四季は美しいです。"))
        self.assertFalse(f("この点は問題ありません。ただし別の件では申し訳ない結果になりました。"))
        self.assertFalse(f(""))

    def test_parse_gemini_drop_apology_flag(self):
        chunks = [
            make_chunk("こんにちは", "こんにちは！今日はいい天気ですね。何かお手伝いしましょうか。"),
            make_chunk("教えて", "大変失礼いたしました。ご指摘の通り、先ほどの説明を修正いたします。"),
            make_chunk("確認して", "申し訳ございません。もう一度確認いたしますので少々お待ちください。"),
            make_chunk("直して", "ご指摘の通りです。その箇所を修正して新しいコードを提示します。"),
            make_chunk("雑談", "今日は晴れていますね。お出かけにはちょうど良い気候だと思います。"),
            make_chunk("注意点", "この手順に注意してください。もし失敗した場合は申し訳ありませんが再実行してください。"),
        ]
        raw = "".join(chunks)
        recs_default, stats_default = clean_xuexi_mod.parse_gemini_text(raw, drop_apology=False)
        recs_drop, stats_drop = clean_xuexi_mod.parse_gemini_text(raw, drop_apology=True)
        self.assertEqual(stats_default["gemini_dropped_apology"], 0)
        self.assertEqual(stats_drop["gemini_dropped_apology"], 3)
        self.assertEqual(len(recs_drop), len(recs_default) - 3)
        self.assertEqual(len(recs_drop), 3)
        kept_texts = "\n".join(r["text"] for r in recs_drop)
        self.assertNotIn("大変失礼いたしました", kept_texts)
        self.assertNotIn("申し訳ございません", kept_texts)
        self.assertIn("こんにちは！", kept_texts)
        self.assertIn("今日は晴れていますね", kept_texts)

    def test_cli_drop_apology_and_stats(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            inp = td / "xuexi-data-1"
            inp.mkdir()
            raw = "".join([
                make_chunk("こんにちは", "こんにちは！今日はいい天気ですね。何かお手伝いしましょうか。"),
                make_chunk("教えて", "大変失礼いたしました。ご指摘の通り、先ほどの説明を修正いたします。"),
                make_chunk("確認して", "申し訳ございません。もう一度確認いたしますので少々お待ちください。"),
            ])
            (inp / "Gemini.txt").write_text(raw, encoding="utf-8")
            (inp / "memo.md").write_text("これはメモのドキュメントです。個人情報は含まれていません。" * 2, encoding="utf-8")
            out = td / "clean.jsonl"
            stats_path = td / "clean.stats.json"
            res = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "clean_xuexi.py"),
                 "--input", str(inp), "--output", str(out), "--stats-json", str(stats_path),
                 "--drop-apology", "--quiet"],
                capture_output=True, text=True, cwd=str(ROOT),
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            stats = json.loads(stats_path.read_text(encoding="utf-8"))
            self.assertEqual(stats["gemini_dropped_apology"], 2)
            self.assertEqual(stats["drop_apology_enabled"], 1)
            lines = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(lines), 2)  # doc 1 + normal gemini 1
            self.assertTrue(any(l["source"].startswith("xuexi_docs:") for l in lines))
            self.assertTrue(any("こんにちは！" in l["text"] for l in lines))
            self.assertFalse(any("大変失礼" in l["text"] for l in lines))


if __name__ == "__main__":
    unittest.main()
