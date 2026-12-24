"""train.py の新オプション・自動キャッシュ経路・シェルスクリプトの動作テスト。"""
from __future__ import annotations

import json
import os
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


def run(cmd, cwd=ROOT, env=None):
    return subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True)


class TrainOptionsAndE2ETest(unittest.TestCase):
    def test_parser_new_options(self):
        from scripts.train import build_parser
        p = build_parser()
        a = p.parse_args([])
        self.assertEqual(a.backend, "auto")
        self.assertEqual(a.compile, "off")
        self.assertEqual(a.gpu_sampler, "auto")
        self.assertIsNone(a.moe_mode)
        self.assertIsNone(a.mix)
        b = p.parse_args(["--backend", "tpu", "--moe-mode", "capacity", "--compile", "auto",
                          "--mix", "xuexi=0.12", "--gpu-sampler", "off"])
        self.assertEqual(b.backend, "tpu")
        self.assertEqual(b.moe_mode, "capacity")
        self.assertEqual(b.compile, "auto")
        self.assertEqual(b.mix, "xuexi=0.12")

    def test_tiny_training_cpu_with_capacity_mix_and_chat_cache(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            corpus = td / "corpus"
            corpus.mkdir()
            with open(corpus / "a.jsonl", "w", encoding="utf-8") as f:
                for i in range(30):
                    f.write(json.dumps({
                        "text": f"日本語の百科事典の記事 {i}。京都の歴史と文化について説明します。四季は美しいです。",
                        "source": "wiki_ja"}, ensure_ascii=False) + "\n")
            xuexi = td / "xuexi_clean.jsonl"
            with open(xuexi, "w", encoding="utf-8") as f:
                for i in range(200):
                    f.write(json.dumps({
                        "text": f"## 指示\nこんにちは {i}\n## 回答\n大変失礼いたしました。定型応答のテキスト {i} です。" * 2,
                        "source": "xuexi_gemini:message"}, ensure_ascii=False) + "\n")
            out = td / "out"
            out.mkdir()
            res = run([sys.executable, str(ROOT / "scripts" / "train_tokenizer.py"),
                       "--data", str(corpus), "--out", str(out / "tokenizer.json"),
                       "--vocab-size", "400"])
            self.assertEqual(res.returncode, 0, res.stderr)

            res = run([
                sys.executable, str(ROOT / "scripts" / "train.py"),
                "--data", f"{corpus},{xuexi}", "--tokenizer", str(out / "tokenizer.json"),
                "--out", str(out), "--tiny-model", "--vocab-size", "auto",
                "--steps", "3", "--seq-len", "24", "--micro-batch", "2", "--grad-accum", "1",
                "--warmup-steps", "1", "--lr", "1e-3", "--save-every", "0", "--log-every", "1",
                "--moe-mode", "capacity", "--mix", "xuexi=0.12", "--gpu-sampler", "auto",
                "--seed", "7",
            ])
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertIn("moe_mode=capacity", res.stdout)
            self.assertIn("[mix]", res.stdout)
            self.assertIn("sampler       : cpu_fallback", res.stdout)
            self.assertIn("optimizer     : AdamW fused=off", res.stdout)
            # 保存バンドル
            cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(cfg["moe_mode"], "capacity")
            log = json.loads((out / "training_log.json").read_text(encoding="utf-8"))
            hp = log["hyperparameters"]
            self.assertEqual(hp["moe_mode"], "capacity")
            self.assertEqual(hp["backend"], "auto")
            self.assertEqual(hp["mix"], "xuexi=0.12")
            self.assertEqual(hp["gpu_sampler"], "cpu_fallback")
            self.assertEqual(hp["fused_optimizer"], False)
            self.assertEqual(hp["compile"], False)
            self.assertEqual(len(log["rows"]), 3)
            # mix で xuexi が間引かれている (xuexi の比率が 12% 前後以下)
            data_entries = [s for s in log.get("data", {}).items()]
            self.assertTrue(any(k == "corpus_tokens" for k, _ in data_entries))
            # 混合後のコーパスは xuexi 単独より小さいはず: ログからは正確な比率は出ないが、
            # 再実行時のキャッシュは mix 込みのサイズ
            cache_files = list(out.glob(".cache_tokens_*.npy"))
            self.assertEqual(len(cache_files), 1)
            import numpy as np
            flat = np.load(cache_files[0])
            # corpus だけで 784/2 程度... ここでは xuexi の元トークン数より大幅に少ないことを確認
            self.assertLess(flat.size, 2000)

            # v6.1: chat.py は既定でキャッシュ OFF (--cache を明示したときだけ有効)
            res = run([sys.executable, str(ROOT / "scripts" / "chat.py"), "--bundle", str(out),
                       "--prompt", "こんにちは", "--max-new-tokens", "8", "--temperature", "0"])
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("cache=off (default; --cache で有効)", res.stdout + res.stderr)
            # --cache で KV+Mamba キャッシュ経路
            res = run([sys.executable, str(ROOT / "scripts" / "chat.py"), "--bundle", str(out),
                       "--prompt", "こんにちは", "--max-new-tokens", "8", "--temperature", "0",
                       "--cache"])
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("cache=on (KV+Mamba state)", res.stdout + res.stderr)
            # --no-cache は互換のため明示 OFF として受け付ける
            res = run([sys.executable, str(ROOT / "scripts" / "chat.py"), "--bundle", str(out),
                       "--prompt", "こんにちは", "--max-new-tokens", "8", "--temperature", "0",
                       "--no-cache"])
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("cache=off (--no-cache)", res.stdout + res.stderr)

    def test_backend_tpu_without_torch_xla_fails_clearly(self):
        import importlib.util
        if importlib.util.find_spec("torch_xla") is not None:
            self.skipTest("torch_xla installed; skipping missing-torch_xla test")
        res = run([sys.executable, str(ROOT / "scripts" / "train.py"),
                   "--backend", "tpu", "--tokenizer", "/nonexistent/tokenizer.json"])
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("torch_xla", (res.stdout + res.stderr))


class ScriptsTest(unittest.TestCase):
    def test_bash_syntax_all_scripts(self):
        for p in sorted((ROOT / "scripts").glob("*.sh")) + [ROOT / "start.sh"]:
            res = run(["bash", "-n", str(p)])
            self.assertEqual(res.returncode, 0, f"{p}: {res.stderr}")

    def test_py_compile(self):
        files = sorted((ROOT / "kouun").glob("*.py")) + sorted((ROOT / "scripts").glob("*.py"))
        res = run([sys.executable, "-m", "py_compile", *[str(f) for f in files]])
        self.assertEqual(res.returncode, 0, res.stderr)

    def _copy_script(self, td: Path, name: str) -> Path:
        scripts = td / "scripts"
        scripts.mkdir(parents=True, exist_ok=True)
        dst = scripts / name
        shutil.copy(ROOT / "scripts" / name, dst)
        dst.chmod(dst.stat().st_mode | stat.S_IXUSR)
        return dst

    def test_t4x2_dry_run_defaults_and_apology_clean(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            self._copy_script(td, "kaggle_train_t4x2.sh")
            # シナリオ A: v5 既定では XUEXI_MAX_RATIO=0.0 のため xuexi を使わない (汚染排除)
            (td / "xuexi-data-1").mkdir()
            res = run(["bash", str(td / "scripts" / "kaggle_train_t4x2.sh"), "--dry-run"], cwd=td)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("--micro-batch 32", res.stdout)
            self.assertIn("--preset 0.1b", res.stdout)
            self.assertIn("--lr 8e-4", res.stdout)
            self.assertIn("--time-limit 2400", res.stdout)
            self.assertIn("--boundary-mask auto", res.stdout)
            self.assertIn("--curriculum auto", res.stdout)
            self.assertNotIn("--drop-apology", res.stdout)
            self.assertNotIn("--mix xuexi", res.stdout)
            # opt-in: --xuexi-ratio 0.05 なら掃除して --mix xuexi=0.05 が学習引数に入る
            res = run(["bash", str(td / "scripts" / "kaggle_train_t4x2.sh"), "--dry-run",
                       "--xuexi-ratio", "0.05"], cwd=td)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("--drop-apology", res.stdout)
            self.assertIn("--mix xuexi=0.05", res.stdout)
            self.assertIn("--grad-accum 1", res.stdout)
            # シナリオ B: data/xuexi_clean.jsonl が既にある → 既定では使わない
            (td / "data").mkdir(exist_ok=True)
            (td / "data" / "xuexi_clean.jsonl").write_text('{"text":"dummy"}\n', encoding="utf-8")
            res = run(["bash", str(td / "scripts" / "kaggle_train_t4x2.sh"), "--dry-run"], cwd=td)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertNotIn("--mix xuexi", res.stdout)
            self.assertNotIn("--drop-apology", res.stdout)
            # --xuexi-ratio で上書きすると --mix が入る
            res = run(["bash", str(td / "scripts" / "kaggle_train_t4x2.sh"), "--dry-run",
                       "--xuexi-ratio", "0.2"], cwd=td)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("--mix xuexi=0.2", res.stdout)

    def test_tpu_script_dry_run(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            self._copy_script(td, "kaggle_train_tpu.sh")
            (td / "data").mkdir()
            (td / "data" / "xuexi_clean.jsonl").write_text('{"text":"dummy"}\n', encoding="utf-8")
            res = run(["bash", str(td / "scripts" / "kaggle_train_tpu.sh"), "--dry-run"], cwd=td)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("--backend tpu", res.stdout)
            self.assertIn("--moe-mode capacity", res.stdout)
            self.assertIn("--preset 0.1b", res.stdout)
            self.assertIn("--lr 8e-4", res.stdout)
            self.assertNotIn("--mix xuexi", res.stdout)   # v5 既定 0.0
            self.assertIn("PJRT_DEVICE=TPU", res.stdout)
            res = run(["bash", str(td / "scripts" / "kaggle_train_tpu.sh"), "--dry-run",
                       "--xuexi-ratio", "0.05"], cwd=td)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("--mix xuexi=0.05", res.stdout)
            # -x 属性
            mode = (td / "scripts" / "kaggle_train_tpu.sh").stat().st_mode
            self.assertTrue(mode & stat.S_IXUSR)

    def test_run_mac_demo_prefers_outputs_latest(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            scripts = td / "scripts"
            scripts.mkdir()
            shutil.copy(ROOT / "scripts" / "run_mac_demo.sh", scripts / "run_mac_demo.sh")
            fake_py = td / "fake_python.sh"
            fake_py.write_text("#!/usr/bin/env bash\necho \"FAKE_PY $*\"\n", encoding="utf-8")
            fake_py.chmod(0o755)
            env = dict(os.environ)
            env["PYTHON"] = str(fake_py)

            def make_bundle(d: Path):
                d.mkdir(parents=True, exist_ok=True)
                (d / "config.json").write_text("{}", encoding="utf-8")
                (d / "tokenizer.json").write_text("{}", encoding="utf-8")
                (d / "model.safetensors").write_text("x", encoding="utf-8")

            make_bundle(td / "outputs" / "latest")
            make_bundle(td / "outputs" / "kouun-0.05b")
            res = run(["bash", str(scripts / "run_mac_demo.sh")], cwd=td, env=env)
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertIn("FAKE_PY scripts/chat.py --bundle outputs/latest", res.stdout)
            self.assertNotIn("--bundle outputs/kouun-0.05b", res.stdout)

            # latest が無ければ kouun-0.05b にフォールバック
            shutil.rmtree(td / "outputs" / "latest")
            res = run(["bash", str(scripts / "run_mac_demo.sh")], cwd=td, env=env)
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertIn("FAKE_PY scripts/chat.py --bundle outputs/kouun-0.05b", res.stdout)


if __name__ == "__main__":
    unittest.main()
