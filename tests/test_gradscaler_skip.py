"""回帰テスト: FP16 GradScaler の非有限スキップ経路 (v4 実走 step 2621 で顕在化した不具合)。

- 非有限 loss/grad で step をスキップするとき、scaler.unscale_(optimizer) 済みのまま
  scaler.update() を呼ばずに continue すると、次 step の unscale_() が
  ``RuntimeError: unscale_() has already been called on this optimizer since the last update().``
  で落ちる。
- CPU の ``torch.amp.GradScaler("cpu", enabled=True)`` で同じ経路を再現し、
  (1) 旧経路 (update なし) は実際にその例外を出すこと、
  (2) ``finalize_skipped_step()`` が update() を呼び次 step に進めること、
  (3) ``train.main()`` の学習ループが 1 step 目の非有限損失でスキップしても
      2 step 目を実行し、scaler のスケールがバックオフしていること
  を検証する。
"""
from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from tests._common import TINY_TEXT, build_tiny_tokenizer  # noqa: E402


class GradScalerSkipUnitTest(unittest.TestCase):
    @staticmethod
    def _make_cpu_scaler(init_scale: float = 1024.0):
        w = torch.nn.Parameter(torch.ones(4, dtype=torch.float32))
        opt = torch.optim.SGD([w], lr=0.1)
        scaler = torch.amp.GradScaler("cpu", enabled=True, init_scale=init_scale)
        return scaler, w, opt

    def test_unscale_without_update_raises_on_next_unscale(self):
        """修正前の経路 (unscale_ の後 update() せず continue) の再現。"""
        scaler, w, opt = self._make_cpu_scaler()
        opt.zero_grad(set_to_none=True)
        scaler.scale((w * float("inf")).sum()).backward()
        scaler.unscale_(opt)
        self.assertFalse(bool(torch.isfinite(w.grad).all()))
        # update() を呼ばずに次の step へ → 二重 unscale_ で例外
        with self.assertRaisesRegex(RuntimeError, "already been called on this optimizer"):
            scaler.unscale_(opt)

    def test_finalize_skipped_step_allows_next_step(self):
        from scripts.train import finalize_skipped_step

        scaler, w, opt = self._make_cpu_scaler(init_scale=1024.0)
        scale0 = scaler.get_scale()

        # step 1: 非有限勾配 → unscale_ 済み → スキップ後始末
        opt.zero_grad(set_to_none=True)
        scaler.scale((w * float("inf")).sum()).backward()
        scaler.unscale_(opt)
        self.assertFalse(bool(torch.isfinite(w.grad).all()))
        finalize_skipped_step(scaler, opt)
        self.assertIsNone(w.grad)
        self.assertEqual(scaler.get_scale(), scale0 * 0.5)  # backoff_factor=0.5

        # step 2: 有限勾配 → unscale_ が例外にならず、optimizer が実際に更新される
        before = w.detach().clone()
        scaler.scale(w.sum()).backward()
        scaler.unscale_(opt)  # ← 修正前はここで RuntimeError
        self.assertTrue(bool(torch.isfinite(w.grad).all()))
        scaler.step(opt)
        scaler.update()
        self.assertFalse(bool(torch.equal(before, w.detach())))

    def test_finalize_skipped_step_is_noop_when_scaler_disabled(self):
        from scripts.train import finalize_skipped_step

        w = torch.nn.Parameter(torch.ones(3))
        opt = torch.optim.SGD([w], lr=0.1)
        scaler = torch.amp.GradScaler("cpu", enabled=False)
        w.grad = torch.ones_like(w)
        finalize_skipped_step(scaler, opt)
        self.assertIsNone(w.grad)
        self.assertFalse(scaler.is_enabled())


class GradScalerSkipTrainLoopTest(unittest.TestCase):
    """train.main() を CPU 上で GradScaler 有効扱いにして実走する結合テスト。"""

    def test_skip_on_step0_then_step1_runs(self):
        import scripts.train as T

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            tok_path = td / "tokenizer.json"
            build_tiny_tokenizer(vocab_size=160, save_path=str(tok_path))
            corpus = td / "corpus.jsonl"
            with open(corpus, "w", encoding="utf-8") as f:
                for i in range(40):
                    f.write(json.dumps({"text": TINY_TEXT}, ensure_ascii=False) + "\n")
            out = td / "out"
            out.mkdir()

            argv = [
                "--data", str(corpus), "--tokenizer", str(tok_path), "--out", str(out),
                "--tiny-model", "--vocab-size", "auto", "--backend", "cpu",
                "--head-mode", "full", "--ce-mode", "full",
                "--steps", "3", "--seq-len", "16", "--micro-batch", "2", "--grad-accum", "1",
                "--warmup-steps", "1", "--lr", "1e-3", "--save-every", "0",
                "--log-every", "1", "--eval-every", "0", "--seed", "7", "--no-cache",
            ]

            real_gs = torch.amp.GradScaler
            created = []

            def cpu_scaler(device="cuda", enabled=True, **kw):
                s = real_gs("cpu", enabled=bool(enabled), **kw)
                created.append(s)
                return s

            orig_loss = T.compute_kouun_loss_tensors
            state = {"nan_done": False}

            def nan_on_first_train_step(logits, mtp_logits, labels, mtp_weight, **kw):
                loss, met = orig_loss(logits, mtp_logits, labels, mtp_weight, **kw)
                # initial/final eval は no_grad の logits なので requires_grad=False。
                # 学習ループ (backward するので requires_grad=True) の 1 回目だけ NaN を混ぜる。
                if loss.requires_grad and not state["nan_done"]:
                    state["nan_done"] = True
                    loss = loss * float("nan")
                    met = dict(met)
                    met["loss"] = loss.detach()
                return loss, met

            buf = io.StringIO()
            with mock.patch.object(T, "scaler_enabled", lambda device, dtype: True), \
                    mock.patch.object(torch.amp, "GradScaler", cpu_scaler), \
                    mock.patch.object(T, "compute_kouun_loss_tensors", nan_on_first_train_step), \
                    redirect_stdout(buf):
                T.main(argv)
            text = buf.getvalue()

            self.assertTrue(state["nan_done"])
            self.assertEqual(len(created), 1)
            scaler = created[0]
            self.assertTrue(scaler.is_enabled())
            # 1 step 目をスキップしたのでスケールが半分にバックオフしている
            # (update() が呼ばれていなければ更新もされず、2 step 目で例外になる)
            self.assertEqual(scaler.get_scale(), 65536.0 * 0.5)

            self.assertIn("skipped=1", text)
            self.assertIn("非有限 loss/grad を検知したためこの step をスキップしました", text)

            log = json.loads((out / "training_log.json").read_text(encoding="utf-8"))
            rows = log["rows"]
            self.assertEqual(len(rows), 3)
            self.assertTrue(rows[0].get("skipped", False))
            self.assertEqual(rows[0].get("reason"), "nonfinite_loss")
            for i in (1, 2):
                self.assertFalse(rows[i].get("skipped", False))
                self.assertNotIn("nan", str(rows[i].get("loss")).lower())
            self.assertEqual(log["summary"]["skipped_steps"], 1)


if __name__ == "__main__":
    unittest.main()
