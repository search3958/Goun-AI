"""v5 機能テスト。

- ⑥ Sequence Packing + Boundary Masking (Attention ブロック対角 causal + sink / SSM 境界リセット)
- ③ Response-Weighted Loss (SFT 回答部分の重み付け)
- ⑤ Unlikelihood / Repetition Control (直近ウィンドウ内の既出トークン抑制)
- ⑨ Token-Based LR Schedule + 完全 Resume (training_state.pt, MuonAdamW state_dict)
- ⑦ EMA 最終比較採用 (raw vs EMA を同じ固定 eval で比較)
- ⑧ データ純化 (正規化完全重複 + Shingle MinHash 近重複 + 壊れ文) と Repetition-Aware Sampling
- ① Adaptive Data Curriculum (ステージ進行 + val loss 適応 + DDP 重み同期)
- ⑩ Fixed Evaluation Suite (eval/fixed_eval_suite.json + scripts/eval_suite.py) と chat --mode auto 既定
- 0.1B 既定プリセット (vocab=16384 で総 ~74M / active ~39M)
"""
from __future__ import annotations

import json
import os
import shutil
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
# ⑥ Boundary Mask
# ---------------------------------------------------------------------------
class BoundaryMaskTest(unittest.TestCase):
    def test_attention_blocks_cross_document_reference_and_keeps_sink(self):
        from kouun.components import KouunAttention
        from tests._common import make_tiny_config

        torch.manual_seed(0)
        cfg = make_tiny_config(vocab_size=256).with_overrides(
            d_model=128, n_q_heads=2, n_kv_heads=1, head_dim=64)
        att = KouunAttention(cfg).eval()
        x = torch.randn(1, 10, 128)
        doc = torch.tensor([[0, 0, 0, 0, 0, 1, 1, 1, 1, 1]])
        with torch.no_grad():
            full = att(x)
            blk = att(x, doc_ids=doc)
            # 文書 0 の出力は causal なので境界マスクの有無で不変 (sink 含め同一)
            self.assertLess((blk[:, :5] - full[:, :5]).abs().max().item(), 1e-6)
            # 文書 0 のトークンを変えても文書 1 の出力は変わらない (境界マスク)
            x2 = x.clone()
            x2[:, :5] += 4.0
            blk2 = att(x2, doc_ids=doc)
            full2 = att(x2)
        self.assertLess((blk[:, 5:] - blk2[:, 5:]).abs().max().item(), 1e-6)
        # 境界マスクなしでは文書 1 の出力が文書 0 の変化に影響される (=漏れている)
        self.assertGreater((full[:, 5:] - full2[:, 5:]).abs().max().item(), 1e-4)
        # sink ロジットを変えると文書 1 の出力も変わる (sink が維持されている)
        with torch.no_grad():
            att.sink_logits += 1.0
            blk3 = att(x, doc_ids=doc)
        self.assertGreater((blk[:, 5:] - blk3[:, 5:]).abs().max().item(), 1e-6)

    def test_ssd_chunked_doc_boundary_matches_sequential_reset(self):
        from kouun.components import ssd_chunked

        torch.manual_seed(0)
        B, T, H, P, N, G = 2, 30, 4, 8, 16, 2
        x = torch.randn(B, T, H, P)
        dt = torch.rand(B, T, H) * 0.1 + 0.01
        Bm = torch.randn(B, T, G, N) * 0.2
        Cm = torch.randn(B, T, G, N) * 0.2
        A = -torch.rand(H) - 0.1
        D = torch.randn(H)
        doc = torch.zeros(B, T, dtype=torch.long)
        doc[:, 10:15] = 1
        doc[:, 15:] = 2

        def seq_reset(x, dt, Bm, Cm, A, D, doc):
            rep = H // G
            Bx = Bm.repeat_interleave(rep, dim=2)
            Cx = Cm.repeat_interleave(rep, dim=2)
            h = x.new_zeros(B, H, P, N)
            ys = []
            for t in range(T):
                if t > 0:
                    reset = (doc[:, t] == doc[:, t - 1]).view(B, 1, 1, 1).float()
                    h = h * reset
                a = torch.exp(dt[:, t] * A.view(1, H)).view(B, H, 1, 1)
                xt = x[:, t]
                h = a * h + dt[:, t].view(B, H, 1, 1) * xt.unsqueeze(-1) * Bx[:, t].unsqueeze(2)
                ys.append(torch.einsum("bhpn,bhn->bhp", h, Cx[:, t]) + D.view(1, H, 1) * xt)
            return torch.stack(ys, 1)

        y = ssd_chunked(x, dt, Bm, Cm, A, D, chunk_size=8, ngroups=G, doc_ids=doc)
        yr = seq_reset(x, dt, Bm, Cm, A, D, doc)
        self.assertLess((y - yr).abs().max().item(), 1e-5)
        # 文書 0 のトークンを変えても文書 1・2 の SSM 出力は変わらない
        x2 = x.clone()
        x2[:, :10] += 3.0
        y2 = ssd_chunked(x2, dt, Bm, Cm, A, D, chunk_size=8, ngroups=G, doc_ids=doc)
        self.assertLess((y[:, 10:] - y2[:, 10:]).abs().max().item(), 1e-6)
        # 境界位置が chunk 境界 (8, 16) でも一致
        for b in (8, 16):
            d2 = torch.zeros(B, T, dtype=torch.long)
            d2[:, b:] = 1
            a = ssd_chunked(x, dt, Bm, Cm, A, D, chunk_size=8, ngroups=G, doc_ids=d2)
            ar = seq_reset(x, dt, Bm, Cm, A, D, d2)
            self.assertLess((a - ar).abs().max().item(), 1e-5)

    def test_model_forward_with_doc_ids_runs_and_backprops(self):
        from kouun.data import doc_ids_from_tokens
        from tests._common import make_tiny_model

        model, cfg = make_tiny_model(seed=5, vocab_size=256)
        model.train()
        ids = torch.tensor([[0, 12, 13, 14, 1, 0, 21, 22, 23, 1]])
        doc_ids = doc_ids_from_tokens(ids, bos_id=cfg.bos_token_id)
        self.assertTrue(torch.equal(doc_ids[0], torch.tensor([1, 1, 1, 1, 1, 2, 2, 2, 2, 2])))
        logits, mtp = model(ids, doc_ids=doc_ids)
        loss = logits.float().pow(2).mean()
        loss.backward()
        self.assertTrue(torch.isfinite(loss).item())
        self.assertIsNotNone(model.embed_tokens.weight.grad)


# ---------------------------------------------------------------------------
# ③ Response-Weighted Loss
# ---------------------------------------------------------------------------
class ResponseWeightedLossTest(unittest.TestCase):
    def test_weight_mask_prompt_vs_response_and_pretraining(self):
        from kouun.losses import build_sft_token_weights
        from tests._common import build_tiny_tokenizer

        tok = build_tiny_tokenizer(vocab_size=160)
        ans_pat = [tok.encode(s, add_special_tokens=False).ids for s in ("\n## 回答\n", "## 回答\n", "\n## Response\n", "## Response\n")]
        ins_pat = [tok.encode(s, add_special_tokens=False).ids for s in ("\n## 指示\n", "## 指示\n", "\n## Instruction\n", "## Instruction\n")]

        def enc(text):
            return tok.encode(text, add_special_tokens=False).ids

        ja = "## 指示\n京都は？\n## 回答\n日本の都市です。"
        en = "## Instruction\nWhat is Python?\n## Response\nA programming language."
        raw = "こんにちは。日本の首都は東京です。"
        rows = []
        for t in (ja, en, raw):
            ids = [0] + enc(t) + [1]
            rows.append(ids)
        T = max(len(r) for r in rows)
        padded = torch.zeros((3, T), dtype=torch.long)
        for i, r in enumerate(rows):
            padded[i, :len(r)] = torch.tensor(r)
        w = build_sft_token_weights(padded, ans_pat, ins_pat, prompt_weight=0.2,
                                    response_weight=1.0, bos_id=0)
        self.assertIsNotNone(w)
        # 日本語: 「## 回答\n」の後は 1.0、その前の指示は 0.2
        ja_ids = rows[0]
        ans_hdr = enc("## 回答\n")
        hdr_pos = None
        for s in range(len(ja_ids) - len(ans_hdr) + 1):
            if ja_ids[s:s + len(ans_hdr)] == ans_hdr:
                hdr_pos = s + len(ans_hdr)
                break
        self.assertIsNotNone(hdr_pos)
        self.assertAlmostEqual(float(w[0, hdr_pos - 1]), 0.2, places=5)   # ヘッダ末尾はプロンプト
        self.assertAlmostEqual(float(w[0, hdr_pos]), 1.0, places=5)       # 回答の先頭
        self.assertAlmostEqual(float(w[0, hdr_pos + 1]), 1.0, places=5)
        self.assertAlmostEqual(float(w[0, 2]), 0.2, places=5)             # 指示中
        # 英語も同様に回答部分 1.0 / プロンプト 0.2
        self.assertEqual(sorted(set(round(float(x), 3) for x in w[1, :len(rows[1])].tolist())), [0.2, 1.0])
        # 通常の事前学習文書はすべて 1.0 のまま
        self.assertTrue(torch.allclose(w[2, :len(rows[2])], torch.ones(len(rows[2]))))
        # 1.0/1.0 なら None (重み付けなし)
        self.assertIsNone(build_sft_token_weights(padded, ans_pat, ins_pat, 1.0, 1.0, bos_id=0))

    def test_weighted_ce_matches_manual_and_differs_from_unweighted(self):
        from kouun.losses import linear_ce_terms, linear_ce_tensor

        torch.manual_seed(0)
        N, D, V = 12, 8, 20
        h = torch.randn(N, D, requires_grad=True)
        head = torch.nn.Linear(D, V, bias=False)
        tgt = torch.randint(0, V, (N,))
        w = torch.ones(N)
        w[:6] = 0.2
        base, _, _, ul0 = linear_ce_terms(h, head, tgt, loss_weights=None)
        weighted, _, _, ul1 = linear_ce_terms(h, head, tgt, loss_weights=w)
        logits = head(h).float()
        ce_tok = torch.nn.functional.cross_entropy(logits, tgt, reduction="none")
        expect = (ce_tok * w).sum() / w.sum()
        self.assertAlmostEqual(float(weighted), float(expect), places=5)
        self.assertNotAlmostEqual(float(weighted), float(base), places=4)
        self.assertEqual(float(ul0), 0.0)
        self.assertEqual(float(ul1), 0.0)
        weighted.backward()
        self.assertIsNotNone(h.grad)
        # chunked でも同じ値
        torch.manual_seed(1)
        h2 = h.detach().clone().requires_grad_(True)
        weighted_chunk, _, _, _ = linear_ce_terms(h2, head, tgt, loss_weights=w, chunk_size=5)
        self.assertAlmostEqual(float(weighted_chunk), float(expect), places=5)
        # 後方互換: linear_ce_tensor は従来通り 3 値を返す
        out = linear_ce_tensor(h.detach(), head, tgt)
        self.assertEqual(len(out), 3)


# ---------------------------------------------------------------------------
# ⑤ Unlikelihood
# ---------------------------------------------------------------------------
class UnlikelihoodTest(unittest.TestCase):
    def test_repeated_target_mask_window_and_doc_boundaries(self):
        from kouun.losses import repeated_target_mask

        # 0=bos, 1=eos
        ids = torch.tensor([[0, 5, 6, 5, 7, 1, 0, 5, 8, 9, 5, 1]])
        m = repeated_target_mask(ids, window=8, bos_id=0, ignore_ids=(0, 1))
        # pos3 の 5 は直近 8 以内 (pos1) に既出 → True
        self.assertTrue(bool(m[0, 3]))
        # pos6 は bos → False
        self.assertFalse(bool(m[0, 6]))
        # pos10 の 5 は同じ文書内の pos7 が既出 → True (文書 2)
        self.assertTrue(bool(m[0, 10]))
        # 文書をまたいだ既出は無視: window を大きくしても pos7 は文書 1 の 5 を参照しない
        self.assertFalse(bool(m[0, 7]))
        # window を小さくすると pos10 の 5 は窓外 (距離 3 > 2) → False
        m2 = repeated_target_mask(ids, window=2, bos_id=0, ignore_ids=(0, 1))
        self.assertFalse(bool(m2[0, 10]))
        self.assertTrue(bool(m2[0, 3]))

    def test_unlikelihood_term_suppresses_repeats(self):
        from kouun.losses import linear_ce_terms

        torch.manual_seed(3)
        N, D, V = 16, 8, 32
        h = torch.randn(N, D, requires_grad=True)
        head = torch.nn.Linear(D, V, bias=False)
        tgt = torch.randint(0, V, (N,))
        rm = torch.zeros(N, dtype=torch.bool)
        rm[::2] = True
        # 重み 0 でも repeat_mask があればグラフは同じ、値は素の CE と同じ
        ce0, _, _, ul0 = linear_ce_terms(h, head, tgt, repeat_mask=rm, unlikelihood_weight=0.0)
        plain, _, _, _ = linear_ce_terms(h, head, tgt)
        self.assertAlmostEqual(float(ce0), float(plain), places=6)
        self.assertGreater(float(ul0), 0.0)
        # 係数 > 0 で loss が増え、ul は log(1-p) ベースで 0 以上
        tot, _, _, ul = linear_ce_terms(h, head, tgt, repeat_mask=rm, unlikelihood_weight=0.05)
        self.assertGreater(float(tot), float(ce0))
        self.assertGreater(float(ul), 0.0)
        # repeat 位置がないマスクなら ul は 0
        empty = torch.zeros(N, dtype=torch.bool)
        _, _, _, ul_e = linear_ce_terms(h, head, tgt, repeat_mask=empty, unlikelihood_weight=0.05)
        self.assertAlmostEqual(float(ul_e), 0.0, places=6)
        # 反復位置の正解トークンの logit を上げると p が上がり ul も増える
        torch.manual_seed(3)
        N2, D2, V2 = 8, 6, 16
        h2 = torch.randn(N2, D2)
        head2 = torch.nn.Linear(D2, V2, bias=False)
        tgt2 = torch.tensor([5, 1, 2, 3, 4, 6, 7, 8])
        rm2 = torch.zeros(N2, dtype=torch.bool)
        rm2[0] = True
        _, _, _, ul_a = linear_ce_terms(h2, head2, tgt2, repeat_mask=rm2, unlikelihood_weight=0.05)
        with torch.no_grad():
            head2.weight[tgt2[0]] *= 3.0
        _, _, _, ul_b = linear_ce_terms(h2, head2, tgt2, repeat_mask=rm2, unlikelihood_weight=0.05)
        self.assertGreater(float(ul_b), float(ul_a))
        tot.backward()
        self.assertIsNotNone(h.grad)

    def test_logits_path_unlikelihood_metric(self):
        from scripts.train import compute_kouun_loss_tensors

        torch.manual_seed(4)
        B, T, V = 2, 10, 24
        logits = torch.randn(B, T, V, requires_grad=True)
        labels = torch.tensor([[0, 3, 4, 3, 5, 1, 0, 6, 7, 6], [0, 8, 9, 9, 1, 0, 2, 2, 2, 1]])
        rm = torch.zeros(B, T, dtype=torch.bool)
        rm[:, 3] = True
        loss, met = compute_kouun_loss_tensors(logits, None, labels, 0.0, repeat_mask=rm,
                                               unlikelihood_weight=0.05)
        plain, _ = compute_kouun_loss_tensors(logits, None, labels, 0.0)
        self.assertGreater(float(met["unlikelihood_loss"]), 0.0)
        self.assertAlmostEqual(float(loss - plain), 0.05 * float(met["unlikelihood_loss"]), places=5)


# ---------------------------------------------------------------------------
# ⑨ Token-Based LR + 完全 Resume
# ---------------------------------------------------------------------------
class TokenLRAndResumeTest(unittest.TestCase):
    def test_lr_at_tokens_matches_step_schedule_and_never_resets(self):
        from scripts.train import lr_at, lr_at_tokens

        tps = 48
        for schedule in ("cosine", "wsd"):
            for step in (0, 1, 3, 7, 15):
                a = lr_at(step, 20, 8e-4, warmup_steps=3, min_lr_ratio=0.1, schedule=schedule)
                b = lr_at_tokens(step * tps, 20 * tps, tps, 8e-4, warmup_steps=3,
                                 min_lr_ratio=0.1, schedule=schedule)
                self.assertAlmostEqual(a, b, places=12)
        # 途中トークンでも単調な進捗: 半分経過地点の lr は base まで戻らず、min より大きい
        mid = lr_at_tokens(10 * tps, 20 * tps, tps, 8e-4, warmup_steps=3, schedule="cosine")
        self.assertLess(mid, 8e-4 * 0.9)
        self.assertGreater(mid, 8e-4 * 0.1)
        # total_tokens を直接指定した場合も token 基準で同じ
        a = lr_at_tokens(7 * tps, 20 * tps, tps, 8e-4, warmup_steps=2, schedule="wsd")
        b = lr_at(7, 20, 8e-4, warmup_steps=2, schedule="wsd")
        self.assertAlmostEqual(a, b, places=12)

    def test_muon_adamw_state_dict_roundtrip(self):
        from kouun.optim import MuonAdamW
        from tests._common import make_tiny_model

        model_a, _ = make_tiny_model(seed=1, vocab_size=256)
        model_b, _ = make_tiny_model(seed=1, vocab_size=256)

        def groups(m):
            muon, other = [], []
            for p in m.parameters():
                if p.ndim == 3:
                    muon.append(p)
                else:
                    other.append(p)
            return [{"params": other, "use_muon": False}, {"params": muon, "use_muon": True}]

        opt_a = MuonAdamW(groups(model_a), lr=1e-2, use_fused=False)
        opt_b = MuonAdamW(groups(model_b), lr=1e-2, use_fused=False)
        opt_a.step()   # ダミー
        for m in (model_a, model_b):
            m.train()
        x = torch.randint(4, 250, (2, 8))
        for _ in range(2):
            for m, opt in ((model_a, opt_a), (model_b, opt_b)):
                opt.zero_grad(set_to_none=True)
                logits, _ = m(x)
                logits.float().pow(2).mean().backward()
                opt.step()
        # A の状態をディスク経由で保存 → B にロード (別テンソルになる) → 同じ勾配で 1 step 進めると完全一致
        import io
        buf = io.BytesIO()
        torch.save(opt_a.state_dict(), buf)
        buf.seek(0)
        sd = torch.load(buf, weights_only=False)
        self.assertIn("_adamw_state", sd)
        self.assertIsNotNone(sd["_adamw_state"])
        opt_b.load_state_dict(sd)
        for p in model_b.parameters():
            p.grad = None
        for p in model_a.parameters():
            p.grad = None
        logits_a, _ = model_a(x)
        logits_a.float().pow(2).mean().backward()
        logits_b, _ = model_b(x)
        logits_b.float().pow(2).mean().backward()
        opt_a.step()
        opt_b.step()
        for pa, pb in zip(model_a.parameters(), model_b.parameters()):
            self.assertLess((pa.detach() - pb.detach()).abs().max().item(), 1e-6)

    def test_train_resume_restores_optimizer_and_token_lr_continuity(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            corpus = td / "c.jsonl"
            corpus.write_text("".join(
                json.dumps({"text": f"日本語の百科事典の記事 {i}。京都の歴史と文化について説明します。" * 2},
                           ensure_ascii=False) + "\n" for i in range(30)), encoding="utf-8")
            out = td / "out"
            out.mkdir()
            res = run([sys.executable, str(ROOT / "scripts" / "train_tokenizer.py"),
                       "--data", str(corpus), "--out", str(out / "tokenizer.json"), "--vocab-size", "400"])
            self.assertEqual(res.returncode, 0, res.stderr)
            base_cmd = [
                sys.executable, str(ROOT / "scripts" / "train.py"),
                "--data", str(corpus), "--tokenizer", str(out / "tokenizer.json"), "--out", str(out),
                "--tiny-model", "--vocab-size", "auto", "--seq-len", "24", "--micro-batch", "2",
                "--warmup-steps", "2", "--lr", "8e-3", "--lr-schedule", "cosine",
                "--save-every", "0", "--log-every", "1", "--seed", "7", "--ce-mode", "full",
            ]
            res = run(base_cmd + ["--steps", "4"])
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertTrue((out / "training_state.pt").exists())
            st = torch.load(out / "training_state.pt", map_location="cpu", weights_only=False)
            self.assertEqual(st["format"], "kouun_training_state_v5")
            self.assertEqual(st["step"], 4)
            tps = 2 * 24
            self.assertEqual(st["tokens_seen"], 4 * tps)
            self.assertIn("optimizer", st)

            # 再開: 同じ --steps を 8 に伸ばして続きから (step 4 → 7)
            res = run(base_cmd + ["--steps", "8", "--resume", str(out)])
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertIn("完全復元", res.stdout)
            log = json.loads((out / "training_log.json").read_text(encoding="utf-8"))
            rows = log["rows"]
            self.assertEqual([r["step"] for r in rows], [4, 5, 6, 7])
            # tokens_seen が継続している (最初の再開 step 終了時 = 5 * tps)
            self.assertEqual(rows[0]["tokens_seen"], 5 * tps)
            # LR が base/warmup に戻り直さない: token 基準の理論値と一致
            from scripts.train import lr_at_tokens
            expected_lr0 = lr_at_tokens(4 * tps, 8 * tps, tps, 8e-3, warmup_steps=2,
                                        min_lr_ratio=0.1, schedule="cosine")
            self.assertAlmostEqual(rows[0]["lr"], expected_lr0, places=8)
            self.assertLess(rows[0]["lr"], 8e-3 * 0.95)   # 8e-3 に戻っていない
            self.assertNotAlmostEqual(rows[0]["lr"], 8e-3 * 0.5, places=4)  # warmup step0 とも違う
            s = log["summary"]
            self.assertTrue(s["resumed_state_loaded"])
            self.assertFalse(s["resumed_from_weights_only"])
            self.assertEqual(s["steps_completed"], 8)

    def test_resume_from_weights_only_dir_is_marked(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            corpus = td / "c.jsonl"
            corpus.write_text("".join(
                json.dumps({"text": f"日本語の百科事典の記事 {i}。京都の歴史と文化について説明します。" * 2},
                           ensure_ascii=False) + "\n" for i in range(30)), encoding="utf-8")
            out = td / "out"
            out.mkdir()
            res = run([sys.executable, str(ROOT / "scripts" / "train_tokenizer.py"),
                       "--data", str(corpus), "--out", str(out / "tokenizer.json"), "--vocab-size", "400"])
            self.assertEqual(res.returncode, 0, res.stderr)
            cmd = [
                sys.executable, str(ROOT / "scripts" / "train.py"),
                "--data", str(corpus), "--tokenizer", str(out / "tokenizer.json"), "--out", str(out),
                "--tiny-model", "--vocab-size", "auto", "--seq-len", "24", "--micro-batch", "2",
                "--warmup-steps", "1", "--lr", "1e-3", "--save-every", "0", "--log-every", "1",
                "--seed", "7", "--ce-mode", "full",
            ]
            res = run(cmd + ["--steps", "2"])
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            # 旧 v2/v3/v4 相当: training_state.pt の無い重みのみディレクトリ
            old = td / "old"
            old.mkdir()
            for fn in ("config.json", "tokenizer.json", "model.safetensors"):
                if (out / fn).exists():
                    shutil.copy(out / fn, old / fn)
            res = run([
                sys.executable, str(ROOT / "scripts" / "train.py"),
                "--data", str(corpus), "--tokenizer", str(old / "tokenizer.json"), "--out", str(old),
                "--tiny-model", "--vocab-size", "auto", "--seq-len", "24", "--micro-batch", "2",
                "--warmup-steps", "1", "--lr", "1e-3", "--save-every", "0", "--log-every", "1",
                "--seed", "7", "--ce-mode", "full", "--steps", "2", "--resume", str(old),
            ])
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertIn("重みのみ", res.stdout)
            log = json.loads((old / "training_log.json").read_text(encoding="utf-8"))
            self.assertEqual(log["rows"][0]["step"], 0)
            self.assertTrue(log["summary"]["resumed_from_weights_only"])
            self.assertFalse(log["summary"]["resumed_state_loaded"])


# ---------------------------------------------------------------------------
# ⑦ EMA vs raw 比較
# ---------------------------------------------------------------------------
class EmaSelectionTest(unittest.TestCase):
    def test_ema_and_raw_eval_recorded_and_selected(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            corpus = td / "c.jsonl"
            corpus.write_text("".join(
                json.dumps({"text": f"日本語の百科事典の記事 {i}。京都の歴史と文化を説明します。" * 2},
                           ensure_ascii=False) + "\n" for i in range(30)), encoding="utf-8")
            out = td / "out"
            out.mkdir()
            res = run([sys.executable, str(ROOT / "scripts" / "train_tokenizer.py"),
                       "--data", str(corpus), "--out", str(out / "tokenizer.json"), "--vocab-size", "400"])
            self.assertEqual(res.returncode, 0, res.stderr)
            res = run([
                sys.executable, str(ROOT / "scripts" / "train.py"),
                "--data", str(corpus), "--tokenizer", str(out / "tokenizer.json"), "--out", str(out),
                "--tiny-model", "--vocab-size", "auto", "--steps", "5", "--seq-len", "24",
                "--micro-batch", "2", "--warmup-steps", "1", "--lr", "3e-3", "--save-every", "0",
                "--log-every", "1", "--seed", "7", "--ce-mode", "full",
                "--ema", "--ema-start-frac", "0.0", "--ema-decay", "0.9999",
            ])
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            log = json.loads((out / "training_log.json").read_text(encoding="utf-8"))
            s = log["summary"]
            self.assertIn(s["selected_weights"], ("ema", "raw"))
            self.assertIsNotNone(s["raw_eval_lm"])
            self.assertIsNotNone(s["ema_eval_lm"])
            if s["selected_weights"] == "ema":
                self.assertLessEqual(s["ema_eval_lm"], s["raw_eval_lm"])
                self.assertTrue(s["ema_used"])
            else:
                self.assertLess(s["raw_eval_lm"], s["ema_eval_lm"])
                self.assertFalse(s["ema_used"])
            meta = json.loads((out / "metadata.json").read_text(encoding="utf-8"))
            tr = meta["training"]
            self.assertEqual(tr["selected_weights"], s["selected_weights"])
            self.assertIn("ema_eval_lm", tr)
            self.assertIn("raw_eval_lm", tr)
            # 採用された重みで保存された model.safetensors の eval が最終 final_eval と一致する
            self.assertAlmostEqual(tr["final_eval"]["lm_loss"],
                                   s["ema_eval_lm"] if s["selected_weights"] == "ema" else s["raw_eval_lm"],
                                   places=6)


# ---------------------------------------------------------------------------
# ⑧ データ純化 + Repetition-Aware Sampling
# ---------------------------------------------------------------------------
class DedupAndRepetitionAwareTest(unittest.TestCase):
    def test_dedup_filter_exact_near_noise(self):
        from kouun.dedup import NearDuplicateFilter, is_noisy_text, normalize_text

        self.assertEqual(normalize_text("  ＡＢＣ   def\t\n"), "abc def")
        f = NearDuplicateFilter(enabled=True, near_dup=True, min_chars=16)
        base = "日本の首都は東京です。京都の四季は美しいです。歴史と文化があります。"
        self.assertEqual(f.accept(base), (True, "ok"))
        self.assertEqual(f.accept(base), (False, "exact"))
        ascii_txt = "The quick brown fox jumps over the lazy dog near the river bank today."
        self.assertEqual(f.accept(ascii_txt), (True, "ok"))
        self.assertEqual(f.accept("  " + ascii_txt.upper() + "\n")[0], False)   # 正規化で完全重複
        near = "日本の首都は東京です。京都の四季は美しいです。歴史と文化があります！"
        self.assertEqual(f.accept(near), (False, "near"))
        far = "Python is a programming language created by Guido van Rossum in 1991 and used worldwide today."
        self.assertEqual(f.accept(far), (True, "ok"))
        self.assertTrue(is_noisy_text("!!!" * 20))
        self.assertTrue(is_noisy_text("あ"))
        self.assertTrue(is_noisy_text("あ" * 40))
        st = f.stats.as_dict()
        self.assertGreaterEqual(st["exact_duplicates"], 2)
        self.assertGreaterEqual(st["near_duplicates"], 1)
        # 無効化すると素通し
        off = NearDuplicateFilter(enabled=False)
        self.assertEqual(off.accept(base), (True, "ok"))
        self.assertEqual(off.accept(base), (True, "ok"))

    def test_prepare_sft_dedup_on_by_default_and_off_option(self):
        from scripts.prepare_sft import prepare_sft

        fake = {
            "llm-jp/oasst2-33k-ja": [
                {"conversations": [{"role": "user", "content": "京都の四季は？"},
                                   {"role": "assistant", "content": "春は桜で秋は紅葉が美しいです。"}]},
                # 近重複 (感嘆符だけ違う)
                {"conversations": [{"role": "user", "content": "京都の四季は？"},
                                   {"role": "assistant", "content": "春は桜で秋は紅葉が美しいです！"}]},
                # 壊れ文ノイズ (記号過多)
                {"conversations": [{"role": "user", "content": "###"},
                                   {"role": "assistant", "content": "!!!!!???!!!!!???!!!!!" * 12}]},
            ],
            "databricks/databricks-dolly-15k": [
                {"instruction": "What is Python?", "context": "",
                 "response": "Python is a programming language."},
            ],
        }

        def loader(name, config, split):
            return iter(fake.get(name, []))

        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "sft.jsonl")
            m = prepare_sft(out, sources="oasst_ja,dolly_en", max_per_source=None,
                            loader=loader, verbose=False)
            self.assertEqual(m["total_docs"], 2)
            self.assertTrue(m["dedup"]["enabled"])
            st = m["dedup"]["stats"]
            self.assertGreaterEqual(st["near_duplicates"], 1)
            self.assertGreaterEqual(st["short_or_noise"], 1)
            # --no-dedup なら重複・ノイズも残る
            out2 = os.path.join(td, "sft_nodedup.jsonl")
            m2 = prepare_sft(out2, sources="oasst_ja,dolly_en", max_per_source=None,
                             loader=loader, verbose=False, dedup=False)
            self.assertGreaterEqual(m2["total_docs"], 4)
            self.assertFalse(m2["dedup"]["enabled"])
            # CLI --no-dedup が通る
            res = run([sys.executable, str(ROOT / "scripts" / "prepare_sft.py"),
                       "--dry-run", "--no-dedup", "--out", os.path.join(td, "cli", "sft.jsonl")])
            self.assertEqual(res.returncode, 0, res.stderr)

    def test_prepare_corpus_manifest_has_dedup_defaults(self):
        from scripts.prepare_corpus import prepare_corpus

        with tempfile.TemporaryDirectory() as td:
            m = prepare_corpus("starter", td, dry_run=True, verbose=False)
            self.assertTrue(m["dedup"]["enabled"])
            self.assertTrue(m["dedup"]["near_dup"])
            res = run([sys.executable, str(ROOT / "scripts" / "prepare_corpus.py"),
                       "--profile", "starter", "--dry-run", "--no-dedup", "--out-dir", td])
            self.assertEqual(res.returncode, 0, res.stderr)
            m2 = json.loads((Path(td) / "manifest.json").read_text(encoding="utf-8"))
            self.assertFalse(m2["dedup"]["enabled"])

    def test_repetition_aware_sampler_epoch_shuffle(self):
        from kouun.data import CorpusSampler

        flat = [i for i in range(300) for _ in range(1)]
        import numpy as np
        flat = np.arange(300, dtype=np.int32)
        s = CorpusSampler(flat, seq_len=10, seed=42, device="cpu", repetition_aware=True)
        starts = []
        for _ in range(30):
            ids, labels = s.sample(1)
            starts.append(int(ids[0, 0].item()))
        blocks = [x // 10 for x in starts]
        # 1 エポック (30 ブロック) のうち同じブロックは 1 回ずつ
        self.assertEqual(len(set(blocks)), 30)
        self.assertIn("repetition_aware", s.describe())
        # 既定 (False) は describe に付かず、ランダム抽出のまま
        s0 = CorpusSampler(flat, seq_len=10, seed=42, device="cpu")
        self.assertNotIn("repetition_aware", s0.describe())
        # 再現性
        s2 = CorpusSampler(flat, seq_len=10, seed=42, device="cpu", repetition_aware=True)
        ids2, _ = s2.sample(3)
        s3 = CorpusSampler(flat, seq_len=10, seed=42, device="cpu", repetition_aware=True)
        ids3, _ = s3.sample(3)
        self.assertTrue(torch.equal(ids2, ids3))


# ---------------------------------------------------------------------------
# ① Adaptive Data Curriculum
# ---------------------------------------------------------------------------
class CurriculumTest(unittest.TestCase):
    def _mixer(self, curriculum=True):
        import numpy as np
        from kouun.mixer import AdaptiveMixer

        arrays = {
            "wiki_ja": np.zeros(600, dtype=np.int32) + 1,
            "oasst_ja": np.zeros(600, dtype=np.int32) + 2,
        }
        return AdaptiveMixer(arrays, seq_len=32, seed=1, device="cpu", min_weight=0.01,
                             curriculum=curriculum, sft_blend=0.0)

    def test_curriculum_stage_progression_and_val_loss_update(self):
        from kouun.mixer import ROLE_DIALOGUE, ROLE_GENERAL, classify_source_role, curriculum_stage

        self.assertEqual(classify_source_role("wiki_ja.jsonl"), ROLE_GENERAL)
        self.assertEqual(classify_source_role("oasst_ja.jsonl"), ROLE_DIALOGUE)
        self.assertEqual(classify_source_role("sft.jsonl"), ROLE_DIALOGUE)
        self.assertEqual(curriculum_stage(0.1)[0], "general")
        self.assertEqual(curriculum_stage(0.5)[0], "mixed")
        self.assertEqual(curriculum_stage(0.9)[0], "sft")

        m = self._mixer(curriculum=True)
        w_early = m.apply_curriculum(0.1)
        self.assertGreater(w_early["wiki_ja"], 0.7)       # 初期: 一般文中心
        self.assertLess(w_early["oasst_ja"], 0.3)
        w_mid = m.apply_curriculum(0.5)
        self.assertAlmostEqual(w_mid["wiki_ja"], 0.5, places=2)   # 中盤: 説明/会話混合
        self.assertAlmostEqual(w_mid["oasst_ja"], 0.5, places=2)
        w_late = m.apply_curriculum(0.9)
        self.assertGreater(w_late["oasst_ja"], 0.7)       # 後半: 会話・SFT 80%
        self.assertLess(w_late["wiki_ja"], 0.3)
        self.assertEqual(m.last_stage, "sft")
        # update(val_losses, progress) でもステージが適用される
        new_w = m.update({"wiki_ja": 3.0, "oasst_ja": 2.0}, progress=0.1)
        self.assertGreater(new_w["wiki_ja"], 0.7)
        self.assertEqual(m.history[-1]["stage"], "general")
        info = m.curriculum_info()
        self.assertIn("role_targets", info)
        self.assertIn("role_totals", info)
        # curriculum off ならステージで上書きしない
        m_off = self._mixer(curriculum=False)
        before = m_off.weights.copy()
        m_off.apply_curriculum(0.1)
        self.assertTrue((m_off.weights == before).all())

    def test_ddp_curriculum_weights_broadcast_sync(self):
        import torch.multiprocessing as mp

        with tempfile.TemporaryDirectory() as td:
            init_file = os.path.join(td, "init")
            out_file = os.path.join(td, "weights.pt")
            mp.spawn(_curriculum_ddp_worker, args=(2, init_file, out_file), nprocs=2, join=True)
            res = torch.load(out_file, weights_only=False)
            self.assertEqual(len(res), 2)
            self.assertLess(max(abs(a - b) for a, b in zip(res[0], res[1])), 1e-9)
            self.assertGreater(res[0][0], 0.7)   # rank0 の早期ステージ配分が伝播している


def _curriculum_ddp_worker(rank, world_size, init_file, out_file):
    import numpy as np
    import torch.distributed as dist
    from kouun.mixer import AdaptiveMixer

    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size)
    try:
        arrays = {"wiki_ja": np.zeros(600, dtype=np.int32) + 1,
                  "oasst_ja": np.zeros(600, dtype=np.int32) + 2}
        m = AdaptiveMixer(arrays, seq_len=32, seed=1 + rank, device="cpu", min_weight=0.01,
                          curriculum=True, sft_blend=0.0)
        t = torch.zeros(len(m.names), dtype=torch.float64)
        if rank == 0:
            m.update({"wiki_ja": 3.0, "oasst_ja": 2.0}, progress=0.1)
            t = m.weights_tensor()
        dist.broadcast(t, src=0)
        m.set_weights_from_vector(t)
        if rank == 0:
            torch.save([m.weights.tolist()], os.path.join(os.path.dirname(init_file), "r0.pt"))
        dist.barrier()
        r0 = torch.load(os.path.join(os.path.dirname(init_file), "r0.pt"), weights_only=False)[0]
        torch.save([r0, m.weights.tolist()], out_file) if rank == 1 else None
    finally:
        dist.destroy_process_group()


# ---------------------------------------------------------------------------
# ⑩ Fixed Eval Suite + chat --mode auto 既定
# ---------------------------------------------------------------------------
class EvalSuiteAndChatTest(unittest.TestCase):
    def test_fixed_eval_suite_file_and_repetition_metric(self):
        from scripts.eval_suite import load_suite, repetition_rate

        suite = load_suite(str(ROOT / "eval" / "fixed_eval_suite.json"))
        items = suite["items"]
        self.assertTrue(12 <= len(items) <= 16)
        cats = {it["category"] for it in items}
        for c in ("greeting", "factual_knowledge", "explanation", "code", "summarization",
                  "repetition_resistance"):
            self.assertIn(c, cats)
        langs = {it["language"] for it in items}
        self.assertEqual(langs, {"ja", "en"})
        self.assertEqual(len({it["id"] for it in items}), len(items))
        self.assertGreater(repetition_rate("abcdabcdabcdabcd"), 0.3)
        self.assertEqual(repetition_rate("abcdefghij"), 0.0)

    def test_eval_suite_runs_on_tiny_bundle_and_saves_json(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            corpus = td / "c.jsonl"
            corpus.write_text("".join(
                json.dumps({"text": f"日本語の百科事典の記事 {i}。京都の歴史と文化について説明します。" * 2},
                           ensure_ascii=False) + "\n" for i in range(20)), encoding="utf-8")
            out = td / "out"
            out.mkdir()
            res = run([sys.executable, str(ROOT / "scripts" / "train_tokenizer.py"),
                       "--data", str(corpus), "--out", str(out / "tokenizer.json"), "--vocab-size", "300"])
            self.assertEqual(res.returncode, 0, res.stderr)
            res = run([
                sys.executable, str(ROOT / "scripts" / "train.py"),
                "--data", str(corpus), "--tokenizer", str(out / "tokenizer.json"), "--out", str(out),
                "--tiny-model", "--vocab-size", "auto", "--steps", "2", "--seq-len", "20",
                "--micro-batch", "2", "--warmup-steps", "1", "--lr", "1e-3", "--save-every", "0",
                "--log-every", "1", "--seed", "7", "--ce-mode", "full",
            ])
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            report_path = td / "eval_suite.json"
            res = run([sys.executable, str(ROOT / "scripts" / "eval_suite.py"),
                       "--bundle", str(out), "--out", str(report_path), "--limit", "2",
                       "--max-new-tokens", "6", "--seed", "20261223", "--quiet"])
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            rep = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(rep["suite"], "goun-fixed-eval-v1")
            self.assertEqual(rep["generation"]["seed"], 20261223)
            self.assertEqual(len(rep["results"]), 2)
            for r in rep["results"]:
                for k in ("stop_reason", "repetition_rate", "chars", "generated_token_count",
                          "unique_token_ratio", "generated_text"):
                    self.assertIn(k, r)
            for k in ("n_items", "avg_repetition_rate", "avg_chars", "stop_reason_counts"):
                self.assertIn(k, rep["summary"])

    def test_chat_mode_default_is_auto(self):
        from scripts.chat import resolve_mode

        src = (ROOT / "scripts" / "chat.py").read_text(encoding="utf-8")
        self.assertIn('p.add_argument("--mode", default="auto"', src)
        res = run([sys.executable, str(ROOT / "scripts" / "chat.py"), "--help"])
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("既定 auto", res.stdout)
        self.assertEqual(resolve_mode("auto", "日本の首都は？"), "qa_ja")
        self.assertEqual(resolve_mode("auto", "안녕하세요"), "qa_ja")
        self.assertEqual(resolve_mode("auto", "What is Python?"), "qa_en")


# ---------------------------------------------------------------------------
# 0.1B 既定プリセット
# ---------------------------------------------------------------------------
class PresetDefaultsTest(unittest.TestCase):
    def test_01b_preset_counts(self):
        from kouun.config import KouunConfig
        from kouun.model import count_kouun_parameters

        cfg = KouunConfig.from_preset("0.1b")
        self.assertEqual(cfg.n_layers, 12)
        self.assertEqual(cfg.n_ssm_layers, 9)
        self.assertEqual(cfg.n_attn_layers, 3)
        self.assertEqual((cfg.d_model, cfg.n_q_heads, cfg.n_kv_heads), (512, 8, 2))
        self.assertEqual((cfg.n_routed_experts, cfg.n_shared_experts, cfg.top_k, cfg.expert_ff),
                         (12, 1, 2, 192))
        c16k = cfg.with_overrides(vocab_size=16384)
        d = count_kouun_parameters(c16k)
        self.assertAlmostEqual(d["total"] / 1e6, 74.0, delta=1.0)
        self.assertAlmostEqual(d["active"] / 1e6, 38.7, delta=1.0)
        # 0.05b プリセットも維持
        c05 = KouunConfig.from_preset("0.05b")
        self.assertEqual(c05.n_layers, 4)

    def test_train_parser_v5_defaults(self):
        from scripts.train import build_parser

        a = build_parser().parse_args([])
        self.assertEqual(a.preset, "0.1b")
        self.assertAlmostEqual(a.lr, 8e-4)
        self.assertEqual(a.boundary_mask, "auto")
        self.assertAlmostEqual(a.sft_prompt_weight, 0.2)
        self.assertAlmostEqual(a.unlikelihood_weight, 0.05)
        self.assertAlmostEqual(a.unlikelihood_start_frac, 0.6)
        self.assertEqual(a.lr_schedule_unit, "tokens")
        self.assertEqual(a.curriculum, "auto")
        self.assertEqual(a.repetition_aware, "on")
        self.assertEqual(a.save_state, "on")


if __name__ == "__main__":
    unittest.main()
