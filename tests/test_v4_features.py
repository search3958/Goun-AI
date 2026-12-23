"""v4 機能テスト。

- Packed MoE: packed パラメータを直接保持 (毎 forward の torch.stack / torch.cat コピーゼロ)
  - 旧形式 (experts.{i}.gate_proj.weight 等) の state_dict 保存/読込互換
  - packed 形式の state_dict 読込・save_bundle/load_bundle ラウンドトリップ
  - expert ビュー (experts[e](x) / .grad スライス) の互換
  - Muon が packed 3D expert 重みを対象に含める
- フォーマット整合: prepare_corpus の日本語/英語テンプレートが chat.format_prompt と完全一致
- prepare_sft: 多言語 SFT データ生成・テンプレート検証・dedup・dry-run
- train.py --sft-data / --sft-dir / --sft-frac / --sft-ratio: ラスト区間の SFT フェーズ切替
- chat.py --mode auto: 日本語入力→qa_ja、英語入力→qa_en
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

from kouun.components import SwiGLU  # noqa: E402
from kouun.data import format_qa, resolve_sft_paths  # noqa: E402
from kouun.generate import format_prompt  # noqa: E402
from kouun.moe import DeepSeekMoE, PackedSwiGLUExperts  # noqa: E402
from kouun.optim import is_muon_parameter  # noqa: E402
from tests._common import make_tiny_config, make_tiny_model  # noqa: E402


def run(cmd, cwd=ROOT):
    return subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)


class PackedMoETest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.cfg = make_tiny_config(vocab_size=256)
        self.moe = DeepSeekMoE(self.cfg)

    def test_experts_are_packed_parameters(self):
        ex = self.moe.experts
        self.assertIsInstance(ex, PackedSwiGLUExperts)
        self.assertEqual(tuple(ex.gate_up.shape), (self.moe.n_routed, 64, 2 * self.cfg.expert_ff))
        self.assertEqual(tuple(ex.down.shape), (self.moe.n_routed, self.cfg.expert_ff, 64))
        names = dict(ex.named_parameters())
        self.assertEqual(set(names.keys()), {"gate_up", "down"})
        self.assertEqual(len(ex), self.moe.n_routed)
        # ビュー互換: experts[e](x) は旧 SwiGLU と数値一致
        x = torch.randn(5, 64)
        sw = SwiGLU(64, self.cfg.expert_ff)
        with torch.no_grad():
            sw.gate_proj.weight.copy_(ex.gate_up[3, :, :self.cfg.expert_ff].t())
            sw.up_proj.weight.copy_(ex.gate_up[3, :, self.cfg.expert_ff:].t())
            sw.down_proj.weight.copy_(ex.down[3].t())
            ref = sw(x)
            got = ex[3](x)
        self.assertLess((ref - got).abs().max().item(), 1e-6)

    def test_state_dict_uses_legacy_keys_and_roundtrips(self):
        sd = self.moe.state_dict()
        self.assertIn("experts.0.gate_proj.weight", sd)
        self.assertIn("experts.0.up_proj.weight", sd)
        self.assertIn("experts.0.down_proj.weight", sd)
        self.assertNotIn("experts.gate_up", sd)
        self.assertEqual(tuple(sd["experts.0.gate_proj.weight"].shape), (self.cfg.expert_ff, 64))
        self.assertEqual(tuple(sd["experts.0.down_proj.weight"].shape), (64, self.cfg.expert_ff))

        # 旧形式 state_dict を新しいモジュールへ strict 読み込み → 出力一致
        torch.manual_seed(99)
        moe2 = DeepSeekMoE(self.cfg).eval()
        self.moe.eval()
        self.moe.load_state_dict({k: v.clone() for k, v in sd.items()}, strict=True)
        moe2.load_state_dict({k: v.clone() for k, v in sd.items()}, strict=True)
        x = torch.randn(2, 9, 64, generator=torch.Generator().manual_seed(1))
        with torch.no_grad():
            self.assertLess((self.moe(x) - moe2(x)).abs().max().item(), 1e-6)

    def test_packed_state_dict_load_is_supported(self):
        # packed 形式 (experts.gate_up / experts.down) も直接読める
        moe_a = DeepSeekMoE(self.cfg).eval()
        moe_b = DeepSeekMoE(self.cfg).eval()
        packed = {}
        for k, v in moe_a.state_dict().items():
            if ".experts." in k and k.split(".experts.")[-1][0].isdigit():
                continue
            packed[k] = v.clone()
        packed["experts.gate_up"] = moe_a.experts.gate_up.detach().clone()
        packed["experts.down"] = moe_a.experts.down.detach().clone()
        moe_b.load_state_dict(packed, strict=True)
        x = torch.randn(2, 7, 64, generator=torch.Generator().manual_seed(2))
        with torch.no_grad():
            self.assertLess((moe_a(x) - moe_b(x)).abs().max().item(), 1e-6)

    def test_packed_dense_has_no_stack_or_cat_copy(self):
        moe = self.moe
        moe.train()
        flat = torch.randn(24, 64, requires_grad=True)
        idx, w = moe.router(flat)
        out = moe.shared_experts(flat)
        cap = moe._capacity_for(flat.shape[0])
        # fp32 では packed パラメータと同一オブジェクト (コピーなし) を直接使う
        gu, dn = moe._packed_weights(torch.float32)
        self.assertIs(gu, moe.experts.gate_up)
        self.assertIs(dn, moe.experts.down)
        calls = {"stack": 0, "cat": 0}
        orig_stack, orig_cat = torch.stack, torch.cat

        def count_stack(*a, **k):
            calls["stack"] += 1
            return orig_stack(*a, **k)

        def count_cat(*a, **k):
            calls["cat"] += 1
            return orig_cat(*a, **k)

        v0 = int(moe.experts.gate_up._version)
        torch.stack, torch.cat = count_stack, count_cat
        try:
            y = moe._dispatch_padded(flat, out, idx, w, cap)
        finally:
            torch.stack, torch.cat = orig_stack, orig_cat
        self.assertEqual(calls, {"stack": 0, "cat": 0})
        self.assertEqual(int(moe.experts.gate_up._version), v0)
        y.pow(2).mean().backward()
        self.assertIsNotNone(moe.experts.gate_up.grad)
        self.assertIsNotNone(moe.experts.down.grad)
        # 旧形式ビューの .grad スライスも引ける
        self.assertEqual(tuple(moe.experts[0].gate_proj.weight.grad.shape), (self.cfg.expert_ff, 64))

    def test_autocast_packed_weights_skip_copy(self):
        # autocast 中は bmm 側のキャストに任せ、packed 重みの変換コピーを作らない
        with torch.autocast("cpu", dtype=torch.bfloat16):
            gu, dn = self.moe._packed_weights(torch.bfloat16)
        self.assertIs(gu, self.moe.experts.gate_up)
        self.assertIs(dn, self.moe.experts.down)

    def test_model_summary_and_bundle_roundtrip(self):
        from kouun.io_utils import load_bundle, save_bundle
        from kouun.model import summarize_parameters

        model, cfg = make_tiny_model(seed=3, vocab_size=256)
        summary = summarize_parameters(model, cfg)
        self.assertTrue(summary["matches_design_total"], summary["breakdown"])
        self.assertTrue(summary["matches_design_active"])
        with tempfile.TemporaryDirectory() as td:
            save_bundle(model, cfg, td, save_dtype="float32")
            sd = torch.load(os.path.join(td, "pytorch_model.bin"), weights_only=True) \
                if os.path.exists(os.path.join(td, "pytorch_model.bin")) else None
            if sd is None:
                from safetensors.torch import load_file
                sd = load_file(os.path.join(td, "model.safetensors"))
            self.assertIn("layers.0.moe.experts.0.gate_proj.weight", sd)
            self.assertNotIn("layers.0.moe.experts.gate_up", sd)
            loaded, _, info = load_bundle(td, device="cpu")
            self.assertEqual(info["unexpected"], [])
            ids = torch.randint(4, 250, (1, 8))
            with torch.no_grad():
                a, _ = model(ids)
                b, _ = loaded(ids)
            self.assertLess((a - b).abs().max().item(), 1e-5)

    def test_muon_includes_packed_experts_only(self):
        p3 = torch.zeros(4, 8, 16)
        self.assertTrue(is_muon_parameter("layers.0.moe.experts.gate_up", p3))
        self.assertTrue(is_muon_parameter("layers.0.moe.experts.down", p3))
        self.assertFalse(is_muon_parameter("layers.0.moe.lora_A", p3))
        self.assertFalse(is_muon_parameter("layers.0.moe.router.weight", torch.zeros(4, 8)))


class CorpusFormatAlignmentTest(unittest.TestCase):
    def test_english_qa_template_matches_chat_prompt(self):
        from scripts.prepare_corpus import extract_record_text, SOURCES

        # dolly_en
        rec = {"instruction": "What is Python?", "context": "", "response": "Python is a programming language."}
        text = extract_record_text(rec, {"extractor": "qa", "text_field": None})
        self.assertTrue(text.startswith(format_prompt("What is Python?", "qa_en")), text)
        self.assertIn("## Instruction\nWhat is Python?\n## Response\n", text)

        # alpaca_en (input あり)
        rec2 = {"instruction": "Add two numbers.", "input": "1, 2", "output": "3",
                "text": "### Instruction: ..."}
        text2 = extract_record_text(rec2, {"extractor": "qa", "text_field": None})
        self.assertTrue(text2.startswith("## Instruction\nAdd two numbers.\n## Input\n1, 2\n## Response\n3"))

        # code_ja (日本語) は qa_ja プロンプトと一致 (入力なし)
        rec3 = {"instruction": "足し算する関数を作るには", "input": "", "output": "def add(a,b): return a+b"}
        text3 = extract_record_text(rec3, {"extractor": "qa", "text_field": None})
        self.assertTrue(text3.startswith(format_prompt("足し算する関数を作るには", "qa_ja")), text3)
        self.assertEqual(text3, "## 指示\n足し算する関数を作るには\n## 回答\ndef add(a,b): return a+b")
        # 入力コンテキストがある場合は ## 入力 が入る
        rec4 = {"instruction": "足し算する関数", "input": "1,2", "output": "def add(a,b): return a+b"}
        text4 = extract_record_text(rec4, {"extractor": "qa", "text_field": None})
        self.assertEqual(text4, "## 指示\n足し算する関数\n## 入力\n1,2\n## 回答\ndef add(a,b): return a+b")

        # 新ソースが登録されている
        for name in ("dolly_ja", "oasst_en", "dolly_en", "alpaca_en", "code_en"):
            self.assertIn(name, SOURCES)
            self.assertGreater(SOURCES[name]["weight"], 0.0)

    def test_oasst1_reconstructs_english_conversation(self):
        from scripts.prepare_corpus import build_oasst1_conversations

        records = [
            {"message_id": "p1", "parent_id": None, "role": "prompter", "lang": "en",
             "text": "What is Python?"},
            {"message_id": "a1", "parent_id": "p1", "role": "assistant", "lang": "en",
             "text": "Python is a programming language."},
            {"message_id": "p2", "parent_id": "a1", "role": "prompter", "lang": "en",
             "text": "Who created it?"},
            {"message_id": "a2", "parent_id": "p2", "role": "assistant", "lang": "en",
             "text": "Guido van Rossum."},
            {"message_id": "ja1", "parent_id": None, "role": "prompter", "lang": "ja", "text": "日本語"},
            {"message_id": "ja2", "parent_id": "ja1", "role": "assistant", "lang": "ja", "text": "回答"},
            {"message_id": "d1", "parent_id": "p1", "role": "assistant", "lang": "en",
             "text": "deleted", "deleted": True},
        ]
        convs = build_oasst1_conversations(records, lang="en")
        self.assertTrue(convs)
        self.assertTrue(any(c.startswith("## Instruction\nWhat is Python?\n## Response\n") for c in convs))
        self.assertTrue(any("## Instruction\nWho created it?\n## Response\nGuido van Rossum." in c for c in convs))
        self.assertFalse(any("日本語" in c or "deleted" in c for c in convs))

    def test_oasst_ja_pairs_and_prepare_corpus_dry_run_lists_new_sources(self):
        from scripts.prepare_corpus import prepare_corpus

        with tempfile.TemporaryDirectory() as td:
            m = prepare_corpus("starter", td, dry_run=True, verbose=False)
            names = [s["name"] for s in m["sources"]]
            for n in ("oasst_en", "dolly_en", "alpaca_en", "code_en", "dolly_ja"):
                self.assertIn(n, names)
            plan = {s["name"]: s for s in m["sources"]}
            self.assertEqual(plan["oasst_en"]["status"], "dry_run")
            self.assertEqual(plan["oasst_en"]["dataset"], "OpenAssistant/oasst1")


class MambaBackwardLightTest(unittest.TestCase):
    def test_ssd_chunked_fwd_and_backward_match_sequential_reference(self):
        """v4: clamp が保存していた [B,H,C,Q,Q] 中間テンソルを廃止 (masked_fill -inf) しても
        forward・全入力の勾配が逐次参照と一致すること。"""
        from kouun.components import ssd_chunked, ssd_sequential_reference

        torch.manual_seed(0)
        B, T, H, P, N, G = 2, 30, 4, 8, 16, 2
        base = [torch.randn(B, T, H, P), torch.rand(B, T, H) * 0.1 + 0.01,
                torch.randn(B, T, G, N) * 0.2, torch.randn(B, T, G, N) * 0.2,
                -torch.rand(H) - 0.1, torch.randn(H)]
        a = [t.clone().requires_grad_(True) for t in base]
        b = [t.clone().requires_grad_(True) for t in base]
        y = ssd_chunked(a[0], a[1], a[2], a[3], a[4], a[5], chunk_size=8, ngroups=G)
        yr = ssd_sequential_reference(b[0], b[1], b[2], b[3], b[4], b[5], ngroups=G)
        self.assertLess((y - yr).abs().max().item(), 1e-5)
        y.pow(2).sum().backward()
        yr.pow(2).sum().backward()
        for ta, tb, tol in zip(a, b, (1e-4, 1e-4, 1e-4, 1e-4, 1e-3, 5e-3)):
            self.assertLess((ta.grad - tb.grad).abs().max().item(), tol)


class PrepareSftTest(unittest.TestCase):
    def test_sft_texts_for_all_extractors(self):
        from scripts.prepare_sft import iter_sft_texts, sft_texts_from_record, _template_kind

        ja = sft_texts_from_record(
            {"conversations": [{"role": "user", "content": "日本の首都は？"},
                               {"role": "assistant", "content": "東京です。"},
                               {"role": "user", "content": "大阪は？"},
                               {"role": "assistant", "content": "関西の都市です。"}]},
            "oasst_ja_pairs")
        self.assertEqual(len(ja), 2)
        self.assertEqual(ja[0], "## 指示\n日本の首都は？\n## 回答\n東京です。")
        self.assertEqual(_template_kind(ja[0]), "ja")

        en = sft_texts_from_record(
            {"instruction": "What is Python?", "context": "", "response": "Python is a programming language."},
            "qa")
        self.assertEqual(en, ["## Instruction\nWhat is Python?\n## Response\nPython is a programming language."])
        self.assertEqual(_template_kind(en[0]), "en")

        # oasst1_en (木構造) も会話に再構成される
        oa = list(iter_sft_texts([
            {"message_id": "p", "parent_id": None, "role": "prompter", "lang": "en", "text": "Hi"},
            {"message_id": "a", "parent_id": "p", "role": "assistant", "lang": "en", "text": "Hello!"},
        ], "oasst1_en"))
        self.assertTrue(any(t.startswith("## Instruction\nHi\n## Response\n") for t in oa))

    def test_prepare_sft_offline_with_fake_loader_and_dedup(self):
        from scripts.prepare_sft import prepare_sft

        fake_data = {
            "llm-jp/oasst2-33k-ja": [
                {"conversations": [{"role": "user", "content": "京都の四季は？"},
                                   {"role": "assistant", "content": "春は桜で秋は紅葉が美しいです。"}]},
                {"conversations": [{"role": "user", "content": "京都の四季は？"},
                                   {"role": "assistant", "content": "春は桜で秋は紅葉が美しいです。"}]},  # 重複
            ],
            "databricks/databricks-dolly-15k": [
                {"instruction": "What is Python?", "context": "", "response": "Python is a programming language."},
            ],
        }

        def loader(name, config, split):
            return iter(fake_data.get(name, []))

        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "sft.jsonl")
            manifest = prepare_sft(out, sources="oasst_ja,dolly_en", max_per_source=None,
                                   loader=loader, verbose=False)
            self.assertEqual(manifest["total_docs"], 2)  # dedup で 1 件落ちる
            self.assertEqual(manifest["template_counts"]["ja"], 1)
            self.assertEqual(manifest["template_counts"]["en"], 1)
            lines = [json.loads(l) for l in Path(out).read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(lines), 2)
            self.assertEqual({l["source"] for l in lines}, {"oasst_ja", "dolly_en"})
            self.assertTrue(os.path.exists(os.path.join(td, "sft_manifest.json")))

            # dry-run はファイルを作らない
            out2 = os.path.join(td, "dry", "sft.jsonl")
            m2 = prepare_sft(out2, sources="oasst_ja", dry_run=True, verbose=False)
            self.assertTrue(m2["dry_run"])
            self.assertFalse(os.path.exists(out2))

            # CLI --dry-run
            res = run([sys.executable, str(ROOT / "scripts" / "prepare_sft.py"),
                       "--dry-run", "--out", os.path.join(td, "cli", "sft.jsonl")])
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("prepare_sft", res.stdout)
            self.assertIn("oasst_en", res.stdout)

    def test_resolve_sft_paths_skips_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            (td / "sft.jsonl").write_text('{"text":"## 指示\\nA\\n## 回答\\nB"}\n', encoding="utf-8")
            (td / "sft_manifest.json").write_text('{"total_docs": 1}', encoding="utf-8")
            (td / "sub").mkdir()
            (td / "sub" / "more.jsonl").write_text('{"text":"x"}\n', encoding="utf-8")
            files = resolve_sft_paths([str(td)])
            base = sorted(os.path.basename(f) for f in files)
            self.assertEqual(base, ["more.jsonl", "sft.jsonl"])


class SftTrainingPhaseTest(unittest.TestCase):
    def test_train_sft_phase_switch_and_dir(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            corpus = td / "corpus"
            corpus.mkdir()
            (corpus / "wiki_ja.jsonl").write_text("".join(
                json.dumps({"text": f"日本語の百科事典の記事 {i}。京都の歴史と文化を説明します。"},
                           ensure_ascii=False) + "\n" for i in range(40)), encoding="utf-8")
            sft_dir = td / "sft"
            sft_dir.mkdir()
            (sft_dir / "sft.jsonl").write_text("".join(
                json.dumps({"text": t}, ensure_ascii=False) + "\n" for t in [
                    "## 指示\n京都は？\n## 回答\n日本の都市です。四季が美しいです。",
                    "## Instruction\nWhat is Python?\n## Response\nPython is a programming language.",
                ] * 12), encoding="utf-8")
            (sft_dir / "sft_manifest.json").write_text('{"total_docs": 24}', encoding="utf-8")
            out = td / "out"
            out.mkdir()
            res = run([sys.executable, str(ROOT / "scripts" / "train_tokenizer.py"),
                       "--data", str(corpus), "--out", str(out / "tokenizer.json"), "--vocab-size", "400"])
            self.assertEqual(res.returncode, 0, res.stderr)
            res = run([
                sys.executable, str(ROOT / "scripts" / "train.py"),
                "--data", str(corpus), "--tokenizer", str(out / "tokenizer.json"), "--out", str(out),
                "--tiny-model", "--vocab-size", "auto", "--steps", "6", "--seq-len", "24",
                "--micro-batch", "2", "--warmup-steps", "1", "--lr", "1e-3", "--save-every", "0",
                "--log-every", "1", "--sft-dir", str(sft_dir), "--sft-frac", "0.5", "--sft-ratio", "1.0",
                "--seed", "7",
            ])
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertIn("sft-data", res.stdout)
            log = json.loads((out / "training_log.json").read_text(encoding="utf-8"))
            hp = log["hyperparameters"]
            self.assertEqual(hp["sft_dir"], str(sft_dir))
            self.assertAlmostEqual(hp["sft_frac"], 0.5)
            self.assertAlmostEqual(hp["sft_ratio"], 1.0)
            self.assertEqual(hp["sft_info"]["files"], ["sft.jsonl"])  # manifest は読まない
            rows = log["rows"]
            self.assertEqual(len(rows), 6)
            # ラスト 50% (step 3..5 あたり) で sft_phase=True、前半は False
            self.assertFalse(rows[0].get("sft_phase"))
            self.assertTrue(rows[-1].get("sft_phase"))
            self.assertGreaterEqual(sum(1 for r in rows if r.get("sft_phase")), 3)
            self.assertTrue(log["summary"]["sft_used"])
            self.assertEqual(log["summary"]["sft_steps"], sum(1 for r in rows if r.get("sft_phase")))

    def test_chat_auto_mode_resolves_language(self):
        from scripts.chat import resolve_mode

        self.assertEqual(resolve_mode("auto", "日本の首都はどこですか？"), "qa_ja")
        self.assertEqual(resolve_mode("auto", "What is Python?"), "qa_en")
        self.assertEqual(resolve_mode("qa_ja", "What is Python?"), "qa_ja")


if __name__ == "__main__":
    unittest.main()
