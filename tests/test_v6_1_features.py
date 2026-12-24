"""v6.1 回帰テスト。

- #1 10分プリセット: SEQ_LEN=256 固定 / PROGRESSIVE_SEQLEN=off / STEPS=0 (時間主導)
- #2 prepare_corpus の 3 ソース 0 docs 修正 (extractor 共通シグネチャ + GSM8K 注釈の重複解消)
- #3 「もちろんです。」等の定型先頭句のフィルタ / トリム + 実用 SFT バランス
- chat.py: キャッシュ既定 OFF (--cache で有効) + 対話ストリーミング表示
- v6.1 高速化: RoPE 表共有キャッシュ / Boundary Mask 再利用 / F.rms_norm 融合 /
  greedy 短絡 / inference_mode / logits_to_keep=1 / 事前確保バッファ / CUDA fast paths /
  学習 --steps 0 の時間主導スケジュール
"""
from __future__ import annotations

import builtins
import contextlib
import io
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402


def run(cmd, cwd=ROOT, env=None):
    return subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, env=env)


# ---------------------------------------------------------------------------
# #1 ten-min プリセット (dry-run)
# ---------------------------------------------------------------------------
class TenMinPresetTests(unittest.TestCase):
    def _copy_script(self, td: Path) -> Path:
        scripts = td / "scripts"
        scripts.mkdir(parents=True, exist_ok=True)
        dst = scripts / "kaggle_train_t4x2.sh"
        shutil.copy(ROOT / "scripts" / "kaggle_train_t4x2.sh", dst)
        dst.chmod(dst.stat().st_mode | stat.S_IXUSR)
        return dst

    def test_ten_min_dry_run_fixed_seq256_no_progressive_steps0(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            self._copy_script(td)
            res = run(["bash", str(td / "scripts" / "kaggle_train_t4x2.sh"), "--ten-min", "--dry-run"], cwd=td)
            self.assertEqual(res.returncode, 0, res.stderr)
            out = res.stdout
            self.assertIn("--steps 0", out)
            self.assertIn("--seq-len 256", out)
            self.assertIn("--lr 1.2e-3", out)
            self.assertIn("--warmup-frac 0.02", out)
            self.assertIn("--wsd-decay-frac 0.35", out)
            self.assertIn("--mtp-weight-end 0.02", out)
            self.assertIn("--micro-batch 32", out)
            self.assertIn("progressive=off", out)
            self.assertNotIn("--progressive-seqlen", out)   # v6.1: seq256 固定
            self.assertIn("予定なし", out)
            # CLI 明示はプリセットより優先される (mark_set)
            res2 = run(["bash", str(td / "scripts" / "kaggle_train_t4x2.sh"), "--ten-min", "--dry-run",
                        "--steps", "500", "--seq-len", "128", "--lr", "5e-4"], cwd=td)
            self.assertEqual(res2.returncode, 0, res2.stderr)
            self.assertIn("--steps 500", res2.stdout)
            self.assertIn("--seq-len 128", res2.stdout)
            self.assertIn("--lr 5e-4", res2.stdout)
            # --progressive-seqlen の明示指定は残っている (オプション自体は有効)
            res3 = run(["bash", str(td / "scripts" / "kaggle_train_t4x2.sh"), "--ten-min", "--dry-run",
                        "--progressive-seqlen", "64,128,256"], cwd=td)
            self.assertEqual(res3.returncode, 0, res3.stderr)
            self.assertIn("--progressive-seqlen 64,128,256", res3.stdout)


# ---------------------------------------------------------------------------
# #2 prepare_corpus の 0 docs 修正と GSM8K 注釈
# ---------------------------------------------------------------------------
class PrepareCorpusExtractorTests(unittest.TestCase):
    def test_all_extractors_accept_record_and_text_field(self):
        from scripts.prepare_corpus import EXTRACTORS, SOURCES

        for name, spec in SOURCES.items():
            ext = spec.get("extractor", "text")
            if ext == "oasst1_en":
                continue   # 木構造を iter_source_texts 側で会話に再構成する特別扱い
            self.assertIn(ext, EXTRACTORS, name)
        # v6.1 の 0 docs 原因: extract_record_text は fn(record, text_field) の 2 引数で呼ぶ。
        # messages_pairs / gsm8k が 1 引数だけ受け取っていたため TypeError が握り潰され 0 件になっていた。
        rec_msg = {"messages": [{"role": "user", "content": "日本の首都は？"},
                                {"role": "assistant", "content": "東京です。"}]}
        rec_gsm = {"question": "1+1?", "answer": "1+1 = <<1+1=2>>2\n#### 2"}
        from scripts.prepare_corpus import extract_record_text
        for src, rec in (("jp_curated_chat", rec_msg), ("smol_smoltalk", rec_msg), ("gsm8k_en", rec_gsm)):
            t = extract_record_text(rec, SOURCES[src])
            self.assertIsNotNone(t, src)
            self.assertTrue(len(t) > 0, src)
        t_ja = extract_record_text(rec_msg, SOURCES["jp_curated_chat"])
        self.assertIn("## 指示\n日本の首都は？\n## 回答\n東京です。", t_ja)

    def test_gsm8k_annotation_does_not_duplicate_value(self):
        from scripts.prepare_corpus import _format_gsm8k_text
        from scripts.prepare_sft import sft_texts_from_record

        raw = "Natalia sold 48/2 = <<48/2=24>>24 clips in May.\n#### 24"
        t = _format_gsm8k_text({"question": "Q?", "answer": raw})
        self.assertNotIn("<<", t)
        self.assertNotIn("2424", t)
        self.assertIn("48/2 = 24 clips", t)
        self.assertIn("The answer is 24", t)
        g = sft_texts_from_record({"question": "Q?", "answer": raw}, "gsm8k")[0]
        self.assertNotIn("2424", g)
        self.assertIn("The answer is 24", g)

    def test_real_hf_datasets_server_rows_extract_for_new_sources(self):
        """可能なら HF datasets-server の実 row で 3 ソース + jp_qa_reasoning が 1 件以上抽出できること。"""
        import urllib.parse
        import urllib.request
        from scripts.prepare_corpus import SOURCES, extract_record_text

        base = "https://datasets-server.huggingface.co/rows"
        for name in ("jp_qa_reasoning", "jp_curated_chat", "smol_smoltalk", "gsm8k_en"):
            spec = SOURCES[name]
            q = urllib.parse.urlencode({"dataset": spec["dataset"], "config": spec["config"] or "default",
                                        "split": spec["split"], "offset": 0, "length": 5})
            try:
                with urllib.request.urlopen(base + "?" + q, timeout=15) as r:
                    data = json.load(r)
            except Exception as e:  # noqa: BLE001
                self.skipTest(f"HF datasets-server に接続できないためスキップ: {e}")
            rows = [x["row"] for x in data.get("rows", [])]
            self.assertTrue(rows, name)
            texts = [extract_record_text(row, spec) for row in rows]
            got = [t for t in texts if t]
            self.assertGreaterEqual(len(got), 1, f"{name}: 0 docs extracted")


# ---------------------------------------------------------------------------
# #3 「もちろんです。」等の定型先頭句フィルタ / トリム
# ---------------------------------------------------------------------------
class FillerFilterTests(unittest.TestCase):
    def test_detects_filler_only_answers(self):
        from kouun.dedup import dialogue_noise_reason, is_filler_only_answer

        for ans in ("もちろんです。", "もちろんです！", "もちろん、", "はい、もちろんです。", "もちろん"):
            right_side = ("## 指示\nテスト\n## 回答\n" + ans)
            self.assertEqual(dialogue_noise_reason(right_side), "filler", ans)
            self.assertTrue(is_filler_only_answer(right_side), ans)
        self.assertIsNone(dialogue_noise_reason("## 指示\nX\n## 回答\n東京です。"))
        self.assertFalse(is_filler_only_answer("## 指示\nX\n## 回答\nもちろんです。東京です。"))

    def test_strip_filler_prefix_only_trims_when_body_follows(self):
        from kouun.dedup import strip_filler_prefix

        t = strip_filler_prefix("## 指示\n日本の首都は？\n## 回答\nもちろんです。日本の首都は東京です。")
        self.assertEqual(t, "## 指示\n日本の首都は？\n## 回答\n日本の首都は東京です。")
        t2 = strip_filler_prefix("## 指示\n手伝って\n## 回答\nもちろん、お手伝いします！")
        self.assertEqual(t2, "## 指示\n手伝って\n## 回答\nお手伝いします！")
        t3 = strip_filler_prefix("## 指示\n手伝って\n## 回答\nはい、もちろんです。喜んで手伝います。")
        self.assertEqual(t3, "## 指示\n手伝って\n## 回答\n喜んで手伝います。")
        # 定型句だけ・ヘッダ無し生テキストには触らない
        self.assertEqual(strip_filler_prefix("## 指示\nX\n## 回答\nもちろんです。"),
                         "## 指示\nX\n## 回答\nもちろんです。")
        self.assertEqual(strip_filler_prefix("もちろんです。今日は晴れです。"), "もちろんです。今日は晴れです。")

    def test_prepare_sft_trims_prefix_and_drops_filler_only_rows(self):
        from scripts.prepare_sft import prepare_sft

        fake = {
            "Takenoko12345678/Japanese-SFT-Tengentoppa-Curated-12K": [
                {"messages": [{"role": "user", "content": "日本の首都は？"},
                              {"role": "assistant", "content": "もちろんです。日本の首都は東京です。"}]},
                {"messages": [{"role": "user", "content": "元気？"},
                              {"role": "assistant", "content": "もちろんです。"}]},
            ],
        }

        def loader(name, config, split):
            return iter(fake.get(name, []))

        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, "sft.jsonl")
            m = prepare_sft(out, sources="jp_curated_chat", max_per_source=None, loader=loader,
                            verbose=False, include_practical=False, dedup=False)
            texts = [json.loads(x)["text"] for x in Path(out).read_text(encoding="utf-8").splitlines() if x.strip()]
            self.assertEqual(len(texts), 1)
            self.assertIn("## 回答\n日本の首都は東京です。", texts[0])
            self.assertNotIn("もちろんです", texts[0])
            self.assertEqual(m["total_docs"], 1)

    def test_prepare_corpus_fetch_source_trims_filler_and_drops_filler_only(self):
        from scripts import prepare_corpus as pc
        from kouun.dedup import NearDuplicateFilter

        rows = [
            {"messages": [{"role": "user", "content": "日本の首都は？"},
                          {"role": "assistant", "content": "もちろんです。日本の首都は東京です。"}]},
            {"messages": [{"role": "user", "content": "元気？"},
                          {"role": "assistant", "content": "もちろんです。"}]},
        ]
        orig = pc.load_hf_dataset
        try:
            pc.load_hf_dataset = lambda name, config, split: iter(rows)
            plan = pc.build_plan("starter", ["jp_curated_chat"], scale=0.001)
            item = plan[0]
            item["target_bytes"] = 10 ** 8
            with tempfile.TemporaryDirectory() as td:
                res = pc.fetch_source(item, td, min_chars=20, verbose=False,
                                      dedup_filter=NearDuplicateFilter(enabled=True, near_dup=False,
                                                                       min_chars=20))
                self.assertEqual(res["docs"], 1)
                lines = [json.loads(x)["text"] for x in
                         (Path(td) / "jp_curated_chat.jsonl").read_text(encoding="utf-8").splitlines()
                         if x.strip()]
                self.assertEqual(len(lines), 1)
                self.assertIn("## 回答\n日本の首都は東京です。", lines[0])
                self.assertNotIn("もちろんです", lines[0])
        finally:
            pc.load_hf_dataset = orig

    def test_practical_sft_rebalanced(self):
        from scripts.build_practical_sft import iter_practical_examples

        items = list(iter_practical_examples())
        cats = {}
        for it in items:
            cats[it["category"]] = cats.get(it["category"], 0) + 1
        self.assertGreater(len(items), 350)
        # 翻訳・自己認識・説明・聞き返しが厚くなっている
        self.assertGreaterEqual(cats["translation"], 170)
        self.assertGreaterEqual(cats["self_identity"], 16)
        self.assertGreaterEqual(cats["explain_vs_code"] + cats["explain_vs_code_code"], 40)
        self.assertGreaterEqual(cats["clarifying"], 32)
        # 「もちろんです。」だけで終わる回答が practical に無い
        for it in items:
            ans = it["text"].split("## 回答\n")[-1] if "## 回答\n" in it["text"] else it["text"].split("## Response\n")[-1]
            self.assertNotIn(ans.strip(), ("もちろんです。", "もちろんです！", "もちろん、"))


# ---------------------------------------------------------------------------
# 生成高速化: RoPE / mask / RMSNorm / greedy / inference_mode / logits_to_keep / バッファ
# ---------------------------------------------------------------------------
class ComponentFastPathTests(unittest.TestCase):
    def test_rope_table_shared_across_layers_and_exact(self):
        import kouun.components as C

        r1 = C.RotaryEmbedding(64, 10000.0)
        r2 = C.RotaryEmbedding(64, 10000.0)
        c1, s1 = r1.cos_sin(32, torch.device("cpu"), dtype=torch.float32)
        c2, s2 = r2.cos_sin(32, torch.device("cpu"), dtype=torch.float32)
        # 層をまたいで同じテーブル (ストレージ) を共有
        self.assertEqual(c1.untyped_storage().data_ptr(), c2.untyped_storage().data_ptr())
        self.assertEqual(s1.untyped_storage().data_ptr(), s2.untyped_storage().data_ptr())
        # 再呼び出しでも再構築なし (テーブル長が変わらない)
        old_ptr = c1.untyped_storage().data_ptr()
        c3, _ = r1.cos_sin(32, torch.device("cpu"), dtype=torch.float32)
        self.assertEqual(c3.untyped_storage().data_ptr(), old_ptr)
        self.assertEqual(r1.cos_sin(32, torch.device("cpu"), dtype=torch.float32)[0].shape, c1.shape)
        # 値の一致 (手計算)
        t = torch.arange(32, dtype=torch.float32)
        inv = 1.0 / (10000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64))
        freqs = torch.outer(t, inv)
        expect = torch.cat([freqs.cos(), freqs.cos()], dim=-1)
        self.assertLess((c1 - expect).abs().max().item(), 1e-6)

    def test_sink_masks_cached_and_correct(self):
        from kouun.components import KouunAttention
        from tests._common import make_tiny_config

        cfg = make_tiny_config(vocab_size=256)
        a1 = KouunAttention(cfg)
        a2 = KouunAttention(cfg)
        m1 = a1._sink_base_mask(8, torch.device("cpu"), torch.float32)
        m2 = a2._sink_base_mask(8, torch.device("cpu"), torch.float32)
        self.assertIs(m1, m2)      # 同じ T は層をまたいで共有
        self.assertEqual(tuple(m1.shape), (1, 1, 8, 9))
        self.assertEqual(float(m1[0, 0, 3, 5]), float("-inf"))   # 未来不可
        self.assertEqual(float(m1[0, 0, 3, 2]), 0.0)
        self.assertEqual(float(m1[0, 0, 0, 8]), 0.0)             # sink 列は常に許可
        doc = torch.tensor([[1, 1, 1, 2, 2, 2, 2, 2]], dtype=torch.int32)
        d1 = a1._sink_doc_mask(doc, torch.device("cpu"), torch.float32)
        d2 = a2._sink_doc_mask(doc, torch.device("cpu"), torch.float32)
        self.assertIs(d1, d2)      # 同一 doc_ids テンソルはキャッシュ再利用
        self.assertEqual(float(d1[0, 0, 3, 2]), float("-inf"))   # 境界 (idx2→idx3) は別文書で参照不可
        self.assertEqual(float(d1[0, 0, 3, 3]), 0.0)
        self.assertEqual(float(d1[0, 0, 4, 3]), 0.0)             # 同じ文書は参照可
        doc2 = torch.tensor([[1, 1, 1, 1, 2, 2, 2, 2]], dtype=torch.int32)
        d3 = a1._sink_doc_mask(doc2, torch.device("cpu"), torch.float32)
        self.assertIsNot(d1, d3)
        self.assertEqual(float(d3[0, 0, 4, 3]), float("-inf"))   # doc2 では idx3→idx4 が境界
        self.assertEqual(float(d3[0, 0, 3, 3]), 0.0)

    def test_rmsnorm_fused_and_fallback_equal(self):
        import kouun.components as C

        torch.manual_seed(0)
        x = torch.randn(4, 7, 32)
        norm = C.RMSNorm(32)
        norm.weight.data.normal_(mean=1.0, std=0.1)
        y_fused = norm(x)
        old = C._HAS_F_RMSNORM
        try:
            C._HAS_F_RMSNORM = False
            y_fallback = norm(x)
        finally:
            C._HAS_F_RMSNORM = old
        self.assertLess((y_fused - y_fallback).abs().max().item(), 1e-5)
        yf = x * (torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + norm.eps) * norm.weight)
        self.assertLess((y_fused - yf).abs().max().item(), 1e-5)

    def test_greedy_short_circuit_matches_manual_argmax(self):
        from kouun.generate import _select_next_token

        torch.manual_seed(0)
        logits = torch.randn(64)
        seen = torch.tensor([3, 5, 7, 9, 11])
        allowed = torch.ones(64, dtype=torch.bool)
        allowed[10] = False
        got = _select_next_token(logits.clone(), seen, 1.15, allowed, 40, 0.0, 0.9, None)
        sl = logits.clone()
        uniq = torch.unique(seen)
        sel = sl.index_select(0, uniq)
        sel = torch.where(sel > 0, sel / 1.15, sel * 1.15)
        sl.index_copy_(0, uniq, sel)
        sl = sl.masked_fill(~allowed, float("-inf"))
        self.assertEqual(got, int(torch.argmax(sl).item()))
        # temperature>0 でも top_k=40 の結果と一致する旨の軽い確認 (seed 固定で再現)
        g1 = _select_next_token(logits.clone(), seen, 1.15, allowed, 40, 0.8, 0.9,
                                torch.Generator().manual_seed(7))
        g2 = _select_next_token(logits.clone(), seen, 1.15, allowed, 40, 0.8, 0.9,
                                torch.Generator().manual_seed(7))
        self.assertEqual(g1, g2)

    def test_logits_to_keep_one_projects_only_last_position(self):
        from tests._common import make_tiny_model

        model, cfg = make_tiny_model(seed=5, vocab_size=256)
        ids = torch.randint(4, 256, (2, 12))
        with torch.no_grad():
            full, _ = model(ids)
            seen_shapes = []
            orig = model._project

            def spy(h):
                seen_shapes.append(tuple(h.shape))
                return orig(h)

            model._project = spy
            try:
                one, mtp = model(ids, logits_to_keep=1)
            finally:
                model._project = orig
        self.assertIsNone(mtp)
        self.assertEqual(seen_shapes, [(2, 1, cfg.d_model)])
        self.assertLess((one[:, -1] - full[:, -1]).abs().max().item(), 1e-5)

    def test_inference_mode_and_preallocated_buffer_streaming(self):
        from kouun.generate import build_allowed_mask, generate, generate_cached, format_prompt
        from tests._common import build_tiny_tokenizer, make_tiny_model

        tok = build_tiny_tokenizer(vocab_size=160)
        vocab = len(tok.get_vocab())
        model, cfg = make_tiny_model(seed=11, vocab_size=vocab)
        device = torch.device("cpu")
        mask = build_allowed_mask(tok, cfg.vocab_size, device, bos_id=cfg.bos_token_id,
                                  eos_id=cfg.eos_token_id, pad_id=cfg.pad_token_id)
        prompt = format_prompt("こんにちは。", "qa_ja")
        kw = dict(max_new_tokens=12, temperature=0.0, top_p=0.9, top_k=0, repetition_penalty=1.0,
                  seed=None, allowed_mask=mask, device=device, bos_id=cfg.bos_token_id,
                  eos_id=cfg.eos_token_id, stop_strings=["\n## 指示", "\n## 回答"])
        ref = generate(model, tok, prompt, **kw)
        chunks = []
        in_inf = []

        def on_text(d):
            in_inf.append(torch.is_inference_mode_enabled())
            chunks.append(d)
        streamed = generate(model, tok, prompt, on_text=on_text, **kw)
        self.assertTrue(all(in_inf) and in_inf)       # generate は inference_mode で動く
        self.assertEqual(streamed["generated_ids"], ref["generated_ids"])
        self.assertEqual("".join(chunks), streamed["generated_text"])
        self.assertNotIn("## 回答", "".join(chunks))   # 停止文字列は出さない
        # キャッシュ経路も同じ (on_text 指定で greedy 高速一括を使わず逐次)
        chunks2 = []
        c_ref = generate_cached(model, tok, prompt, **kw)
        c_str = generate_cached(model, tok, prompt, on_text=chunks2.append, **kw)
        self.assertEqual(c_str["generated_ids"], c_ref["generated_ids"])
        self.assertEqual("".join(chunks2), c_str["generated_text"])

    def test_chat_session_streaming_matches_full(self):
        from kouun.generate import ChatSession, build_allowed_mask, format_prompt
        from tests._common import build_tiny_tokenizer, make_tiny_model

        tok = build_tiny_tokenizer(vocab_size=160)
        vocab = len(tok.get_vocab())
        model, cfg = make_tiny_model(seed=11, vocab_size=vocab)
        device = torch.device("cpu")
        mask = build_allowed_mask(tok, cfg.vocab_size, device, bos_id=cfg.bos_token_id,
                                  eos_id=cfg.eos_token_id, pad_id=cfg.pad_token_id)
        kw = dict(max_new_tokens=8, temperature=0.0, top_p=0.9, top_k=0, repetition_penalty=1.0,
                  seed=None, stop_strings=["\n## 指示", "\n## 回答"])
        s1 = ChatSession(model, tok, device=device, allowed_mask=mask,
                         bos_id=cfg.bos_token_id, eos_id=cfg.eos_token_id)
        s2 = ChatSession(model, tok, device=device, allowed_mask=mask,
                         bos_id=cfg.bos_token_id, eos_id=cfg.eos_token_id)
        t1 = format_prompt("こんにちは。", "qa_ja")
        r1 = s1.generate_turn(t1, **kw)
        chunks = []
        r2 = s2.generate_turn(t1, on_text=chunks.append, **kw)
        self.assertEqual(r1["generated_ids"], r2["generated_ids"])
        self.assertEqual("".join(chunks), r2["generated_text"])

    def test_stream_emitter_handles_multibyte_and_stop_prefix(self):
        from kouun.generate import _StreamEmitter
        from tests._common import build_tiny_tokenizer

        tok = build_tiny_tokenizer(vocab_size=160)
        ids = tok.encode("日本の首都は東京です。\n## 回答", add_special_tokens=False).ids
        em = _StreamEmitter(tok, ["\n## 回答"])
        out = ""
        hit = None
        for i in ids:
            d, hit = em.push(i)
            out += d
        self.assertIsNotNone(hit)
        self.assertEqual(out, "日本の首都は東京です。")
        # 不完全 UTF-8 は保留され、最後まで連結すると完全一致
        ids2 = tok.encode("ありがとうございます。", add_special_tokens=False).ids
        em2 = _StreamEmitter(tok, [])
        parts = []
        for i in ids2:
            d, _ = em2.push(i)
            parts.append(d)
        self.assertEqual("".join(parts), "ありがとうございます。")

    def test_moe_token_arange_cache_and_decode_bmm_default(self):
        from kouun.moe import DeepSeekMoE, _token_arange
        from tests._common import make_tiny_config

        a = _token_arange(5, 2, torch.device("cpu"))
        b = _token_arange(5, 2, torch.device("cpu"))
        self.assertIs(a, b)
        self.assertEqual(a.tolist(), [0, 0, 1, 1, 2, 2, 3, 3, 4, 4])
        torch.manual_seed(31)
        moe = DeepSeekMoE(make_tiny_config(vocab_size=256, capacity_factor=1.25)).eval()
        x = torch.randn(1, 1, 64, generator=torch.Generator().manual_seed(1))
        flat = x.reshape(-1, 64)
        with torch.no_grad():
            idx, w = moe.router(flat)
            base = moe.shared_experts(flat)
            o_bmm = moe._dispatch_decode(flat, base, idx, w)
            o_cpu = moe._dispatch_decode(flat, base, idx, w, use_cpu_path=True)
        self.assertLess((o_bmm - o_cpu).abs().max().item(), 1e-6)

    def test_cuda_fast_paths_helper(self):
        import kouun.io_utils as iu

        old_tf32 = torch.backends.cuda.matmul.allow_tf32
        old_bench = getattr(torch.backends.cudnn, "benchmark", False)
        old_prec = torch.get_float32_matmul_precision()
        old_avail = torch.cuda.is_available
        try:
            # CUDA 無しなら no-op
            torch.cuda.is_available = lambda: False
            st = iu.enable_cuda_fast_paths(torch.device("cpu"))
            self.assertFalse(st["enabled"])
            # force=True ならフラグが立つ
            st2 = iu.enable_cuda_fast_paths(force=True)
            self.assertTrue(st2["enabled"])
            self.assertTrue(torch.backends.cuda.matmul.allow_tf32)
            self.assertTrue(getattr(torch.backends.cudnn, "benchmark", False))
            self.assertEqual(torch.get_float32_matmul_precision(), "high")
        finally:
            torch.backends.cuda.matmul.allow_tf32 = old_tf32
            try:
                torch.backends.cudnn.benchmark = old_bench
            except Exception:  # noqa: BLE001
                pass
            torch.set_float32_matmul_precision(old_prec)
            torch.cuda.is_available = old_avail


# ---------------------------------------------------------------------------
# 学習 --steps 0 (時間主導): lr_at / 実際の学習ループ
# ---------------------------------------------------------------------------
class TimeDrivenTrainingTests(unittest.TestCase):
    def test_lr_at_time_driven_uses_elapsed_frac_only(self):
        from scripts.train import lr_at, lr_at_tokens

        base = 1e-3
        # warmup 0.1 → 0.5 は安定区間で base、0.95 は cooldown で低下
        self.assertAlmostEqual(lr_at(0, 0, base, 0, schedule="wsd", decay_frac=0.4,
                                     warmup_frac=0.1, elapsed_frac=0.05, min_lr=1e-4), base * 0.5, places=8)
        self.assertAlmostEqual(lr_at(0, 0, base, 0, schedule="wsd", decay_frac=0.4,
                                     warmup_frac=0.1, elapsed_frac=0.5, min_lr=1e-4), base, places=8)
        self.assertLess(lr_at(0, 0, base, 0, schedule="wsd", decay_frac=0.4,
                              warmup_frac=0.1, elapsed_frac=0.98, min_lr=1e-4), base * 0.5)
        # tokens 版も total_tokens=0 で同じ
        self.assertAlmostEqual(
            lr_at_tokens(12345, 0, 1000, base, 0, schedule="wsd", decay_frac=0.4,
                         warmup_frac=0.1, elapsed_frac=0.5, min_lr=1e-4), base, places=8)
        # steps>0 の従来挙動は不変
        self.assertAlmostEqual(lr_at(9, 100, base, 10, schedule="wsd"), base)

    def test_steps0_requires_time_limit(self):
        res = run([sys.executable, str(ROOT / "scripts" / "train.py"), "--steps", "0",
                   "--tokenizer", "/nonexistent/tokenizer.json"])
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("--time-limit", res.stdout + res.stderr)

    def test_tiny_train_steps0_time_driven_schedules_follow_elapsed(self):
        from tests._common import build_tiny_tokenizer

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            corpus = td / "corpus"
            corpus.mkdir()
            with open(corpus / "a.jsonl", "w", encoding="utf-8") as f:
                for i in range(60):
                    f.write(json.dumps({
                        "text": f"## 指示\n質問{i}は？\n## 回答\n答え{i}です。京都の四季は美しいです。Python is a language.",
                        "source": "wiki_ja"}, ensure_ascii=False) + "\n")
            out = td / "out"
            out.mkdir()
            tok = build_tiny_tokenizer(vocab_size=300, save_path=out / "tokenizer.json")
            self.assertGreater(len(tok.get_vocab()), 50)
            # sft データを用意して SFT 終盤混合も progress 連動で発火されるか見る
            sft_file = td / "sft.jsonl"
            with open(sft_file, "w", encoding="utf-8") as f:
                for i in range(40):
                    f.write(json.dumps(
                        {"text": f"## 指示\nこんにちは{i}\n## 回答\nこんにちは！今日はいい天気ですね。\n\n",
                         "source": "practical_sft"}, ensure_ascii=False) + "\n")
            res = run([
                sys.executable, str(ROOT / "scripts" / "train.py"),
                "--data", str(corpus), "--tokenizer", str(out / "tokenizer.json"),
                "--out", str(out), "--tiny-model", "--vocab-size", "auto",
                "--steps", "0", "--time-limit", "2.5",
                "--seq-len", "24", "--micro-batch", "2", "--grad-accum", "1",
                "--lr", "1e-3", "--save-every", "0", "--log-every", "5",
                "--lr-schedule", "wsd", "--wsd-decay-frac", "0.4", "--warmup-frac", "0.1",
                "--min-lr", "1e-4",
                "--ema", "--ema-decay", "0.9", "--ema-start-frac", "0.5", "--ema-every", "1",
                "--sft-data", str(sft_file), "--sft-frac", "0.3", "--sft-ratio", "1.0",
                "--mtp-weight-end", "0.02", "--unlikelihood-start-frac", "0.7",
                "--unlikelihood-weight", "0.05",
                "--curriculum", "auto", "--data-prefetch", "off", "--seed", "3",
            ])
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            log = json.loads((out / "training_log.json").read_text(encoding="utf-8"))
            hp = log["hyperparameters"]
            self.assertEqual(int(hp["total_steps_planned"]), 0)
            self.assertTrue(hp["time_driven"])
            s = log["summary"]
            self.assertTrue(s["time_driven"])
            self.assertTrue(s["stopped_early_by_time_limit"])
            rows = log["rows"]
            self.assertGreaterEqual(len(rows), 10)
            lrs = [float(r["lr"]) for r in rows]
            self.assertLess(lrs[0], max(lrs))                         # warmup から立ち上がる
            self.assertLess(lrs[-1], max(lrs))                         # 終盤 cooldown で下がる
            # MTP 重みは progress に連動して 0.3 → 0.02 へ減衰
            self.assertGreater(float(rows[0]["mtp_weight"]), float(rows[-1]["mtp_weight"]))
            self.assertAlmostEqual(float(rows[-1]["mtp_weight"]), 0.02, places=2)
            # SFT 終盤混合が progress>=0.7 で発火
            self.assertTrue(any(r["sft_phase"] for r in rows))
            self.assertFalse(rows[0]["sft_phase"])
            # unlikelihood が progress>=0.7 で有効化
            self.assertTrue(any(float(r.get("unlikelihood_weight_now", 0.0)) > 0 for r in rows))
            # EMA が progress>=0.5 から開始されている
            self.assertGreaterEqual(int(s["ema_updates"]), 1)
            # ログに /6000 のような誤解を招く分母を出さず elapsed 表示
            self.assertIn("time-driven", res.stdout)
            self.assertRegex(res.stdout, r"step\s+\d+ \| elapsed \d+s/\d+s \(\d+%\) \| loss")
            self.assertNotIn("/6000", res.stdout)

    def test_steps_positive_still_works_with_time_limit(self):
        # 従来 (--steps > 0) の互換: 進捗は step/planned (elapsed と大きい方)
        from scripts.train import lr_at

        v = lr_at(50, 100, 1e-3, 0, schedule="wsd", decay_frac=0.4, warmup_frac=0.1,
                  elapsed_frac=0.0)
        self.assertAlmostEqual(v, 1e-3, places=8)


# ---------------------------------------------------------------------------
# chat.py: 既定キャッシュ OFF + 対話ストリーミング表示
# ---------------------------------------------------------------------------
class ChatStreamingTests(unittest.TestCase):
    def test_chat_cli_cache_flag_default_off(self):
        src = (ROOT / "scripts" / "chat.py").read_text(encoding="utf-8")
        self.assertIn('p.add_argument("--cache", action="store_true"', src)
        self.assertIn("use_cache = cache_supported and args.cache and not args.no_cache", src)

    def test_chat_interactive_streams_output(self):
        from tests._common import build_tiny_tokenizer
        import scripts.chat as chat

        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            corpus = td / "corpus"
            corpus.mkdir()
            with open(corpus / "a.jsonl", "w", encoding="utf-8") as f:
                for i in range(20):
                    f.write(json.dumps({"text": "こんにちは。日本の首都は東京です。京都の四季は美しいです。"
                                                "孤雲LLMは日本語と英語とコードを学びます。",
                                        "source": "wiki_ja"}, ensure_ascii=False) + "\n")
            out = td / "bundle"
            out.mkdir()
            tok = build_tiny_tokenizer(vocab_size=300, save_path=out / "tokenizer.json")
            vocab_actual = len(tok.get_vocab())
            # 超軽量 tiny バンドルを直接保存 (train.py を回さず最短に)
            from kouun.io_utils import save_bundle
            from tests._common import make_tiny_model
            model2, cfg2 = make_tiny_model(seed=7, vocab_size=vocab_actual)
            save_bundle(model2, cfg2, str(out), save_dtype="float32",
                        tokenizer_path=str(out / "tokenizer.json"))

            class FakeStdin:
                def isatty(self):
                    return True

            class Recorder(io.StringIO):
                def __init__(self):
                    super().__init__()
                    self.writes = []
                    self.flushes = 0

                def write(self, s):
                    self.writes.append(s)
                    return super().write(s)

                def flush(self):
                    self.flushes += 1
                    return super().flush()

            inputs = iter(["こんにちは", "/quit"])
            rec = Recorder()
            old_stdin, old_stdout, old_input = sys.stdin, sys.stdout, builtins.input
            try:
                sys.stdin = FakeStdin()
                sys.stdout = rec
                builtins.input = lambda *a, **k: next(inputs)
                chat.main(["--bundle", str(out), "--max-new-tokens", "6", "--temperature", "0",
                           "--no-stop", "--seed", "1"])
            finally:
                sys.stdin, sys.stdout, builtins.input = old_stdin, old_stdout, old_input
            text = rec.getvalue()
            self.assertIn("cache=off (default; --cache で有効)", text)
            self.assertIn("孤雲LLM> ", text)
            self.assertIn("tokens, stop=", text)
            # 計測行が出るまでに複数回の write + flush (逐次表示) があった
            timing_idx = next(i for i, w in enumerate(rec.writes) if "tokens, stop=" in w)
            self.assertGreaterEqual(sum(1 for w in rec.writes[:timing_idx] if "孤雲LLM> " in w), 1)
            self.assertGreaterEqual(rec.flushes, 2)
            # 「孤雲LLM> 」の後、計測行の前に本文が出力されている
            after_prompt = "".join(rec.writes[:timing_idx]).split("孤雲LLM> ", 1)[-1]
            self.assertGreater(len(after_prompt.strip()), 0)
            self.assertNotIn("## 回答", after_prompt)


if __name__ == "__main__":
    unittest.main()
