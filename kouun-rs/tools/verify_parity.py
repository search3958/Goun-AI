#!/usr/bin/env python3
"""PyTorch (Goun-AI 参照実装) vs kouun-rs の数値一致・greedy 一致・トークナイザ一致を検証。

流れ:
  1. 合成 tiny バンドル (Goun-AI の config/tokenizer からランダム初期化) と実 demo バンドルを用意
  2. export_goun.py で f32 / f16 / q8_0 / q4_0 の .goun を書き出す
  3. PyTorch 参照: 全位置 logits と greedy 生成列を計算
     - q8_0 / q4_0 / f16 は「量子化後データを逆量子化した重み」での PyTorch 参照も計算し、
       Rust の量子化ドット積実装が正確であること (厳しい許容差) と、元 f32 からの劣化を分けて評価
  4. kouun-rs バイナリを実行 (--dump-logits / --ids-out / --encode) して比較
  5. --prompt-lookup / --two-stage / --no-two-stage / --early-exit-margin(大) の整合性も確認

終了コード 0 = 全ハードチェック通過。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from typing import Dict, List, Optional, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
KOUUN_RS_ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import export_goun  # noqa: E402
import make_synth_model  # noqa: E402

def _default_repo() -> str:
    """Goun-AI リポジトリ位置。GOUN_AI_REPO → kouun-rs/ の親 (統合配置) → 旧サンドボックス既定の順。"""
    env = os.environ.get("GOUN_AI_REPO")
    parent = os.path.dirname(KOUUN_RS_ROOT)
    for cand in (env, parent, "/workspace/repos/Goun-AI"):
        if cand and os.path.exists(os.path.join(cand, "kouun", "model.py")):
            return cand
    return env or parent


def _default_bin() -> str:
    cands = [
        os.path.join(KOUUN_RS_ROOT, "target", "release", "kouun-rs"),
        os.path.join(KOUUN_RS_ROOT, "target", "x86_64-unknown-linux-musl", "release", "kouun-rs"),
    ]
    for cand in cands:
        if os.path.exists(cand):
            return cand
    return cands[1]


REPO_DEFAULT = _default_repo()
BIN_DEFAULT = _default_bin()

PROMPTS = [
    "こんにちは。",
    "日本の首都はどこですか？",
    "孤雲LLMは小さな言語モデルです。",
    "What is Python?",
    "def add(a, b):\n    return a + b\n",
    "1 2 3   456\n\n## 見出し\n- item",
]

TOKENIZER_TEXTS = [
    "こんにちは。",
    "日本の首都はどこですか？",
    "孤雲LLMは日本語と英語とコードを学びます。",
    "What is Python? Python is a programming language.",
    "I'm sure we'll see 're-do' and don't forget: it's 3.14!",
    "def add(a, b):\n    return a + b  # comment\n",
    "1 2 3   456\t789\n\n## 見出し\n- item\n- another",
    "   leading and trailing spaces   ",
    "カタカナ・ひらがな、漢字。記号！？「」（）",
    "emoji 🍎🍊 and accents café naïve",
    "a" * 50 + " " + "b" * 3,
    "《孤独雲》2026-12-24 22:00:00 +0900",
    "",
]


def run(cmd: List[str], timeout: int = 300) -> subprocess.CompletedProcess:
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"command failed ({r.returncode}): {' '.join(cmd)}\nSTDOUT: {r.stdout[-2000:]}\nSTDERR: {r.stderr[-2000:]}")
    return r


def load_bundle_torch(repo: str, bundle: str):
    """Goun-AI の KouunLLM を safetensors から読み込む (read-only import)。"""
    if repo not in sys.path:
        sys.path.insert(0, repo)
    import torch
    from safetensors.torch import load_file
    from kouun.config import KouunConfig
    from kouun.model import KouunLLM

    torch.set_num_threads(4)
    with open(os.path.join(bundle, "config.json"), "r", encoding="utf-8") as f:
        cfg = KouunConfig.from_dict(json.load(f))
    model = KouunLLM(cfg)
    sd = load_file(os.path.join(bundle, "model.safetensors"))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    # 量子化・サンプリング検証用の EMA 等ではなく、単純に重みから forward するので追加処理なし
    model.eval()
    return model, cfg


def load_model_from_goun_dequant_torch(repo: str, goun_path: str, cfg_dict: dict):
    """`.goun` の量子化後データを numpy で逆量子化して PyTorch モデルに積む (量子化ドット積の厳密参照)。"""
    if repo not in sys.path:
        sys.path.insert(0, repo)
    import numpy as np
    import torch
    from kouun.config import KouunConfig
    from kouun.model import KouunLLM

    with open(goun_path, "rb") as f:
        preamble = f.read(64)
        hlen = int.from_bytes(preamble[12:16], "little")
        header = json.loads(f.read(hlen).decode("utf-8"))
        data_offset = int.from_bytes(preamble[16:24], "little")
        f.seek(data_offset)
        data = f.read()
    sd = {}
    # packed experts 形式 (gate_up/down) でロード済みモデルに詰めるため、旧形式名に変換する
    for t in header["tensors"]:
        name = t["name"]
        if name.endswith(".row_norms"):
            continue
        arr = export_goun.dequantize_tensor(t["dtype"], data[t["offset"]: t["offset"] + t["nbytes"]], tuple(t["shape"]))
        sd[name] = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
    cfg = KouunConfig.from_dict(cfg_dict)
    model = KouunLLM(cfg)
    # 旧形式 experts.{i}.gate_proj.weight を pre-hook が packed に変換する
    missing, unexpected = model.load_state_dict(sd, strict=False)
    model.eval()
    return model, cfg


def ref_forward_all_logits(model, cfg, ids: List[int]):
    import torch
    from kouun.model import KouunCache
    with torch.inference_mode():
        cache = KouunCache(model)
        logits = model.forward_with_cache(torch.tensor([ids], dtype=torch.long), cache)
        return logits[0].float().numpy()


def ref_greedy(model, cfg, tok, prompt_text: str, max_new: int = 20, bos: int = 0, eos: int = 1, pad: int = 2, unk: int = 3) -> List[int]:
    import torch
    from kouun.generate import build_allowed_mask
    from kouun.model import KouunCache
    ids = [bos] + tok.encode(prompt_text, add_special_tokens=False).ids
    mask = build_allowed_mask(tok, cfg.vocab_size, torch.device("cpu"), bos, eos, pad, unk)
    out: List[int] = []
    with torch.inference_mode():
        cache = KouunCache(model)
        cur = model.forward_with_cache(torch.tensor([ids], dtype=torch.long), cache, logits_to_keep=1)[0, -1].float()
        for _ in range(max_new):
            sl = cur.masked_fill(~mask, float("-inf"))
            nxt = int(torch.argmax(sl).item())
            if nxt == eos:
                break
            out.append(nxt)
            if len(out) >= max_new:
                break
            cur = model.forward_with_cache(torch.tensor([[nxt]], dtype=torch.long), cache, logits_to_keep=1)[0, -1].float()
    return out


def compare_logits(ref, got) -> Dict[str, object]:
    import numpy as np
    r = np.asarray(ref, dtype=np.float64)
    g = np.asarray(got, dtype=np.float64)
    if r.shape != g.shape:
        return {"shape_mismatch": [list(r.shape), list(g.shape)]}
    diff = np.abs(r - g)
    denom = np.maximum(np.abs(r), 1e-6)
    am_r = r.argmax(-1)
    am_g = g.argmax(-1)
    # top5 overlap per position
    top5_r = np.argsort(-r, axis=-1)[:, :5]
    top5_g = np.argsort(-g, axis=-1)[:, :5]
    overlap = [len(set(a.tolist()) & set(b.tolist())) / 5.0 for a, b in zip(top5_r, top5_g)]
    return {
        "max_abs": float(diff.max()),
        "mean_abs": float(diff.mean()),
        "max_rel": float((diff / denom).max()),
        "argmax_match": bool((am_r == am_g).all()),
        "argmax_match_frac": float((am_r == am_g).mean()),
        "top5_overlap_mean": float(np.mean(overlap)),
    }


def rust_dump_logits(bin_path: str, goun: str, text: str, out_json: str, extra: Optional[List[str]] = None) -> dict:
    cmd = [bin_path, "--model", goun, "--prompt", text, "--mode", "raw", "--dump-logits", out_json, "--dump-all-logits"]
    if extra:
        cmd += extra
    run(cmd)
    with open(out_json, "r", encoding="utf-8") as f:
        return json.load(f)


def rust_greedy(bin_path: str, goun: str, text: str, ids_out: str, max_new: int = 20, extra: Optional[List[str]] = None) -> dict:
    cmd = [bin_path, "--model", goun, "--prompt", text, "--mode", "raw", "--temp", "0", "--rep", "1.0",
           "--max-new", str(max_new), "--no-stop", "--no-stream", "--ids-out", ids_out]
    if extra:
        cmd += extra
    run(cmd)
    with open(ids_out, "r", encoding="utf-8") as f:
        return json.load(f)


def rust_encode(bin_path: str, goun: str, text: str) -> dict:
    r = run([bin_path, "--model", goun, "--encode", text])
    return json.loads(r.stdout)


def tokenizer_parity(repo: str, tok_path: str, bin_path: str, goun: str) -> Dict[str, object]:
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tok_path)
    mismatches = []
    decode_mismatch = []
    for text in TOKENIZER_TEXTS:
        ref = tok.encode(text, add_special_tokens=False).ids
        got = rust_encode(bin_path, goun, text)
        if ref != got["ids"]:
            mismatches.append({
                "text": text,
                "ref_ids": ref,
                "rust_ids": got["ids"],
                "ref_tokens": tok.encode(text, add_special_tokens=False).tokens,
            })
        ref_dec = tok.decode(ref, skip_special_tokens=False)
        if ref_dec != got["decoded"]:
            decode_mismatch.append({"text": text, "ref": ref_dec, "rust": got["decoded"]})
    return {"texts": len(TOKENIZER_TEXTS), "encode_mismatches": mismatches, "decode_mismatches": decode_mismatch}


def evaluate_bundle(repo: str, bin_path: str, name: str, bundle: str, work: str, quants: List[str], max_new: int = 20) -> Dict[str, object]:
    out_dir = os.path.join(work, "goun_" + name)
    os.makedirs(out_dir, exist_ok=True)
    goun_paths = {}
    export_infos = {}
    for q in quants:
        p = os.path.join(out_dir, f"{name}_{q}.goun")
        export_infos[q] = export_goun.export_goun(
            os.path.join(bundle, "config.json"),
            os.path.join(bundle, "model.safetensors"),
            os.path.join(bundle, "tokenizer.json"),
            p, quant=q, verbose=False,
        )
        goun_paths[q] = p

    # PyTorch 参照モデル (元の f32 重み)
    model_orig, cfg = load_bundle_torch(repo, bundle)
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(bundle, "tokenizer.json"))
    with open(os.path.join(bundle, "config.json"), "r", encoding="utf-8") as f:
        cfg_dict = json.load(f)

    ref_logits_f32 = {}
    ref_greedy_f32 = {}
    for pi, text in enumerate(PROMPTS):
        ids = [cfg.bos_token_id] + tok.encode(text, add_special_tokens=False).ids
        ref_logits_f32[pi] = ref_forward_all_logits(model_orig, cfg, ids)
        ref_greedy_f32[pi] = ref_greedy(model_orig, cfg, tok, text, max_new=max_new)

    results: Dict[str, object] = {"bundle": bundle, "name": name, "quants": {}}
    for q in quants:
        print(f"  [{name}] quant={q} ...", flush=True)
        goun = goun_paths[q]
        # 量子化後データを逆量子化した PyTorch 参照 (f32 のときは元モデルと同一)
        if q == "f32":
            model_deq, cfg_d = model_orig, cfg
        else:
            model_deq, cfg_d = load_model_from_goun_dequant_torch(repo, goun, cfg_dict)

        qres: Dict[str, object] = {
            "goun_path": goun,
            "file_bytes": export_infos[q]["file_bytes"],
            "header_bytes": export_infos[q]["header_bytes"],
            "dtype_counts": export_infos[q]["dtype_counts"],
            "per_prompt": [],
        }
        worst_vs_deq = 0.0
        worst_vs_orig = 0.0
        all_argmax_match_deq = True
        greedy_exact_vs_deq = True
        greedy_agree_vs_orig = []
        for pi, text in enumerate(PROMPTS):
            dump = rust_dump_logits(bin_path, goun, text, os.path.join(out_dir, f"logits_{q}_{pi}.json"))
            ref_ids = [cfg.bos_token_id] + tok.encode(text, add_special_tokens=False).ids
            ids_match = dump["prompt_ids"] == ref_ids
            got = dump["logits"]
            # dequant 参照
            ref_deq = ref_logits_f32[pi]
            if q != "f32":
                # dequant 参照モデルで再計算 (プロンプトごと)
                ref_deq = ref_forward_all_logits(model_deq, cfg_d, ref_ids)
            cmp_deq = compare_logits(ref_deq, got)
            cmp_orig = compare_logits(ref_logits_f32[pi], got) if q != "f32" else cmp_deq
            # greedy
            ids_out = os.path.join(out_dir, f"greedy_{q}_{pi}.json")
            gr = rust_greedy(bin_path, goun, text, ids_out, max_new=max_new)
            ref_g_deq = ref_greedy_f32[pi] if q == "f32" else ref_greedy(model_deq, cfg_d, tok, text, max_new=max_new)
            exact = gr["ids"] == ref_g_deq
            if not exact:
                greedy_exact_vs_deq = False
            # 元 f32 との greedy 一致率 (先頭から一致した数 / min len)
            ref_g_orig = ref_greedy_f32[pi]
            m = min(len(gr["ids"]), len(ref_g_orig), max_new)
            agree = 0
            for a, b in zip(gr["ids"], ref_g_orig):
                if a == b:
                    agree += 1
                else:
                    break
            greedy_agree_vs_orig.append(agree / max(1, m))
            worst_vs_deq = max(worst_vs_deq, cmp_deq.get("max_abs", float("inf")))
            worst_vs_orig = max(worst_vs_orig, cmp_orig.get("max_abs", float("inf")))
            if not cmp_deq.get("argmax_match", False):
                all_argmax_match_deq = False
            qres["per_prompt"].append({
                "prompt": text,
                "prompt_ids_match": ids_match,
                "vs_dequant_ref": cmp_deq,
                "vs_orig_f32": cmp_orig,
                "greedy_ids": gr["ids"],
                "greedy_exact_vs_dequant_ref": exact,
                "greedy_prefix_agreement_vs_orig_f32": agree / max(1, m),
                "text": gr["text"][:120],
            })
        qres["worst_max_abs_vs_dequant_ref"] = worst_vs_deq
        qres["worst_max_abs_vs_orig_f32"] = worst_vs_orig
        qres["argmax_match_all_vs_dequant_ref"] = all_argmax_match_deq
        qres["greedy_exact_all_vs_dequant_ref"] = greedy_exact_vs_deq
        qres["greedy_prefix_agreement_vs_orig_f32_mean"] = sum(greedy_agree_vs_orig) / max(1, len(greedy_agree_vs_orig))
        # 許容差 (ハードチェック)
        if q == "f32":
            tol = 1e-4
        elif q == "f16":
            tol = 2e-3
        else:
            tol = 2e-3  # 逆量子化参照との比較なので Rust のドット積誤差のみ
        qres["tolerance_vs_dequant_ref"] = tol
        qres["pass_logits"] = bool(worst_vs_deq <= tol and all_argmax_match_deq)
        qres["pass_greedy"] = bool(greedy_exact_vs_deq)
        results["quants"][q] = qres
        print(f"    -> max_abs_vs_deq={worst_vs_deq:.3e} argmax_all={all_argmax_match_deq} greedy_exact={greedy_exact_vs_deq}", flush=True)
        try:
            del model_deq
        except Exception:
            pass
        import gc as _gc
        _gc.collect()

    # 追加整合性チェック (f32 があれば f32): prompt-lookup / two-stage off / early-exit 大 (無効相当)
    f32_goun = goun_paths.get("f32", goun_paths[quants[0]])
    extra_checks = {}
    text0 = PROMPTS[2]
    ids_out0 = os.path.join(out_dir, "greedy_f32_pld.json")
    base = rust_greedy(bin_path, f32_goun, text0, os.path.join(out_dir, "greedy_f32_base.json"), max_new=max_new)
    pld = rust_greedy(bin_path, f32_goun, text0, ids_out0, max_new=max_new, extra=["--prompt-lookup", "--prompt-lookup-max", "8"])
    extra_checks["prompt_lookup_same_ids"] = pld["ids"] == base["ids"]
    extra_checks["prompt_lookup_stats"] = pld["stats"]
    nots = rust_greedy(bin_path, f32_goun, text0, os.path.join(out_dir, "greedy_f32_notwostage.json"), max_new=max_new, extra=["--no-two-stage"])
    extra_checks["no_two_stage_same_ids"] = nots["ids"] == base["ids"]
    extra_checks["two_stage_stats_base"] = base["stats"]
    extra_checks["no_two_stage_stats"] = nots["stats"]
    hi = rust_greedy(bin_path, f32_goun, text0, os.path.join(out_dir, "greedy_f32_ee_hi.json"), max_new=max_new, extra=["--early-exit-margin", "1e9"])
    extra_checks["early_exit_threshold_huge_same_ids"] = hi["ids"] == base["ids"]
    extra_checks["early_exit_threshold_huge_no_exits"] = hi["stats"]["early_exits"] == 0
    results["extra_checks"] = extra_checks
    results["tokenizer"] = tokenizer_parity(repo, os.path.join(bundle, "tokenizer.json"), bin_path, f32_goun)
    return results


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="PyTorch vs kouun-rs 一致検証")
    p.add_argument("--bin", default=BIN_DEFAULT)
    p.add_argument("--repo", default=REPO_DEFAULT)
    p.add_argument("--workdir", default=None)
    p.add_argument("--out", default=os.path.join(KOUUN_RS_ROOT, "tests", "fixtures", "parity_report.json"))
    p.add_argument("--skip-demo", action="store_true")
    p.add_argument("--skip-synth", action="store_true")
    p.add_argument("--quants", default="f32,f16,q8_0,q4_0")
    p.add_argument("--max-new", type=int, default=20)
    args = p.parse_args(argv)

    if not os.path.exists(args.bin):
        print(f"error: binary not found: {args.bin}", file=sys.stderr)
        return 2
    work = args.workdir or tempfile.mkdtemp(prefix="kouun_parity_")
    os.makedirs(work, exist_ok=True)
    quants = [q.strip() for q in args.quants.split(",") if q.strip()]

    report: Dict[str, object] = {"binary": args.bin, "workdir": work, "bundles": {}}
    ok = True

    if not args.skip_synth:
        synth_bundle = os.path.join(work, "bundle_synth_tiny")
        make_synth_model.create_bundle(synth_bundle, size="tiny", seed=1234, repo=args.repo, verbose=False)
        res = evaluate_bundle(args.repo, args.bin, "synth_tiny", synth_bundle, work, quants, max_new=args.max_new)
        report["bundles"]["synth_tiny"] = res
    if not args.skip_demo:
        demo_bundle = os.path.join(args.repo, "outputs", "demo")
        res = evaluate_bundle(args.repo, args.bin, "demo", demo_bundle, work, quants, max_new=args.max_new)
        report["bundles"]["demo"] = res

    # 集計・判定
    summary_lines = []
    for bname, bres in report["bundles"].items():
        for q, qres in bres["quants"].items():
            passed = qres["pass_logits"] and qres["pass_greedy"]
            ok = ok and passed
            summary_lines.append(
                f"{bname:12s} {q:5s} pass={passed} max_abs_vs_deq={qres['worst_max_abs_vs_dequant_ref']:.3e} "
                f"argmax_all={qres['argmax_match_all_vs_dequant_ref']} greedy_exact={qres['greedy_exact_all_vs_dequant_ref']} "
                f"max_abs_vs_orig_f32={qres['worst_max_abs_vs_orig_f32']:.3e} greedy_agree_orig={qres['greedy_prefix_agreement_vs_orig_f32_mean']:.2f}"
            )
        ex = bres["extra_checks"]
        for k in ("prompt_lookup_same_ids", "no_two_stage_same_ids", "early_exit_threshold_huge_same_ids", "early_exit_threshold_huge_no_exits"):
            ok = ok and bool(ex[k])
        tk = bres["tokenizer"]
        tok_ok = (len(tk["encode_mismatches"]) == 0 and len(tk["decode_mismatches"]) == 0)
        ok = ok and tok_ok
        summary_lines.append(
            f"{bname:12s} tokenizer encode_mismatch={len(tk['encode_mismatches'])}/{tk['texts']} decode_mismatch={len(tk['decode_mismatches'])}"
        )
        summary_lines.append(f"{bname:12s} extra: " + ", ".join(f"{k}={ex[k]}" for k in ex if isinstance(ex[k], bool)))

    report["all_passed"] = ok
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("\n".join(summary_lines))
    print(f"report: {args.out}")
    print("ALL PASSED" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
