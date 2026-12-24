#!/usr/bin/env python3
"""PyTorch CPU vs kouun-rs の実測比較表を作る。

- モデル: demo (実学習 0.05b, 382K params) / small (合成 1.97M) / 05b (合成 19.9M, 0.05b プリセット幅)
- 量子化: f32 / f16 / q8_0 / q4_0
- 追加: two-stage off / prompt lookup / early-exit margin
- 出力: bench/bench_results.json と BENCH.md
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from statistics import median
from typing import Any, Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # kouun-rs/


def _default_repo() -> str:
    """Goun-AI リポジトリ位置。GOUN_AI_REPO → kouun-rs/ の親 (統合配置) → 旧サンドボックス既定の順。"""
    env = os.environ.get("GOUN_AI_REPO")
    parent = os.path.dirname(ROOT)
    for cand in (env, parent, "/workspace/repos/Goun-AI"):
        if cand and os.path.exists(os.path.join(cand, "kouun", "model.py")):
            return cand
    return env or parent


def _default_bin() -> str:
    cands = [
        os.path.join(ROOT, "target", "release", "kouun-rs"),
        os.path.join(ROOT, "target", "x86_64-unknown-linux-musl", "release", "kouun-rs"),
    ]
    for cand in cands:
        if os.path.exists(cand):
            return cand
    return cands[1]


REPO = _default_repo()
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)

import bench_pytorch  # noqa: E402
import export_goun  # noqa: E402
import make_synth_model  # noqa: E402

BIN = _default_bin()
BENCH_DIR = os.path.join(ROOT, "bench")
QUANTS = ["f32", "f16", "q8_0", "q4_0"]


def ensure_bench_model(name: str, bundle_dir: str) -> None:
    cfg = os.path.join(bundle_dir, "config.json")
    w = os.path.join(bundle_dir, "model.safetensors")
    tok = os.path.join(bundle_dir, "tokenizer.json")
    if not (os.path.exists(cfg) and os.path.exists(w) and os.path.exists(tok)):
        print(f"[bench] creating bundle {name} -> {bundle_dir}", flush=True)
        if name == "demo":
            raise RuntimeError("demo bundle missing (Goun-AI repo outputs/demo)")
        make_synth_model.create_bundle(bundle_dir, size=name, seed=20261224, repo=REPO, verbose=False)
    for q in QUANTS:
        out = os.path.join(BENCH_DIR, f"{name}_{q}.goun")
        if not os.path.exists(out):
            print(f"[bench] exporting {name}_{q}.goun", flush=True)
            export_goun.export_goun(cfg, w, tok, out, quant=q, verbose=False)


def run_rust(goun: str, extra: Optional[List[str]] = None, new: int = 64, reps: int = 5) -> Dict[str, Any]:
    out_json = os.path.join(BENCH_DIR, "_tmp_bench.json")
    cmd = [BIN, "--model", goun, "--bench", "--bench-new", str(new), "--bench-repeats", str(reps),
           "--bench-json", out_json] + (extra or [])
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        raise RuntimeError(f"rust bench failed: {' '.join(cmd)}\n{r.stderr[-800:]}")
    with open(out_json, "r", encoding="utf-8") as f:
        return json.load(f)


def brief(d: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "median_tok_per_s": d["median_tok_per_s"],
        "median_ms_per_token": d["median_ms_per_token"],
        "prefill_ms_warm": d["runs"][1]["prefill_ms"] if len(d.get("runs", [])) > 1 else d.get("prefill_ms"),
        "load_ms": d["load_ms"],
        "file_bytes": d["file_bytes"],
        "peak_rss_kb": d["peak_rss_kb"],
        "forwards": d["forwards"],
        "lm_head_evals": d["lm_head_evals"],
        "draft_proposed": d["draft_proposed"],
        "draft_accepted": d["draft_accepted"],
        "early_exits": d["early_exits"],
        "layers_executed": d["layers_executed"],
        "generated_ids": d["generated_ids"],
        "tok_per_s_runs": [r["tok_per_s"] for r in d["runs"]],
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--new", type=int, default=64)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--skip-python", action="store_true")
    p.add_argument("--models", default="demo,small,05b")
    args = p.parse_args(argv)

    os.makedirs(BENCH_DIR, exist_ok=True)
    bundle_dirs = {
        "demo": os.path.join(REPO, "outputs", "demo"),
        "small": "/workspace/work/scratch/bench_models/bundle_small",
        "05b": "/workspace/work/scratch/bench_models/bundle_05b",
    }
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    for m in models:
        ensure_bench_model(m, bundle_dirs[m])

    # バイナリ情報
    bin_size = os.path.getsize(BIN)
    rustc_ver = subprocess.run(["rustc", "--version"], capture_output=True, text=True,
                               env={**os.environ, "PATH": os.path.expanduser("~/.cargo/bin") + ":" + os.environ.get("PATH", "")}).stdout.strip()
    cpu_model = ""
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except Exception:
        pass
    results: Dict[str, Any] = {
        "environment": {
            "cpu": cpu_model,
            "nproc": os.cpu_count(),
            "python": sys.version.split()[0],
            "torch": __import__("torch").__version__,
            "rustc": rustc_ver,
            "binary": BIN,
            "binary_bytes": bin_size,
            "kernel": "runtime dispatch (AVX2/FMA/F16C if available else scalar)",
            "prompt": bench_pytorch.PROMPT_FORMATTED,
            "new_tokens": args.new,
            "rust_repeats": args.reps,
        },
        "models": {},
    }

    for m in models:
        bdir = bundle_dirs[m]
        mres: Dict[str, Any] = {"bundle": bdir}
        # パラメータ数
        with open(os.path.join(bdir, "config.json"), "r", encoding="utf-8") as f:
            cfg = json.load(f)
        # ---- PyTorch 基準 ----
        py_res = None
        if not args.skip_python:
            model, pc, tok = bench_pytorch.load_model(bdir)
            n_params = sum(pp.numel() for pp in model.parameters())
            runs = [bench_pytorch.bench_cached(model, pc, tok, args.new) for _ in range(3)]
            py_res = {
                "n_params": n_params,
                "median_tok_per_s": median([r["tok_per_s"] for r in runs]),
                "median_ms_per_token": median([r["ms_per_token"] for r in runs]),
                "prefill_ms_warm": runs[-1]["prefill_ms"],
                "generated_ids": runs[0]["ids"],
                "tok_per_s_runs": [r["tok_per_s"] for r in runs],
            }
            print(f"[bench] {m} pytorch cached greedy: {py_res['median_tok_per_s']:.1f} tok/s "
                  f"({py_res['median_ms_per_token']:.2f} ms/tok), params={n_params:,}", flush=True)
            del model
            import gc
            gc.collect()
        mres["pytorch_cached_greedy"] = py_res
        mres["rust"] = {}
        for q in QUANTS:
            goun = os.path.join(BENCH_DIR, f"{m}_{q}.goun")
            d = run_rust(goun, [], args.new, args.reps)
            mres["rust"][q] = brief(d)
            print(f"[bench] {m} rust {q}: {d['median_tok_per_s']:.1f} tok/s "
                  f"({d['median_ms_per_token']:.3f} ms/tok)", flush=True)

        # ---- 追加バリアント (q4_0 と f32) ----
        variants: Dict[str, Any] = {}
        for q in ["f32", "q4_0"]:
            goun = os.path.join(BENCH_DIR, f"{m}_{q}.goun")
            base_ids = mres["rust"][q]["generated_ids"]
            v: Dict[str, Any] = {}
            d = run_rust(goun, ["--no-two-stage"], args.new, args.reps)
            v["no_two_stage"] = {**brief(d), "same_ids_as_base": d["generated_ids"] == base_ids}
            d = run_rust(goun, ["--prompt-lookup", "--prompt-lookup-max", "8"], args.new, args.reps)
            v["prompt_lookup"] = {**brief(d), "same_ids_as_base": d["generated_ids"] == base_ids}
            for margin in [0.5, 1.0, 2.0]:
                d = run_rust(goun, ["--early-exit-margin", str(margin)], args.new, 3)
                agree = sum(1 for a, b in zip(d["generated_ids"], base_ids) if a == b)
                v[f"early_exit_m{margin}"] = {
                    **brief(d),
                    "same_ids_as_base": d["generated_ids"] == base_ids,
                    "id_agreement": agree / max(1, len(base_ids)),
                }
            variants[q] = v
            print(f"[bench] {m} variants ({q}): "
                  f"no2stage={v['no_two_stage']['median_tok_per_s']:.1f}, "
                  f"pld={v['prompt_lookup']['median_tok_per_s']:.1f} (same_ids={v['prompt_lookup']['same_ids_as_base']}), "
                  f"ee0.5={v['early_exit_m0.5']['median_tok_per_s']:.1f}, "
                  f"ee1.0={v['early_exit_m1.0']['median_tok_per_s']:.1f}, "
                  f"ee2.0={v['early_exit_m2.0']['median_tok_per_s']:.1f}", flush=True)
        mres["variants"] = variants
        results["models"][m] = mres
        with open(os.path.join(BENCH_DIR, "bench_results.json"), "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

    # ---- BENCH.md ----
    lines: List[str] = []
    env = results["environment"]
    lines.append("# kouun-rs ベンチマーク実測結果\n")
    lines.append(f"- CPU: {env['cpu']} ({env['nproc']} cores)")
    lines.append(f"- PyTorch {env['torch']} (CPU, threads=4), Python {env['python']}")
    lines.append(f"- Rust: {env['rustc']}, binary {env['binary_bytes']:,} bytes (static musl, 依存: memmap2 + serde_json のみ)")
    lines.append(f"- プロンプト: `{env['prompt']!r}` / 新規生成 {env['new_tokens']} トークン / greedy (temperature 0, repetition_penalty 1.0, allowed mask)")
    lines.append(f"- Rust は中央値 ({env['rust_repeats']} 回反復)、PyTorch は 3 回中央値。tok/s は decode 区間のみ (prefill 除く)。")
    lines.append("- kouun-rs は **単一スレッド**、PyTorch は 4 threads で実行。共有ホスト上の実測のため負荷により ±20% 程度変動する。")
    lines.append("- kouun-rs のカーネルは実行時検出で AVX2/FMA/F16C にディスパッチ (この CPU では AVX2/FMA/F16C 使用)。\n")

    for m, mres in results["models"].items():
        py = mres.get("pytorch_cached_greedy")
        rust = mres["rust"]
        n_params = py["n_params"] if py else None
        lines.append(f"## モデル `{m}`" + (f" — {n_params:,} params" if n_params else ""))
        lines.append("")
        lines.append("| ランタイム | 量子化 | ファイル | tok/s | ms/token | 対 PyTorch | 起動(load) | peak RSS |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        if py:
            lines.append(f"| **PyTorch CPU (cached)** | f32 | — | {py['median_tok_per_s']:.1f} | {py['median_ms_per_token']:.2f} | 1.0x | — | — |")
        for q in QUANTS:
            r = rust[q]
            speed = r["median_tok_per_s"]
            x = speed / py["median_tok_per_s"] if py else float("nan")
            lines.append(
                f"| **kouun-rs** | {q} | {r['file_bytes']:,} B ({r['file_bytes']/1e6:.2f} MB) | "
                f"{speed:.1f} | {r['median_ms_per_token']:.3f} | {x:.1f}x | {r['load_ms']:.1f} ms | "
                f"{r['peak_rss_kb']/1024:.1f} MB |"
            )
        lines.append("")
        v = mres.get("variants", {})
        if v:
            lines.append("追加機能 (greedy, 64 tokens):")
            lines.append("")
            lines.append("| モデル量子化 | 設定 | tok/s | ms/token | 出力ID一致 | 備考 |")
            lines.append("|---|---|---:|---:|---|---|")
            for q in ["f32", "q4_0"]:
                if q not in v:
                    continue
                base = rust[q]
                lines.append(f"| {q} | baseline (two-stage on) | {base['median_tok_per_s']:.1f} | {base['median_ms_per_token']:.3f} | — | lm_head evals {base['lm_head_evals']:,} |")
                nts = v[q]["no_two_stage"]
                lines.append(f"| {q} | --no-two-stage | {nts['median_tok_per_s']:.1f} | {nts['median_ms_per_token']:.3f} | {nts['same_ids_as_base']} | lm_head evals {nts['lm_head_evals']:,} |")
                pld = v[q]["prompt_lookup"]
                lines.append(f"| {q} | --prompt-lookup | {pld['median_tok_per_s']:.1f} | {pld['median_ms_per_token']:.3f} | {pld['same_ids_as_base']} | forwards {pld['forwards']} (draft {pld['draft_accepted']}/{pld['draft_proposed']} accept) |")
                for margin in [0.5, 1.0, 2.0]:
                    ee = v[q][f"early_exit_m{margin}"]
                    lines.append(
                        f"| {q} | --early-exit-margin {margin} | {ee['median_tok_per_s']:.1f} | {ee['median_ms_per_token']:.3f} | "
                        f"{ee['same_ids_as_base']} ({ee['id_agreement']*100:.0f}%) | exits {ee['early_exits']}/63, layers {ee['layers_executed']} |"
                    )
            lines.append("")
            lines.append("※ early exit は残り層をスキップする近似高速化 (margin を下げるほど速いが出力は変わる)。")
            lines.append("※ prompt lookup drafting は greedy 限定・n-gram 下書きをバッチ検証 (出力は baseline と厳密一致)。")
            lines.append("※ two-stage lm_head (クラスタ + 行ノルム上界) は厳密 (全走査と同一 argmax)。")
            lines.append("")
    with open(os.path.join(ROOT, "BENCH.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote BENCH.md and bench/bench_results.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
