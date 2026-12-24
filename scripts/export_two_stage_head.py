#!/usr/bin/env python3
"""v7: 学習済みバンドルの lm_head 重みを球面 k-means でクラスタリングし、
2 段階層 lm_head (TwoStageLMHead) のクラスタ情報を .pt に保存する。

使い方:
  python scripts/export_two_stage_head.py --bundle outputs/kouun-0.1b \
      --out outputs/kouun-0.1b/two_stage_head.pt --n-clusters 256 --top-clusters 2
"""
from __future__ import annotations

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch  # noqa: E402

from kouun.accel import TwoStageLMHead, save_two_stage_head  # noqa: E402
from kouun.io_utils import load_bundle  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="孤雲LLM v7 2 段階層 lm_head のクラスタを計算・保存")
    p.add_argument("--bundle", default=os.path.join("outputs", "kouun-0.1b"))
    p.add_argument("--out", default=None, help="既定: <bundle>/two_stage_head.pt")
    p.add_argument("--n-clusters", type=int, default=256, help="クラスタ代表数 (既定 256)")
    p.add_argument("--top-clusters", type=int, default=2, help="推論時に本計算する上位クラスタ数 (既定 2)")
    p.add_argument("--iters", type=int, default=4, help="k-means 反復回数 (既定 4)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    model, cfg, _ = load_bundle(args.bundle, device="cpu")
    weight = getattr(model.lm_head, "weight", None)
    if weight is None:
        raise SystemExit("このバンドルは full lm_head (nn.Linear) ではありません")
    t0 = time.time()
    head = TwoStageLMHead(weight.detach().float().cpu(), n_clusters=args.n_clusters,
                          top_clusters=args.top_clusters, iters=args.iters, seed=args.seed)
    out = args.out or os.path.join(args.bundle, "two_stage_head.pt")
    save_two_stage_head(head, out, meta={"bundle": args.bundle, "config_name": cfg.name,
                                         "iters": args.iters, "seed": args.seed})
    print(f"[two-stage-head] saved {out}: {head.cluster_summary()} "
          f"compute_ratio={head.voxel_compute_ratio():.5f} "
          f"(1/{1.0 / max(head.voxel_compute_ratio(), 1e-9):.1f}) {time.time() - t0:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
