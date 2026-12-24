#!/usr/bin/env python3
"""Goun-AI リポジトリ同梱用の薄い入口 (実体は kouun-rs/tools/export_goun.py)。

Goun-AI 統合配置 (kouun-rs/scripts/export_kouun_rs.py) から実行:
  python3 kouun-rs/scripts/export_kouun_rs.py --bundle outputs/kouun-0.05b --out kouun-0.05b_q4_0.goun --quant q4_0

kouun-rs ディレクトリ内から実行:
  python3 scripts/export_kouun_rs.py --bundle ../outputs/kouun-0.05b --out kouun-0.05b_q4_0.goun --quant q4_0
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)  # kouun-rs/ (または Goun-AI/scripts に置いた場合は Goun-AI/)
for cand in (
    os.path.join(ROOT, "tools"),             # kouun-rs/scripts/ -> kouun-rs/tools
    os.path.join(ROOT, "kouun-rs", "tools"), # Goun-AI/scripts/ -> kouun-rs/tools
):
    if os.path.isdir(cand):
        sys.path.insert(0, cand)
        break

import export_goun  # noqa: E402

if __name__ == "__main__":
    sys.exit(export_goun.main())
