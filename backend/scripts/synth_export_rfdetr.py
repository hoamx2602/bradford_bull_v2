#!/usr/bin/env python3
"""A synth_frames output as an RF-DETR training set (design/16 §3,
app.generic.synth.train_export): marks inside ignore regions removed, positives only,
split by video, zipped for upload to Colab.

Usage (from backend/):
    python scripts/synth_export_rfdetr.py --src <DATA>/datasets/synth_train_2026-12-10 \
        --valid clipG --zip
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.config import DATA_ROOT  # noqa: E402
from app.generic.synth import train_export  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", type=Path, required=True, help="synth_frames --out folder")
    ap.add_argument("--dst", type=Path, default=None, help="default: <src>_rfdetr")
    ap.add_argument("--valid", nargs="+", default=["clipG"], help="video name prefixes held out for validation")
    ap.add_argument("--sigma-frac", type=float, default=0.002,
                    help="local blur sigma x image long side (about a stroke: ~4 px at 1920)")
    ap.add_argument("--min-diff", type=float, default=10.0,
                    help="RGB distance from the local blur above which an ignore pixel is a mark")
    ap.add_argument("--zip", action="store_true", help="also write <dst>.zip")
    args = ap.parse_args()
    dst = args.dst or args.src.with_name(args.src.name + "_rfdetr")
    if dst.exists():
        shutil.rmtree(dst)
    counts = train_export.export(args.src, dst, set(args.valid), args.sigma_frac, args.min_diff)
    print(json.dumps(counts, indent=1))
    if args.zip:
        print("zip:", shutil.make_archive(str(dst), "zip", dst))
    print("data root:", DATA_ROOT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
