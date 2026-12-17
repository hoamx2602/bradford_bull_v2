#!/usr/bin/env python3
"""Synthetic kit logos, step 1 (docs/design/15): print a club's logo files on its
kit fabric, bent and folded, and write a review sheet next to real crops.

Writes OUT/samples/<brand>/NNNN.jpg, OUT/compare.jpg (synthetic | real per brand)
and OUT/summary.json. Real crops come from an E0 run folder (crops.json + crops/).

Usage (from backend/):
    python scripts/synth_kit_paste.py --kit home
    python scripts/synth_kit_paste.py --club bradford_bulls --real DATA/results/e0_2026-12-09
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.config import DATA_ROOT, REGISTRY_DIR, get_settings  # noqa: E402
from app.generic.registry import load_registry  # noqa: E402
from app.generic.synth import kit_paste  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--club", default="bradford_bulls")
    ap.add_argument("--out", type=Path, default=DATA_ROOT / "results" / "synth_kit_2026-12-09")
    ap.add_argument("--real", type=Path, default=DATA_ROOT / "results" / "e0_2026-12-09",
                    help="E0 folder with crops.json and crops/ (real crops for the sheet)")
    ap.add_argument("--kit", help="one kit of the club pack; all kits when omitted")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    s = get_settings()
    reg = load_registry(REGISTRY_DIR)
    entry = reg.club_entry(args.club)
    if entry is None:
        sys.exit(f"no club pack {args.club!r}")
    brands = sorted(entry.pack.brands)
    if args.kit and args.kit not in entry.pack.kits:
        sys.exit(f"{args.club} has no kit {args.kit!r}; kits: {', '.join(entry.pack.kits)}")
    views, fabric = kit_paste.club_kit_views(entry, brands, s, kits=[args.kit] if args.kit else None,
                                             seed=args.seed)
    print(f"fabric: {fabric}")
    for b in brands:
        print(f"  {b:22} {len(views.get(b, []))} views")
    for b, ims in views.items():
        d = args.out / "samples" / b
        d.mkdir(parents=True, exist_ok=True)
        for n, im in enumerate(ims):
            im.save(d / f"{n:04d}.jpg", quality=92)
    real: dict[str, list[Image.Image]] = defaultdict(list)
    meta = args.real / "crops.json"
    if meta.exists():
        for c in json.loads(meta.read_text()):
            if c["label"] in views and len(real[c["label"]]) < 6:
                real[c["label"]].append(Image.open(args.real / "crops" / c["file"]))
    kit_paste.compare_sheet(views, real).save(args.out / "compare.jpg", quality=90)
    (args.out / "summary.json").write_text(json.dumps({
        "club": args.club, "kit": args.kit, "validFrom": entry.pack.valid_from.isoformat(), "fabric": fabric,
        "views": {b: len(v) for b, v in views.items()},
        "settings": {"bend_max": s.generic_synth_bend_max, "fold_amp": s.generic_synth_fold_amp,
                     "fold_shade": s.generic_synth_fold_shade,
                     "print_visible": s.generic_synth_print_visible,
                     "views_per_size": s.generic_synth_views_per_size,
                     "sizes_px": s.generic_synth_sizes_px}}, indent=1))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
