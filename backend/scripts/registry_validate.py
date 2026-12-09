#!/usr/bin/env python3
"""Validate every League / Club / Fixture pack under registry/ (design/11 Phase 3a).

Usage (from backend/):
    python scripts/registry_validate.py                 # REGISTRY_DIR
    python scripts/registry_validate.py --root DIR      # another registry tree
    python scripts/registry_validate.py --table bradford_bulls home
                                                        # also print a kit's brand -> slot table
Exit code 1 when any error is found (warnings alone exit 0).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))
from app.config import REGISTRY_DIR  # noqa: E402
from app.generic.registry import load_registry, validate_registry  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=REGISTRY_DIR)
    ap.add_argument("--table", nargs=2, metavar=("CLUB", "KIT"))
    args = ap.parse_args()

    reg = load_registry(args.root)
    n_packs = sum(len(v) for v in reg.leagues.values()) + sum(len(v) for v in reg.clubs.values())
    print(f"{n_packs} league/club pack, {len(reg.fixtures)} fixture  ({args.root})")
    issues = validate_registry(reg)
    for i in issues:
        print(f"[{i.level.upper():7}] {i.code:24} {i.where}\n          {i.message}")
    n_err = sum(i.level == "error" for i in issues)
    print(f"\n{n_err} lỗi, {len(issues) - n_err} cảnh báo")

    if args.table:
        club, kit = args.table
        cands = reg.candidates(club, kit)
        print(f"\n{club} / {kit}: {len(cands)} brand")
        for brand, slots in sorted(cands.items(), key=lambda kv: kv[1]):
            print(f"  {brand:22} {', '.join(slots)}")
    return 1 if n_err else 0


if __name__ == "__main__":
    sys.exit(main())
