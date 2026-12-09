"""Club Pack artefacts (design/11 Phase 3a.4, design/13 §9): what a pack turns
into before any match of that club has been seen.

- kit colour signature: per kit, the kit colours (sRGB and CIELAB) taken from the
  kit pictures with their backdrop removed (gallery.kit_colours);
- reference gallery: broadcast-like renders of every logo file of every brand
  (gallery.broadcastise), the matcher's day-0 references;
- review sheet: one row per brand (the file on a kit colour, then renders from
  small to large) for a person to check before the pack is used.

build_artefacts writes them under one directory with summary.json; the matcher
and E0 use club_galleries directly. Rendering only: no model is loaded here.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from app.generic import gallery as G
from app.generic.registry.loader import Entry
from app.generic.registry.validator import image_problem

log = logging.getLogger(__name__)


def srgb_to_lab(rgb: tuple[int, int, int]) -> tuple[float, float, float]:
    """sRGB (0-255) -> CIELAB (D65), the space colour distances are compared in."""
    c = np.asarray(rgb, dtype=np.float64) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = m @ c / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    lab = (116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2]))
    return tuple(round(float(v), 2) for v in lab)  # type: ignore[return-value]


@dataclass
class ClubGallery:
    colours: list[tuple[int, int, int]]
    plain: dict[str, list[Image.Image]] = field(default_factory=dict)
    renders: dict[str, list[Image.Image]] = field(default_factory=dict)
    no_artwork: list[str] = field(default_factory=list)
    skipped_files: list[str] = field(default_factory=list)


def club_galleries(entry: Entry, brands: list[str], settings) -> ClubGallery:
    """Plain and broadcast renders of `brands` of one club pack version, on the
    colours of all its kits. Unreadable logo files are skipped (the validator
    reports them); a brand with no usable file, or whose artwork stands out from
    none of the kit colours, lands in `no_artwork`."""
    pack, base = entry.pack, entry.base_dir
    colours = G.kit_colours([base / img.file for k in pack.kits.values() for img in k.images])
    out = ClubGallery(colours)
    for key in brands:
        brand = pack.brands.get(key)
        logos = []
        for f in (brand.logos if brand else []):
            if image_problem(base / f):
                out.skipped_files.append(f)
                continue
            logos.append(G.load_logo(base / f))
        if not logos:
            out.no_artwork.append(key)
            continue
        renders = [
            im for i, lg in enumerate(logos)
            for im in G.broadcastise(lg, colours, settings.generic_gallery_sizes_px,
                                     settings.generic_gallery_per_size, seed=i,
                                     mono=settings.generic_gallery_mono,
                                     motion=settings.generic_gallery_motion,
                                     cast=settings.generic_gallery_cast,
                                     min_visible=settings.generic_gallery_min_visible,
                                     max_solidity=settings.generic_gallery_mono_max_solidity)]
        if not renders:                 # artwork invisible on every kit colour (or empty)
            out.no_artwork.append(key)
            continue
        out.plain[key] = [im for lg in logos for im in G.plain(lg, colours)]
        out.renders[key] = renders
    return out


def kit_signature(entry: Entry) -> dict[str, list[dict]]:
    """kit name -> its colours (white and black always first), sRGB and CIELAB."""
    base = entry.base_dir
    return {name: [{"rgb": list(c), "lab": list(srgb_to_lab(c))}
                   for c in G.kit_colours([base / img.file for img in kit.images])]
            for name, kit in sorted(entry.pack.kits.items())}


def review_sheet(gal: ClubGallery, per_row: int = 8, cell: int = 72) -> Image.Image:
    """One row per brand: the file on its first kit colour, then `per_row` renders
    spread over the gallery (small sizes first, as they were rendered)."""
    rows = sorted(gal.renders)
    sheet = Image.new("RGB", (160 + (per_row + 1) * cell, max(1, len(rows)) * (cell + 8)), (24, 24, 24))
    d = ImageDraw.Draw(sheet)
    for r, key in enumerate(rows):
        y = r * (cell + 8)
        d.text((6, y + cell // 2 - 6), key[:24], fill=(230, 230, 230))
        pics = [gal.plain[key][0]] + [gal.renders[key][int(i)] for i in
                                      np.linspace(0, len(gal.renders[key]) - 1, per_row)]
        for c, im in enumerate(pics):
            t = im.convert("RGB").copy()
            t.thumbnail((cell - 4, cell - 4))
            sheet.paste(t, (160 + c * cell + (cell - t.width) // 2, y + (cell - t.height) // 2))
    return sheet


def build_artefacts(entry: Entry, out_dir: Path, settings, brands: list[str] | None = None) -> dict:
    """Write kit_colours.json, gallery/<brand>/<n>.jpg, review.jpg and summary.json
    into `out_dir` for one club pack version; returns the summary."""
    out_dir.mkdir(parents=True, exist_ok=True)
    brands = sorted(brands if brands is not None else entry.pack.brands)
    gal = club_galleries(entry, brands, settings)
    (out_dir / "kit_colours.json").write_text(json.dumps(kit_signature(entry), indent=1))
    for key, ims in gal.renders.items():
        d = out_dir / "gallery" / key
        d.mkdir(parents=True, exist_ok=True)
        for n, im in enumerate(ims):
            im.convert("RGB").save(d / f"{n:04d}.jpg", quality=92)
    review_sheet(gal).save(out_dir / "review.jpg", quality=88)
    summary = {
        "club": entry.pack.club, "validFrom": entry.pack.valid_from.isoformat(),
        "builtAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "backgrounds": [list(c) for c in gal.colours],
        "renders": {k: len(v) for k, v in sorted(gal.renders.items())},
        "noArtwork": gal.no_artwork, "skippedFiles": gal.skipped_files,
        "settings": {"sizesPx": settings.generic_gallery_sizes_px,
                     "perSize": settings.generic_gallery_per_size,
                     "mono": settings.generic_gallery_mono,
                     "motion": settings.generic_gallery_motion,
                     "cast": settings.generic_gallery_cast,
                     "minVisible": settings.generic_gallery_min_visible,
                     "monoMaxSolidity": settings.generic_gallery_mono_max_solidity},
    }
    # summary.json marks the build complete: write it last, atomically
    tmp = out_dir / "summary.json.tmp"
    tmp.write_text(json.dumps(summary, indent=1))
    tmp.replace(out_dir / "summary.json")
    log.info("artefacts %s@%s: %d brands, %d renders", summary["club"], summary["validFrom"],
             len(gal.renders), sum(summary["renders"].values()))
    return summary
