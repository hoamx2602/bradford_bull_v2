"""Synthetic step 2 review (design/16 §5.2): synthetic logos next to real
ones at the same pixel scale, for a reviewer (person or agent), and the
label-free numbers behind them.

A sheet of thumbnails scaled to one cell size hides exactly what tells a drawn
print from a printed one: stroke weight, edge hardness, aliasing, blur and
grain at the logo's own pixel size. Every sheet here enlarges native pixels by
one integer zoom (nearest neighbour), pairs synthetic and real crops of the
same brand and about the same size, and captions each crop with its numbers:

- `brand_sheets`: per brand, real crops (closest in size) over synthetic ones;
- `context_sheets`: the logo with its surroundings (shirt, folds, light, edge);
- `erase_sheets`: real prints before and after the erase (ghosts, marks);
- `metrics`: medians per brand, per clip and per size of the realism
  statistics (`realism.crop_stats`, `realism.stroke_stats`) and their
  synthetic/real ratios.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

from app.generic.synth import realism

STATS = ("contrast", "sharpness", "saturation", "weight", "coverage")


@dataclass
class Crop:
    image: np.ndarray                 # RGB, the box with a 10 % pad
    short_px: float                   # short side of the box, native px
    brand: str
    clip: str
    context: np.ndarray | None = None   # RGB, about 3x the box around it


def stats(c: np.ndarray) -> dict[str, float]:
    out = dict(zip(STATS[:3], realism.crop_stats(c)))
    st = realism.stroke_stats(c)
    if st is not None:
        out |= dict(zip(STATS[3:], st))
    return out


def _caption(c: Crop) -> str:
    s = stats(c.image)
    w = f" w{s['weight']:.2f} cov{s['coverage']:.2f}" if "weight" in s else ""
    return f"{c.clip} {c.short_px:.0f}px c{s['contrast']:.2f} sh{s['sharpness']:.2f}{w}"


def _row(d: ImageDraw.ImageDraw, page: Image.Image, y: int, title: str, crops: list[Crop], zoom: int,
         max_px: tuple[int, int], context: bool = False, captions: bool = True) -> int:
    d.text((6, y + 2), title, fill=(255, 210, 110))
    x, tallest = 170, 0
    for c in crops:
        img = c.context if context and c.context is not None else c.image
        img = img[:max_px[1], :max_px[0]]
        t = Image.fromarray(img).resize((img.shape[1] * zoom, img.shape[0] * zoom), Image.NEAREST)
        if x + t.width > page.width:
            break
        page.paste(t, (x, y))
        span = t.width
        if captions:      # two short lines, and the next crop starts after the longer of crop and text
            head, _, tail = _caption(c).partition(" c")
            for k, line in enumerate((head, "c" + tail)):
                d.text((x, y + t.height + 1 + 11 * k), line, fill=(210, 210, 210))
                span = max(span, int(d.textlength(line)))
        x += span + 10
        tallest = max(tallest, t.height)
    return y + tallest + (30 if captions else 8)


def _pages(rows: list, width: int, page_h: int) -> list[Image.Image]:
    """rows: callables (draw, page, y) -> next y; laid out top to bottom."""
    pages, page, y = [], None, 0
    for r in rows:
        if page is None or y > page_h - 260:
            page = Image.new("RGB", (width, page_h), (20, 20, 20))
            pages.append(page)
            y = 6
        y = r(ImageDraw.Draw(page), page, y)
    return pages


def _closest(real: list[Crop], px: float, n: int) -> list[Crop]:
    return sorted(real, key=lambda c: abs(np.log(max(c.short_px, 1) / max(px, 1))))[:n]


def brand_sheets(syn: list[Crop], real: list[Crop], zoom: int = 3, per_row: int = 8,
                 width: int = 1900, page_h: int = 1400) -> list[Image.Image]:
    """Per brand: real crops closest in size to the synthetic median, then the
    synthetic crops, native pixels x `zoom`. Brands without real crops get a
    synthetic row only."""
    by_s, by_r = defaultdict(list), defaultdict(list)
    for c in syn:
        by_s[c.brand].append(c)
    for c in real:
        by_r[c.brand].append(c)
    rows = []
    for b in sorted(by_s):
        s_ = sorted(by_s[b], key=lambda c: c.short_px)
        pick = [s_[int(i)] for i in np.linspace(0, len(s_) - 1, min(per_row, len(s_)))]
        r_ = _closest(by_r.get(b, []), float(np.median([c.short_px for c in s_])), per_row)
        if r_:
            rows.append(lambda d, p, y, b=b, r_=r_: _row(d, p, y, f"{b}  REAL", r_, zoom, (150, 80)))
        rows.append(lambda d, p, y, b=b, pick=pick: _row(d, p, y, f"{b}  SYNTH", pick, zoom, (150, 80)))
    return _pages(rows, width, page_h)


def context_sheets(syn: list[Crop], real: list[Crop], n: int = 24, zoom: int = 2,
                   width: int = 1900, page_h: int = 1400) -> list[Image.Image]:
    """Logos with their surroundings, real and synthetic rows alternating,
    picked across sizes; the logo is in the middle of each tile."""
    def pick(cs: list[Crop]) -> list[Crop]:
        cs = sorted([c for c in cs if c.context is not None], key=lambda c: c.short_px)
        return [cs[int(i)] for i in np.linspace(0, len(cs) - 1, min(n, len(cs)))] if cs else []
    s_, r_ = pick(syn), pick(real)
    rows = []
    for i in range(0, max(len(s_), len(r_)), 6):
        if r_[i:i + 6]:
            rows.append(lambda d, p, y, c=r_[i:i + 6]: _row(d, p, y, "REAL", c, zoom, (150, 120), True))
        if s_[i:i + 6]:
            rows.append(lambda d, p, y, c=s_[i:i + 6]: _row(d, p, y, "SYNTH", c, zoom, (150, 120), True))
    return _pages(rows, width, page_h)


def erase_sheets(pairs: list[tuple[np.ndarray, np.ndarray, str]], n: int = 30, zoom: int = 3,
                 width: int = 1900, page_h: int = 1400) -> list[Image.Image]:
    """Real prints before (top) and after (bottom) the erase, before the
    broadcast chain; pairs: (before, after, clip)."""
    pick = [pairs[int(i)] for i in np.linspace(0, len(pairs) - 1, min(n, len(pairs)))] if pairs else []
    rows = []
    for i in range(0, len(pick), 8):
        grp = pick[i:i + 8]
        before = [Crop(b, min(b.shape[:2]), "", k) for b, _, k in grp]
        after = [Crop(a, min(a.shape[:2]), "", k) for _, a, k in grp]
        rows.append(lambda d, p, y, c=before: _row(d, p, y, "BEFORE erase", c, zoom, (120, 90), captions=False))
        rows.append(lambda d, p, y, c=after: _row(d, p, y, "AFTER erase", c, zoom, (120, 90), captions=False))
    return _pages(rows, width, page_h)


def _medians(cs: list[Crop]) -> dict:
    rows = [stats(c.image) for c in cs]
    out: dict = {"n": len(cs)}
    for k in STATS:
        v = [r[k] for r in rows if k in r]
        if v:
            out[k] = round(float(np.median(v)), 3)
    return out


def _pair(s_: list[Crop], r_: list[Crop]) -> dict:
    a, b = _medians(s_), _medians(r_)
    ratio = {k: round(a[k] / b[k], 2) for k in STATS if k in a and k in b and b[k]}
    return {"synthetic": a, "real": b, "ratio": ratio}


def metrics(syn: list[Crop], real: list[Crop]) -> dict:
    """Medians of the realism statistics, synthetic vs real, per brand, per
    clip and per size bucket, with synthetic/real ratios (1 = alike)."""
    out: dict = {"all": _pair(syn, real), "brand": {}, "clip": {}, "size": {}}
    for b in sorted({c.brand for c in syn}):
        out["brand"][b] = _pair([c for c in syn if c.brand == b], [c for c in real if c.brand == b])
    for k in sorted({c.clip for c in syn}):
        out["clip"][k] = _pair([c for c in syn if c.clip == k], [c for c in real if c.clip == k])
    for lo, hi in realism.BUCKETS:
        key = f"{lo}-{hi if hi < 10_000 else ''}"
        out["size"][key] = _pair([c for c in syn if lo <= c.short_px < hi], [c for c in real if lo <= c.short_px < hi])
    return out
