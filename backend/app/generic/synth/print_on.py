"""Synthetic step 1 (design/15): the fabric one brand's print really sits on.

A kit is rarely one colour: a chest or shoulder print lies across hoops,
chevrons or cuffs, and may carry a keyline so that it still reads there. The
plain windows of `kit_paste.fabric_patches` cannot show that, so the Club Pack
names, per kit and brand (`Kit.print_on`), logo-free windows of a kit picture
or a photo of the real shirt. Pure image functions (numpy, PIL, cv2 lazy).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from app.generic.registry.schema import PrintSurface

# Keyline width as a share of the artwork's short side.
_KEYLINE = 0.04


def windows(base: Path, surface: PrintSurface, rng: np.random.Generator, n: int = 6,
            keep: float = 0.8) -> list[list[Image.Image]]:
    """One group per declared window: `n` random sub-windows of at least `keep`
    of each side, so the colour edges do not sit at the same place every time."""
    out = []
    for w in surface.windows:
        with Image.open(base / w.file) as im:
            x, y, bw, bh = w.box
            full = im.convert("RGB").crop((round(x * im.width), round(y * im.height),
                                           round((x + bw) * im.width), round((y + bh) * im.height)))
        group = []
        for _ in range(n):
            cw = round(full.width * rng.uniform(keep, 1.0))
            ch = round(full.height * rng.uniform(keep, 1.0))
            x0 = int(rng.integers(full.width - cw + 1))
            y0 = int(rng.integers(full.height - ch + 1))
            group.append(full.crop((x0, y0, x0 + cw, y0 + ch)))
        out.append(group)
    return out


def keyline(logo: Image.Image, colour: str) -> Image.Image:
    """`logo` with an outline of `colour` around its mark (the artwork's own
    pixels unchanged, the canvas grown by the outline)."""
    import cv2

    art = logo.convert("RGBA")
    k = max(1, round(_KEYLINE * min(art.size)))
    big = Image.new("RGBA", (art.width + 2 * k, art.height + 2 * k), (0, 0, 0, 0))
    big.paste(art, (k, k))
    alpha = np.asarray(big)[..., 3]
    grown = cv2.dilate(alpha, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
    under = Image.new("RGBA", big.size, colour)
    under.putalpha(Image.fromarray(grown))
    return Image.alpha_composite(under, big)
