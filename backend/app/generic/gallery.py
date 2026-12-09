"""Reference gallery for the day-0 logo matcher (design/10 §3.4 "B0", plan Phase 0).

Mechanism: a broadcast crop of a kit logo is small (tens of pixels on its short
side), blurred by motion and focus, JPEG-compressed, skewed by the shirt and
sitting on the kit's colour. A clean logo file is none of these, so an image
embedding puts the file and the crop of the SAME brand far apart, and the
gap grows as the crop shrinks. Instead of comparing crops with the files, we
render every file the way the camera sees it ("broadcastise") and compare crops
with those renders. Only the club's files and kit pictures are needed: no video.

Pure image functions (PIL + numpy); the embedder lives in matcher_b0.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

# A file without alpha whose 1-px border is this uniform (max channel std, 0-255)
# is treated as a logo on a plain background, and the background is keyed out.
_BORDER_STD_MAX = 12.0


def load_logo(path: Path) -> Image.Image:
    """Logo file -> RGBA cropped to its visible pixels.

    JPEGs (no alpha) on a plain background get that background keyed out, so
    the renders can put the logo on kit colours like a PNG.
    """
    with Image.open(path) as im:
        im.load()
        rgba = im.convert("RGBA") if im.mode in ("RGBA", "LA", "P") else None
        if rgba is None:
            rgba = _key_out_border(im.convert("RGB"))
    box = rgba.getchannel("A").getbbox()
    return rgba.crop(box) if box else rgba


def _key_out_border(rgb: Image.Image) -> Image.Image:
    a = np.asarray(rgb, dtype=np.float32)
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    out = np.dstack([a, np.full(a.shape[:2], 255.0)])
    if border.std(axis=0).max() <= _BORDER_STD_MAX:
        bg = np.median(border, axis=0)
        dist = np.abs(a - bg).max(axis=2)
        out[..., 3] = np.clip((dist - 10.0) * 255.0 / 40.0, 0, 255)   # soft edge 10..50
    return Image.fromarray(out.astype(np.uint8), "RGBA")


def _sheet_background(a: np.ndarray, k: int = 3, tol: float = 40.0) -> np.ndarray:
    """Mask of pixels that look like the picture's own background: close to one
    of the dominant colours of its border (kit pictures are product shots on a
    backdrop, and the backdrop is often most of the image)."""
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]]).astype(np.float32)
    centres = border[np.linspace(0, len(border) - 1, k).astype(int)]
    for _ in range(10):
        lab = np.argmin(((border[:, None] - centres[None]) ** 2).sum(-1), axis=1)
        centres = np.stack([border[lab == j].mean(0) if (lab == j).any() else centres[j]
                            for j in range(k)])
    d = np.min(np.abs(a[..., None, :] - centres[None, None]).max(-1), axis=-1)
    return d < tol


def kit_colours(images: list[Path], k: int = 8, min_share: float = 0.03,
                seed: int = 0) -> list[tuple[int, int, int]]:
    """Dominant colours of the KIT in the kit pictures, always with white and
    black added: shirt, trim and the two extremes logos sit on.

    The picture's backdrop is removed first (`_sheet_background`); otherwise a
    dark product-sheet background outweighs the trim colours and k-means returns
    greys. `min_share` is a share of kit pixels, not of the picture."""
    rng = np.random.default_rng(seed)
    px = []
    for p in images:
        with Image.open(p) as im:
            a = np.asarray(im.convert("RGB").reduce(4), dtype=np.float32)
        fg = a[~_sheet_background(a)]
        if len(fg):
            px.append(fg[rng.choice(len(fg), size=min(len(fg), 20000), replace=False)])
    x = np.concatenate(px) if px else np.zeros((0, 3), np.float32)
    colours: list[tuple[int, int, int]] = [(255, 255, 255), (0, 0, 0)]
    if len(x) >= k:
        # farthest-first seeds: every clearly distinct kit colour gets its own centre
        centres = [x[rng.integers(len(x))]]
        dmin = np.abs(x - centres[0]).max(1)
        for _ in range(k - 1):
            centres.append(x[int(dmin.argmax())])
            dmin = np.minimum(dmin, np.abs(x - centres[-1]).max(1))
        centres = np.stack(centres)
        for _ in range(15):
            lab = np.argmin(((x[:, None] - centres[None]) ** 2).sum(-1), axis=1)
            centres = np.stack([x[lab == j].mean(0) if (lab == j).any() else centres[j]
                                for j in range(k)])
        share = np.bincount(lab, minlength=k) / len(x)
        for c, s in sorted(zip(centres, share), key=lambda cs: -cs[1]):
            if s >= min_share and all(np.abs(c - np.array(o)).max() > 40 for o in colours):
                colours.append(tuple(int(v) for v in c))
    return colours


def _colour_cast(im: Image.Image, rng: np.random.Generator, strength: float) -> Image.Image:
    """Broadcast white balance and lighting: random warm/cool per-channel gains
    (up to `strength`) and an exposure gain. A white shirt under warm floodlights
    reads cream or gold on air."""
    if strength <= 0:
        return im
    t = rng.uniform(-strength, strength)                    # >0 warm, <0 cool
    gains = np.array([1 + t, 1 + t / 3, 1 - t]) * rng.uniform(1 - strength, 1 + strength / 2)
    a = np.asarray(im, dtype=np.float32) * gains
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def mono_variants(logo: Image.Image) -> list[Image.Image]:
    """The logo's shape in single inks: white, black and its own dominant colour.

    Mechanism: a kit prints the variant that contrasts with the shirt (white Aon
    on a black kit, a dark word mark on a white patch), and clubs often supply
    only one colour version. Recolouring the alpha mask covers the missing ones
    from the shape alone."""
    a = np.asarray(logo, dtype=np.float32)
    mask = a[..., 3] > 128
    inks = [(255, 255, 255), (0, 0, 0)]
    if mask.any():
        dom = tuple(int(v) for v in np.median(a[..., :3][mask], axis=0))
        if all(max(abs(d - i) for d, i in zip(dom, ink)) > 60 for ink in inks):
            inks.append(dom)
    out = []
    for ink in inks:
        rgb = np.empty_like(a)
        rgb[..., :3] = ink
        rgb[..., 3] = a[..., 3]
        out.append(Image.fromarray(rgb.astype(np.uint8), "RGBA"))
    return out


def contrast(ink: tuple[int, int, int], bg: tuple[int, int, int]) -> float:
    return max(abs(i - b) for i, b in zip(ink, bg))


def _motion_blur(im: Image.Image, rng: np.random.Generator, max_frac: float) -> Image.Image:
    """Directional blur of random angle, length up to max_frac of the short side:
    what a camera pan does to a close-up."""
    import cv2

    length = int(rng.uniform(0, max_frac) * min(im.size))
    if length < 3:
        return im
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D(((length - 1) / 2, (length - 1) / 2), float(rng.uniform(0, 180)), 1.0)
    k = cv2.warpAffine(k, rot, (length, length))
    k /= max(k.sum(), 1e-6)
    return Image.fromarray(cv2.filter2D(np.asarray(im), -1, k))


def render(logo: Image.Image, bg: tuple[int, int, int], short_px: int,
           rng: np.random.Generator, pad: float = 0.1, motion: float = 0.0,
           cast: float = 0.0) -> Image.Image:
    """One broadcast-like view: logo on `bg` with `pad` margin (as crops are cut),
    mild perspective, optional motion blur (length up to `motion` x short side),
    optional colour cast (`_colour_cast`),
    downscaled so the logo's short side is `short_px`, blur, JPEG. Returned at
    that small size; the embedder resizes like it does crops."""
    # work at 4x the target size: blur/perspective/JPEG happen after a downscale
    # anyway, and full-size artwork (often > 3000 px) makes rendering slow
    f = 4 * short_px / min(logo.size)
    if f < 1:
        logo = logo.resize((max(1, round(logo.width * f)), max(1, round(logo.height * f))),
                           Image.Resampling.LANCZOS)
    w, h = logo.size
    m = int(round(pad * max(w, h)))
    canvas = Image.new("RGB", (w + 2 * m, h + 2 * m), bg)
    canvas.paste(logo, (m, m), logo)
    canvas = _perspective(canvas, rng, strength=0.08)
    if motion > 0:
        canvas = _motion_blur(canvas, rng, motion)
    canvas = _colour_cast(canvas, rng, cast)
    scale = short_px / max(1, min(w, h))
    size = (max(4, round(canvas.width * scale)), max(4, round(canvas.height * scale)))
    small = canvas.resize(size, Image.Resampling.BOX)
    radius = float(rng.uniform(0.0, 0.8))
    if radius > 0.2:
        small = small.filter(ImageFilter.GaussianBlur(radius))
    return _jpeg(small, int(rng.integers(35, 80)))


def _perspective(im: Image.Image, rng: np.random.Generator, strength: float) -> Image.Image:
    w, h = im.size
    d = lambda n: rng.uniform(-strength, strength) * n  # noqa: E731
    quad = (d(w), d(h), d(w), h + d(h), w + d(w), h + d(h), w + d(w), d(h))
    fill = im.getpixel((0, 0))
    return im.transform((w, h), Image.Transform.QUAD, quad, Image.Resampling.BILINEAR,
                        fillcolor=fill)


def _jpeg(im: Image.Image, quality: int) -> Image.Image:
    import io

    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    with Image.open(buf) as out:
        return out.convert("RGB")


def broadcastise(logo: Image.Image, backgrounds: list[tuple[int, int, int]],
                 sizes_px: list[int], per_size: int, seed: int = 0,
                 mono: bool = False, motion: float = 0.0, cast: float = 0.0,
                 min_contrast: float = 60.0) -> list[Image.Image]:
    """Renders of one logo file: every background x size x per_size view; with
    `mono`, also its single-ink variants on every background they contrast with
    (`min_contrast`, max channel difference); `motion`, `cast` as in render()."""
    rng = np.random.default_rng(seed)
    out = [render(logo, bg, s, rng, motion=motion, cast=cast) for bg in backgrounds for s in sizes_px
           for _ in range(per_size)]
    if mono:
        for v in mono_variants(logo):
            ink = tuple(int(c) for c in np.asarray(v)[..., :3].reshape(-1, 3)[0])
            out += [render(v, bg, s, rng, motion=motion, cast=cast) for bg in backgrounds
                    if contrast(ink, bg) >= min_contrast for s in sizes_px]
    return out


def plain(logo: Image.Image, backgrounds: list[tuple[int, int, int]]) -> list[Image.Image]:
    """The file itself on each background, full resolution (the 'no broadcastise' control)."""
    out = []
    for bg in backgrounds:
        canvas = Image.new("RGB", logo.size, bg)
        canvas.paste(logo, (0, 0), logo)
        out.append(canvas)
    return out
