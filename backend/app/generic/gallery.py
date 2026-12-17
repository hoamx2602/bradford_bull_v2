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

# A file without alpha whose 1-px border is mostly one colour is treated as a
# logo on a plain background, and that colour is keyed out.
_BORDER_TOL = 20.0            # a border pixel this close to the median is background
_BORDER_BG_SHARE = 0.7        # keyed when this share of the border is background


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
    bg = np.median(border, axis=0)
    # A share, not a spread: artwork trimmed to the mark has mark pixels on the
    # border, and the plate then stayed on the print (acs, bartercard JPEGs).
    if (np.abs(border - bg).max(axis=1) <= _BORDER_TOL).mean() >= _BORDER_BG_SHARE:
        dist = np.abs(a - bg).max(axis=2)
        out[..., 3] = np.clip((dist - 10.0) * 255.0 / 40.0, 0, 255)   # soft edge 10..50
    return Image.fromarray(out.astype(np.uint8), "RGBA")


def sheet_background(a: np.ndarray, k: int = 3, tol: float = 40.0) -> np.ndarray:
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

    The picture's backdrop is removed first (`sheet_background`); otherwise a
    dark product-sheet background outweighs the trim colours and k-means returns
    greys. `min_share` is a share of kit pixels, not of the picture."""
    rng = np.random.default_rng(seed)
    px = []
    for p in images:
        with Image.open(p) as im:
            a = np.asarray(im.convert("RGB").reduce(4), dtype=np.float32)
        fg = a[~sheet_background(a)]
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


def plate_colour(logo: Image.Image, min_area: float = 0.5, tol: float = 60.0,
                 min_outline_solidity: float = 0.9,
                 min_ink: float = 0.02) -> tuple[int, int, int] | None:
    """The colour of a solid plate the artwork sits on (a badge, patch or box,
    possibly rotated), or None. A plate is all three:
    - one colour covering at least `min_area` of the image;
    - a filled outline: the logo's opaque silhouette nearly fills its convex
      hull (`min_outline_solidity`), as a box or disc does and lettering on a
      transparent background does not, however bold;
    - something else on it: at least `min_ink` of the opaque pixels are not
      plate-coloured (otherwise the "plate" is the mark itself, in one ink)."""
    a = np.asarray(logo, dtype=np.float32)
    opaque = a[..., 3] > 128
    if not opaque.any() or solidity(opaque) < min_outline_solidity:
        return None
    px = a[..., :3][opaque]
    q = (px // 32).astype(np.int32)
    keys, counts = np.unique(q[:, 0] * 64 + q[:, 1] * 8 + q[:, 2], return_counts=True)
    k = keys[counts.argmax()]
    centre = px[(q[:, 0] * 64 + q[:, 1] * 8 + q[:, 2]) == k].mean(axis=0)
    near = np.abs(px - centre).max(axis=1) < tol
    if near.sum() < min_area * opaque.size or (~near).mean() < min_ink:
        return None
    return tuple(int(v) for v in px[near].mean(axis=0))  # type: ignore[return-value]


def ink_mask(logo: Image.Image, min_contrast: float = 60.0) -> np.ndarray:
    """Pixels that carry the mark: opaque, and when the artwork has a plate, also
    different from the plate colour (the plate itself is not ink)."""
    a = np.asarray(logo, dtype=np.float32)
    mask = a[..., 3] > 128
    plate = plate_colour(logo)
    if plate is not None:
        mask &= np.abs(a[..., :3] - np.array(plate)).max(axis=2) >= min_contrast
    return mask


def strip_plate(logo: Image.Image, min_ink: float = 0.02, max_ink: float = 0.9) -> Image.Image | None:
    """The mark without the plate it sits on (plate pixels made transparent,
    the mark keeps its own colours), or None when the artwork has no plate or
    the mark cannot be separated from it. Sponsors supply boxed artwork for
    screens and print; a shirt usually carries the mark in ink on the fabric."""
    if plate_colour(logo) is None:
        return None
    a = np.asarray(logo).copy()
    opaque = a[..., 3] > 128
    mask = ink_mask(logo)
    if not min_ink <= mask.sum() / max(1, opaque.sum()) <= max_ink:
        return None
    a[..., 3] = np.where(mask, a[..., 3], 0)
    return Image.fromarray(a, "RGBA")


def visible_share(logo: Image.Image, bg: tuple[int, int, int], min_contrast: float = 60.0) -> float:
    """Share of the logo's opaque pixels that stand out from `bg`."""
    a = np.asarray(logo, dtype=np.float32)
    opaque = a[..., 3] > 128
    if not opaque.any():
        return 0.0
    stand = np.abs(a[..., :3] - np.array(bg)).max(axis=2) >= min_contrast
    return float((stand & opaque).sum() / opaque.sum())


def solidity(mask: np.ndarray) -> float:
    """Area of `mask` over the area of its convex hull: ~1 for a filled box,
    disc or badge silhouette, well below 1 for lettering."""
    import cv2

    ys, xs = np.nonzero(mask)
    if len(xs) < 3:
        return 1.0
    hull = cv2.convexHull(np.stack([xs, ys], 1).astype(np.int32))
    area = cv2.contourArea(hull)
    return float(min(1.0, mask.sum() / area)) if area > 0 else 1.0


def is_blob(mask: np.ndarray, max_solidity: float = 0.7, main_share: float = 0.9,
            max_hole: float = 0.03) -> bool:
    """True when `mask` in one ink would be a featureless blob: one piece
    (`main_share` of the ink in the largest connected component), no real
    hole (the largest enclosed gap < `max_hole` of the filled area) and nearly
    convex (solidity > `max_solidity`). Lettering escapes by having several
    pieces (bold "IBM") or a counter (the smallest, Arial Black "A", is 6 % of
    the letter); a badge silhouette has neither, only speckle (Paints &
    Lacquers: largest gap 1.3 %). design/14 §5.6."""
    import cv2

    m = mask.astype(np.uint8)
    if not m.any() or solidity(mask) <= max_solidity:
        return False
    _, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if stats[1:, cv2.CC_STAT_AREA].max() < main_share * m.sum():
        return False
    bg = np.pad(1 - m, 1, constant_values=1)             # background, padded so it is connected
    _, flood, _, _ = cv2.floodFill(bg.copy(), None, (0, 0), 2)
    holes = (flood[1:-1, 1:-1] == 1).astype(np.uint8)
    if not holes.any():
        return True
    _, _, hstats, _ = cv2.connectedComponentsWithStats(holes, connectivity=4)
    return hstats[1:, cv2.CC_STAT_AREA].max() < max_hole * (m.sum() + holes.sum())


def mono_variants(logo: Image.Image, min_ink: float = 0.02, max_ink: float = 0.9,
                  max_solidity: float = 0.7) -> list[Image.Image]:
    """The logo's mark in single inks: white, black and its own dominant ink colour.

    Mechanism: a kit prints the variant that contrasts with the shirt (white Aon
    on a black kit, a dark word mark on a white patch), and clubs often supply
    only one colour version. Recolouring the mark covers the missing ones from
    its shape alone. The mark is `ink_mask`, not the alpha channel: artwork on an
    opaque plate would otherwise recolour into a flat rectangle, a blank
    reference that resembles every crop. No variants when the mark cannot be
    separated from a plate (less than `min_ink` or more than `max_ink` of the
    opaque area), or when the mark in one ink is a featureless blob (`is_blob`:
    one piece, no holes, solidity > `max_solidity`), as a badge silhouette is.
    0.7 was read off the 20 Bradford logo files (design/14 §5.6): lettering
    0.14-0.56, silhouettes 0.78-1.0; the piece and hole tests keep bold
    lettering above 0.7 (Arial Black letters reach 0.87)."""
    a = np.asarray(logo, dtype=np.float32)
    opaque = a[..., 3] > 128
    mask = ink_mask(logo)
    share = mask.sum() / max(1, opaque.sum())
    if not mask.any() or (plate_colour(logo) is not None and not min_ink <= share <= max_ink):
        return []
    if is_blob(mask, max_solidity):        # a silhouette in one ink is a featureless blob
        return []
    inks = [(255, 255, 255), (0, 0, 0)]
    dom = tuple(int(v) for v in np.median(a[..., :3][mask], axis=0))
    if all(max(abs(d - i) for d, i in zip(dom, ink)) > 60 for ink in inks):
        inks.append(dom)
    out = []
    for ink in inks:
        rgb = np.zeros_like(a)
        rgb[..., :3] = ink
        rgb[..., 3] = np.where(mask, a[..., 3], 0)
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
    return camera(canvas, short_px / max(1, min(w, h)), rng, motion=motion, cast=cast)


def camera(canvas: Image.Image, scale: float, rng: np.random.Generator,
           motion: float = 0.0, cast: float = 0.0, perspective: float = 0.08,
           soften: float = 1.0) -> Image.Image:
    """What the broadcast chain does to a crop-sized `canvas`: mild perspective,
    optional motion blur and colour cast, downscale by `scale` (box filter, as a
    sensor integrates), a little focus blur and JPEG. With `soften` < 1 the
    result only holds the detail of that share of its pixels, as upscaled and
    compressed video does."""
    canvas = _perspective(canvas, rng, strength=perspective)
    if motion > 0:
        canvas = _motion_blur(canvas, rng, motion)
    canvas = _colour_cast(canvas, rng, cast)
    size = (max(4, round(canvas.width * scale)), max(4, round(canvas.height * scale)))
    if soften < 1.0:
        coarse = (max(2, round(size[0] * soften)), max(2, round(size[1] * soften)))
        small = canvas.resize(coarse, Image.Resampling.BOX).resize(size, Image.Resampling.BICUBIC)
    else:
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
                 min_contrast: float = 60.0, min_visible: float = 0.05,
                 max_solidity: float = 0.7) -> list[Image.Image]:
    """Renders of one logo file: every background it is visible on
    (`visible_share` >= `min_visible`) x size x per_size view; with
    `mono`, also its single-ink variants on every background they contrast with
    (`min_contrast`, max channel difference) and that are not solid blobs
    (`max_solidity`, see mono_variants); `motion`, `cast` as in render()."""
    rng = np.random.default_rng(seed)
    # a logo that hardly stands out from a background renders as a blank patch,
    # which matches every pale/dark crop: skip that background for this file
    visible = [bg for bg in backgrounds if visible_share(logo, bg, min_contrast) >= min_visible]
    out = [render(logo, bg, s, rng, motion=motion, cast=cast) for bg in visible for s in sizes_px
           for _ in range(per_size)]
    if mono:
        for v in mono_variants(logo, max_solidity=max_solidity):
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
