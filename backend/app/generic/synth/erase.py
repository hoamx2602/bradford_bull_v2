"""Synthetic step 2 (design/16 §2): the real prints on a player's shirt, found
and erased locally, so the drawn ones are the only labelled logos.

Mechanism (review 06): repainting the whole torso left a flat panel a weak
classifier tells from real shirt edges (AUC 0.81), and every drawn logo sat on
it, so a detector could learn "logo needs a panel". Here the shirt stays as it
is (fabric, stripes, folds) and only its prints are removed:

- `fabric_mask`: pixels of the shirt's base colour under some lighting (same
  colour direction, 0.4-1.6 x its brightness);
- `print_components`: the rest of the torso split into connected pieces;
  pieces spanning most of the torso width are stripes or trim and stay, the
  others (logos, numbers, crest) are prints;
- `erase`: prints inpainted from the fabric around them, with the fabric's
  fine texture added back and a feathered edge;
- `sharpness`: how sharp a real print is, measured before it is erased, so a
  drawn print can be blurred to match it (same player, same frame);
- `fake_erase`: the same inpainting where nothing will be drawn, so an erase
  mark does not signal a logo either way.
"""
from __future__ import annotations

import numpy as np


def dominant_colour(frame: np.ndarray, region: np.ndarray) -> tuple[int, int, int]:
    """Largest of three colour clusters in `region` (the shirt's base colour,
    not its prints or stripes)."""
    import cv2

    px = frame[region].astype(np.float32)
    px = px[:: max(1, len(px) // 4000)]
    if len(px) < 3:
        return tuple(int(c) for c in (px.mean(0) if len(px) else (128, 128, 128)))
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, lab, centres = cv2.kmeans(px, 3, None, crit, 2, cv2.KMEANS_PP_CENTERS)
    return tuple(int(c) for c in centres[np.bincount(lab.ravel(), minlength=3).argmax()])


def fabric_mask(frame: np.ndarray, region: np.ndarray, base: tuple[int, int, int],
                light: np.ndarray | None = None, min_cos: float = 0.97, tol: float = 0.2) -> np.ndarray:
    """Pixels of `region` that are the base colour under some lighting: same
    colour direction, brightness 0.4-1.6 x the base or, given the shirt's
    `light`, within `tol` of what that light predicts (so the grey edges of a
    dark print on a white shirt are not taken for shaded fabric)."""
    px = frame.astype(np.float32) + 1.0
    b = np.asarray(base, np.float32) + 1.0
    norm = np.linalg.norm(px, axis=2)
    cos = (px @ b) / (norm * np.linalg.norm(b))
    gain = norm / np.linalg.norm(b)
    lit = (gain > 0.4) & (gain < 1.6) if light is None else np.abs(gain / light - 1.0) < tol
    return region & (cos > min_cos) & lit


def colour_distance(a: tuple[int, int, int], b: tuple[int, int, int]) -> float:
    """CIELAB distance (OpenCV 8-bit Lab, roughly Delta E 1976)."""
    import cv2

    lab = cv2.cvtColor(np.uint8([[a, b]]), cv2.COLOR_RGB2LAB).astype(np.float32)[0]
    lab[:, 0] *= 100 / 255
    return float(np.linalg.norm(lab[0] - lab[1]))


def skin_pixels(frame: np.ndarray, skin: tuple[int, int, int], base: tuple[int, int, int],
                max_dist: float) -> np.ndarray:
    """Pixels nearer (CIELAB) to the wearer's `skin` than to the shirt's `base`
    and within `max_dist` of the skin: a hand or forearm in front of the shirt."""
    import cv2

    lab = cv2.cvtColor(np.ascontiguousarray(frame), cv2.COLOR_RGB2LAB).astype(np.float32)
    refs = cv2.cvtColor(np.uint8([[skin, base]]), cv2.COLOR_RGB2LAB).astype(np.float32)[0]
    lab[..., 0] *= 100 / 255
    refs[:, 0] *= 100 / 255
    d_skin = np.linalg.norm(lab - refs[0], axis=2)
    d_base = np.linalg.norm(lab - refs[1], axis=2)
    return (d_skin < d_base) & (d_skin < max_dist)


def is_skin(colour: tuple[int, int, int]) -> bool:
    """A colour in the usual skin range (YCrCb). Amber, gold, cream and brown
    kits fall inside it too, so this is only the fallback when the wearer's
    own skin cannot be seen (`bare_torso`)."""
    import cv2

    y, cr, cb = cv2.cvtColor(np.uint8([[colour]]), cv2.COLOR_RGB2YCrCb)[0, 0]
    return 135 <= cr <= 175 and 85 <= cb <= 130 and y > 50


def bare_torso(base: tuple[int, int, int], skin: tuple[int, int, int] | None, max_dist: float) -> bool:
    """The torso colour is the wearer's own skin (a bare or mis-segmented body,
    not a shirt): judged against his own skin (face or forearms) when seen, so
    a skin-toned kit on a player of another skin tone is still a shirt."""
    if skin is None:
        return is_skin(base)
    return colour_distance(base, skin) < max_dist


def shirt_light(frame: np.ndarray, fabric: np.ndarray, window_px: int, floor: float = 20.0) -> np.ndarray:
    """Relative luminance of the fabric at the scale of `window_px`, prints and
    stripes left out (normalised convolution over `fabric` pixels), divided by
    the fabric's median."""
    import cv2

    lum = frame.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    med = float(np.median(lum[fabric])) if fabric.any() else 128.0
    sigma = max(1.0, window_px / 2.0)
    w = fabric.astype(np.float32)
    num = cv2.GaussianBlur(lum * w, (0, 0), sigma)
    den = cv2.GaussianBlur(w, (0, 0), sigma)
    coarse = np.where(den > 1e-3, num / np.maximum(den, 1e-3), med)
    return np.clip((coarse + floor) / (med + floor), 0.4, 1.6)


def edge_to_edge(m: np.ndarray, region: np.ndarray, end_share: float = 0.12) -> bool:
    """Whether piece `m` runs across the shirt as seen: both ends of it (along
    its main axis, the last `end_share` of its length) touch the edge of
    `region` (the shirt's outline, an arm or a player in front). Stripes,
    hoops and chevrons end only where the visible shirt ends; a print, however
    wide and however its letters run together, has fabric around it."""
    import cv2

    ys, xs = np.nonzero(m)
    if len(xs) < 5:
        return False
    pts = np.c_[xs, ys].astype(np.float32)
    c = pts.mean(0)
    _, vec = np.linalg.eigh(np.cov((pts - c).T))
    t = (pts - c) @ vec[:, -1]
    lo, hi = t.min(), t.max()
    outside = cv2.dilate((~region).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    for end in (t <= lo + end_share * (hi - lo), t >= hi - end_share * (hi - lo)):
        if not outside[ys[end], xs[end]].any():
            return False
    return True


def print_components(region: np.ndarray, fabric: np.ndarray, uv_of: np.ndarray,
                     min_span: float, thick_px: int, gap_px: int = 3, min_px: int = 6) -> list[np.ndarray]:
    """Masks of the prints in `region` (not fabric). Stripes, hoops, pinstripes
    and trim run across the visible shirt (`edge_to_edge`) and reach
    `min_span` of the torso along u or v (`uv_of`: (H, W, 2) torso coordinates
    of every pixel): kept. Everything else is print. A stripe cut by an arm
    still ends at the arm; a wide wordmark whose letters run together still
    has fabric at both ends. Thick bands are tested apart from the thin strokes
    on them (an opening `thick_px` wide splits them), so a word printed on a
    trim band is still found, and thin strokes lining a stripe's edge stay
    with the stripe.

    Returned per print, not per stroke: strokes closer than `gap_px` are one
    print, and its whole filled outline is returned (minus stripes and pixels
    outside `region`). Erasing only the non-fabric pixels leaves a legible
    ghost: the soft edges and light strokes of a print pass as shaded fabric,
    and the inpainting then copies them back in (review 07: an old detector
    still fired on 78 % of such erased logos)."""
    import cv2

    def long(m: np.ndarray) -> bool:
        uv = uv_of[m]
        return bool((uv.max(0) - uv.min(0) >= min_span).any()) and edge_to_edge(m, region)

    cand = (region & ~fabric).astype(np.uint8)
    k = max(3, thick_px | 1)
    thick = cv2.morphologyEx(cand, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    stripes = np.zeros(region.shape, bool)
    prints = np.zeros(region.shape, bool)
    n, lab = cv2.connectedComponents(thick, connectivity=8)
    for i in range(1, n):
        m = lab == i
        if long(m):
            stripes |= m
        else:
            prints |= m
    near_stripe = cv2.dilate(stripes.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    thin = cand.astype(bool) & ~thick.astype(bool) & ~near_stripe
    n, lab = cv2.connectedComponents(thin.astype(np.uint8), connectivity=8)
    for i in range(1, n):
        m = lab == i
        if long(m):
            stripes |= m
        else:
            prints |= m
    g = max(1, gap_px) | 1
    closed = cv2.morphologyEx(prints.astype(np.uint8), cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (g, g)))
    pad = np.pad(1 - closed, 1, constant_values=1)                 # fill the holes (counters, gaps)
    _, flood, _, _ = cv2.floodFill(pad.copy(), None, (0, 0), 2)
    filled = (closed | (flood[1:-1, 1:-1] == 1)).astype(np.uint8)
    keep = region & ~stripes
    n, lab, stats, _ = cv2.connectedComponentsWithStats(filled, connectivity=8)
    out = []
    for i in range(1, n):
        if (lab == i)[prints].sum() < min_px:
            continue
        m = (lab == i) & keep
        if m.any():
            out.append(m)
    return out


def sharpness(frame: np.ndarray, mask: np.ndarray, pad: int = 2) -> float | None:
    """Mean |Laplacian| / grey std over the box of `mask` (native scale), after
    a 3x3 median: how crisp a print is where it stands. None for pieces too
    small to measure. The median removes pixel grain but keeps edges: grain
    raises the Laplacian, so a print measured on grainier fabric than the
    real one (an erased, re-grained patch) would read sharper and be given
    more blur (review 08: 1.5-3.4 px chosen instead of 1.1)."""
    import cv2

    ys, xs = np.nonzero(mask)
    if len(xs) < 12:
        return None
    y0, y1 = max(0, ys.min() - pad), ys.max() + pad + 1
    x0, x1 = max(0, xs.min() - pad), xs.max() + pad + 1
    g = cv2.medianBlur(cv2.cvtColor(np.ascontiguousarray(frame[y0:y1, x0:x1]), cv2.COLOR_RGB2GRAY), 3)
    g = g.astype(np.float32)
    if min(g.shape) < 4 or g.std() < 1.0:
        return None
    return float(np.abs(cv2.Laplacian(g, cv2.CV_32F)).mean() / g.std())


def _texture_offset(hole: np.ndarray, src: np.ndarray, rng: np.random.Generator,
                    tries: int = 60, min_cover: float = 0.97) -> tuple[int, int] | None:
    """A shift (dy, dx) that lands every hole pixel on `src` (clean fabric of
    the same shirt, away from the hole), or None."""
    ys, xs = np.nonzero(hole)
    H, W = hole.shape
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    if y1 - y0 >= H or x1 - x0 >= W:
        return None
    for _ in range(tries):
        dy = int(rng.integers(-y0, H - y1))
        dx = int(rng.integers(-x0, W - x1))
        if abs(dy) <= y1 - y0 and abs(dx) <= x1 - x0:
            continue                                     # overlaps the hole itself
        if src[ys + dy, xs + dx].mean() >= min_cover:
            return dy, dx
    return None


def erase(frame: np.ndarray, mask: np.ndarray, fabric: np.ndarray, rng: np.random.Generator,
          grow_px: int = 2, feather_px: float = 1.0, texture_sigma: float = 0.0) -> None:
    """Inpaint `mask` (grown by `grow_px`) from the surrounding shirt, add back
    its texture and feather the edge (in place).

    With `texture_sigma` > 0 the texture is the shirt's own: the detail finer
    than a Gaussian of that sigma (weave, small folds, grain) is copied from a
    clean piece of the same fabric onto the inpainted hole's smooth base.
    Inpainting replaced it with smooth fill plus synthetic grain, and a
    detector read the flat patch: the original logo's strokes over erased
    fabric fired 24/48 at conf 0.5 against 35/48 over the real fabric
    (review 13). Without a clean piece large enough, synthetic grain."""
    import cv2

    if not mask.any():
        return
    k = 2 * grow_px + 1
    hole = cv2.dilate(mask.astype(np.uint8), np.ones((k, k), np.uint8))
    filled = cv2.inpaint(np.ascontiguousarray(frame), hole, 3, cv2.INPAINT_TELEA).astype(np.float32)
    if texture_sigma > 0:
        gap = max(3, round(3 * texture_sigma))
        clean = fabric & ~cv2.dilate(hole, np.ones((2 * gap + 1,) * 2, np.uint8)).astype(bool)
        src = cv2.erode(clean.astype(np.uint8), np.ones((2 * gap + 1,) * 2, np.uint8)).astype(bool)
        off = _texture_offset(hole.astype(bool), src, rng)
        if off is not None:
            f32 = frame.astype(np.float32)
            detail = f32 - cv2.GaussianBlur(f32, (0, 0), texture_sigma)
            ys, xs = np.nonzero(hole)
            base = cv2.GaussianBlur(filled, (0, 0), texture_sigma)
            filled[ys, xs] = base[ys, xs] + detail[ys + off[0], xs + off[1]]
            a = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), feather_px)[..., None]
            frame[:] = np.clip(frame * (1 - a) + filled * a, 0, 255).astype(frame.dtype)
            return
    # the grain level of the fabric right around the hole (review 08: the whole
    # torso, folds and stripe edges included, gave 2x the grain real prints sit
    # in). The ring starts past the high-pass reach (3 sigma) of the hole's edge.
    gap, width = 5, max(4, 2 * grow_px)
    near = cv2.dilate(hole, np.ones((2 * gap + 1, 2 * gap + 1), np.uint8)).astype(bool)
    far = cv2.dilate(hole, np.ones((2 * (gap + width) + 1,) * 2, np.uint8)).astype(bool)
    ring = far & ~near & fabric
    filled += fabric_grain(frame, ring if ring.sum() > 30 else fabric, rng)[..., None]
    a = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), feather_px)[..., None]
    frame[:] = np.clip(frame * (1 - a) + filled * a, 0, 255).astype(frame.dtype)


def _highpass(grey: np.ndarray) -> np.ndarray:
    import cv2

    return grey - cv2.GaussianBlur(grey, (0, 0), 1.5)


def fabric_grain(frame: np.ndarray, fabric: np.ndarray, rng: np.random.Generator,
                 corr_px: float = 0.8) -> np.ndarray:
    """Noise with the fabric's fine grain: white noise softened over `corr_px`
    (footage grain is not per-pixel: optics, scaling and compression
    correlate neighbours), scaled so its high-pass spread equals the fabric's
    (robust: median absolute deviation, so print edges inside `fabric` do not
    inflate it). Inpainting alone leaves the hole too smooth."""
    import cv2

    grey = frame.astype(np.float32).mean(axis=2)
    hf = _highpass(grey)[fabric] if fabric.sum() > 30 else np.zeros(1, np.float32)
    target = 1.4826 * float(np.median(np.abs(hf - np.median(hf))))
    n = cv2.GaussianBlur(rng.normal(0.0, 1.0, grey.shape).astype(np.float32), (0, 0), corr_px)
    got = float(_highpass(n).std())
    return n * (target / got) if got > 1e-6 else n * 0


def fake_erase(frame: np.ndarray, fabric: np.ndarray, size_px: float, rng: np.random.Generator,
               keep_out: np.ndarray, texture_sigma: float = 0.0) -> np.ndarray | None:
    """An ellipse of fabric about `size_px` across, away from `keep_out`,
    erased as if a print had been there. Returns its mask, or None."""
    import cv2

    ok = fabric & ~keep_out
    ys, xs = np.nonzero(ok)
    if len(xs) < 20:
        return None
    i = int(rng.integers(len(xs)))
    m = np.zeros(fabric.shape, np.uint8)
    ax = (max(2, round(size_px / 2)), max(2, round(size_px * float(rng.uniform(0.25, 0.6)) / 2)))
    cv2.ellipse(m, (int(xs[i]), int(ys[i])), ax, float(rng.uniform(0, 180)), 0, 360, 1, -1)
    m = m.astype(bool) & fabric
    if not m.any():
        return None
    erase(frame, m, fabric, rng, texture_sigma=texture_sigma)
    return m
