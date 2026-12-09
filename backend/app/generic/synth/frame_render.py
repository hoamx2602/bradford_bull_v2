"""Synthetic step 2 (design/16): sponsor logos drawn onto the shirts of real
players in real broadcast frames, with the labels a detector trains on.

Mechanism: a detector learns what separates its positives from everything
else in the frame. Prints pasted on a made-up patch carry their own scale,
angle, surroundings and blending, which differ from the frame's. Drawing on
the players of a real frame gives size, viewing angle, motion, occlusion and
surroundings from the footage itself; only the print is synthetic. Per player
with a visible torso (`people.torso`):

1. `reskin`: the shirt between shoulders and hips is repainted in its own
   dominant colour, lit by the luminance of its plain fabric only (pixels of
   other colours, i.e. prints and stripes, are filled from around them), so
   folds and shading stay and prints go. This removes the real
   logos there, which would otherwise be unlabelled positives (design/16 §3,
   review 05 risk 1). Optionally a colour band (hoop or chevron) and a back
   number are drawn back as hard negatives.
2. `layout`: the club pack's brands at their shirt slots for this facing; size
   from the league's slot limit (`max_area_cm2`) against a nominal torso.
3. `print_logo`: the logo, bent and folded (`kit_paste.surface`), mapped onto
   the torso by the shoulder/hip homography, lit like the shirt, drawn only on
   the player's own pixels and never over his arms. Pixels another player
   covers are not his in the seg mask, so occlusion comes for free.
4. Labels (design/16 §3): the box of the visible print; a print less than
   `min_visible` visible or under `min_box_px` becomes an ignore region, as
   do everything on players not repainted (no torso, too small) and the arms,
   shoulders and shorts of repainted ones (real logos left there).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app.generic import gallery as G
from app.generic.registry.schema import ClubPack, Slot
from app.generic.synth import kit_paste as K
from app.generic.synth.people import Person, Torso, arm_mask, torso

# Torso zones (pipeline/bodyzones, viewer-sided) in torso coordinates: u from the
# viewer-left shoulder (0) to the viewer-right one (1), v from the shoulder line
# (0) to the hip line (1). Same spine fractions as bodyzones.build_anchors.
ZONE_UV = {"chest-center": (0.5, 0.42), "chest-l": (0.27, 0.24), "chest-r": (0.73, 0.24),
           "abdomen": (0.5, 0.75), "back-top": (0.5, 0.18), "back-center": (0.5, 0.45),
           "back-lower": (0.5, 0.75)}
COLLAR_V = 0.06              # collar patches sit just under the neckline
NUMBER_V = (0.3, 0.65)       # back number band, between back_upper and back_lower


@dataclass(frozen=True)
class Label:
    box: tuple[float, float, float, float]   # xyxy, frame px
    kind: str                                # "logo" (positive) or "ignore"
    brand: str = ""
    slot: str = ""
    visible: float = 1.0                     # share of the print not hidden


@dataclass(frozen=True)
class SlotPrint:
    brand: str
    slot: str
    art: Image.Image
    uv: tuple[float, float]
    area_cm2: float


def layout(pack: ClubPack, slots: dict[str, Slot], kit: str, facing: str,
           logos: dict[str, list[Image.Image]], rng: np.random.Generator, settings) -> list[SlotPrint]:
    """The club's shirt prints seen from `facing`: one artwork per brand slot,
    centred on its torso zone, `slot_fill` of the slot's area limit."""
    out = []
    lo, hi = settings.generic_synth_slot_fill
    for key, brand in sorted(pack.brands.items()):
        arts = logos.get(key)
        for sid in brand.slots.get(kit, []):
            slot = slots.get(sid)
            if not arts or slot is None or slot.garment != "shirt" or slot.max_area_cm2 is None:
                continue
            zone = next((z for z in slot.anchors.get(facing, []) if z in ZONE_UV), None)
            if zone is None:
                continue
            u, v = ZONE_UV[zone]
            if slot.group == "collar":
                v = COLLAR_V
            out.append(SlotPrint(key, sid, arts[int(rng.integers(len(arts)))], (u, v),
                                 slot.max_area_cm2 * float(rng.uniform(lo, hi))))
    return out


def torso_map(t: Torso) -> np.ndarray:
    """Homography from torso coordinates (unit square) to the frame."""
    import cv2

    unit = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
    return cv2.getPerspectiveTransform(unit, t.quad)


def _uv_to_px(m: np.ndarray, uv: np.ndarray) -> np.ndarray:
    p = np.c_[uv, np.ones(len(uv))] @ m.T
    return (p[:, :2] / p[:, 2:3]).astype(np.float32)


def _poly_mask(shape: tuple[int, int], pts: np.ndarray) -> np.ndarray:
    import cv2

    out = np.zeros(shape, np.uint8)
    cv2.fillPoly(out, [np.round(pts).astype(np.int32)], 1)
    return out.astype(bool)


def dominant_colour(frame: np.ndarray, region: np.ndarray) -> tuple[int, int, int]:
    """Largest of three colour clusters in `region` (the shirt's base colour,
    not its prints or stripes)."""
    import cv2

    px = frame[region].astype(np.float32)
    px = px[:: max(1, len(px) // 4000)]                       # a few thousand samples suffice
    if len(px) < 3:
        return tuple(int(c) for c in (px.mean(0) if len(px) else (128, 128, 128)))
    k = min(3, len(px))
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, lab, centres = cv2.kmeans(px, k, None, crit, 2, cv2.KMEANS_PP_CENTERS)
    return tuple(int(c) for c in centres[np.bincount(lab.ravel(), minlength=k).argmax()])


def shirt_light(frame: np.ndarray, region: np.ndarray, base: tuple[int, int, int], window_px: int,
                floor: float = 20.0) -> np.ndarray:
    """Relative luminance of the shirt fabric, prints left out whatever their
    size: only pixels of the base colour under some lighting (same colour
    direction, brightness 0.4-1.6 x the base) are averaged, with a Gaussian
    `window_px` wide, and the gaps (prints, stripes) are filled from around
    them (normalised convolution). Divided by the fabric's median."""
    import cv2

    px = frame.astype(np.float32)
    b = np.asarray(base, np.float32) + 1.0
    norm = np.linalg.norm(px + 1.0, axis=2)
    cos = ((px + 1.0) @ b) / (norm * np.linalg.norm(b))
    gain = norm / np.linalg.norm(b)
    fabric = region & (cos > 0.97) & (gain > 0.4) & (gain < 1.6)
    if fabric.sum() < 8:
        fabric = region
    lum = px @ np.array([0.299, 0.587, 0.114], np.float32)
    med = float(np.median(lum[fabric]))
    sigma = max(1.0, window_px / 2.0)
    w = fabric.astype(np.float32)
    num = cv2.GaussianBlur(lum * w, (0, 0), sigma)
    den = cv2.GaussianBlur(w, (0, 0), sigma)
    coarse = np.where(den > 1e-3, num / np.maximum(den, 1e-3), med)
    return np.clip((coarse + floor) / (med + floor), 0.4, 1.6)


def reskin(frame: np.ndarray, region: np.ndarray, colour: tuple[int, int, int],
           light: np.ndarray) -> None:
    """Repaint `region` in `colour` under `light` (in place)."""
    frame[region] = np.clip(np.asarray(colour, np.float32) * light[region][:, None], 0, 255)


def draw_band(frame: np.ndarray, m: np.ndarray, region: np.ndarray, colour, light: np.ndarray,
              rng: np.random.Generator) -> None:
    """A hoop or a chevron across the repainted torso (kit designs carry them;
    a detector must not take them for prints)."""
    v0 = float(rng.uniform(0.1, 0.6))
    hw = float(rng.uniform(0.05, 0.12))
    if rng.random() < 0.5:
        uv = np.array([[-0.1, v0], [1.1, v0], [1.1, v0 + hw], [-0.1, v0 + hw]])
    else:
        d = float(rng.uniform(0.15, 0.35))
        uv = np.array([[-0.1, v0 - d], [0.5, v0], [1.1, v0 - d], [1.1, v0 - d + hw],
                       [0.5, v0 + hw], [-0.1, v0 - d + hw]])
    band = _poly_mask(region.shape, _uv_to_px(m, uv)) & region
    reskin(frame, band, colour, light)


def _warp_rgba(rgba: np.ndarray, dst: np.ndarray, shape: tuple[int, int]):
    """Warp an (h, w, C) float image onto the quad `dst` (frame px), C channels
    in groups of at most 4 (OpenCV's limit); returns the warped image cut to
    the quad's box and that box (x0, y0, x1, y1), or None."""
    import cv2

    h, w = rgba.shape[:2]
    x0, y0 = np.floor(dst.min(0)).astype(int)
    x1, y1 = np.ceil(dst.max(0)).astype(int) + 1
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(shape[1], x1), min(shape[0], y1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    mm = cv2.getPerspectiveTransform(src, (dst - [x0, y0]).astype(np.float32))
    parts = [cv2.warpPerspective(np.ascontiguousarray(rgba[..., i:i + 4]), mm, (x1 - x0, y1 - y0),
                                 flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
             for i in range(0, rgba.shape[2], 4)]
    out = np.concatenate([q if q.ndim == 3 else q[..., None] for q in parts], axis=2)
    return out, (x0, y0, x1, y1)


def draw_number(frame: np.ndarray, m: np.ndarray, draw: np.ndarray, colour, light: np.ndarray,
                rng: np.random.Generator, blur_px: tuple[float, float] = (0.0, 0.0)) -> None:
    """A back number (unlabelled: numbers are not sponsor logos)."""
    text = str(int(rng.integers(1, 31)))
    font = ImageFont.load_default(size=96)
    l, t, r, b = font.getbbox(text)
    canvas = Image.new("RGBA", (r - l + 8, b - t + 8), (0, 0, 0, 0))
    ImageDraw.Draw(canvas).text((4 - l, 4 - t), text, font=font, fill=(*colour, 255))
    hv = NUMBER_V[1] - NUMBER_V[0]
    wu = hv * canvas.width / canvas.height * 0.9
    uv = np.array([[0.5 - wu / 2, NUMBER_V[0]], [0.5 + wu / 2, NUMBER_V[0]],
                   [0.5 + wu / 2, NUMBER_V[1]], [0.5 - wu / 2, NUMBER_V[1]]])
    _composite(frame, np.asarray(canvas, np.float32), _uv_to_px(m, uv), draw, light, None,
               float(rng.uniform(*blur_px)))


def _composite(frame: np.ndarray, rgba: np.ndarray, dst: np.ndarray, draw: np.ndarray,
               light: np.ndarray, shade: np.ndarray | None, blur: float = 0.0):
    """Draw a straight-alpha (h, w, 4) image onto `dst`, only on `draw` pixels,
    lit by `light` (and `shade`), after a Gaussian blur of `blur` frame px (the
    camera's optics: the footage around it already went through them). Returns
    (alpha before the draw mask, alpha drawn, box) cut to the box, or None; the
    alphas are the print's own extent before the blur, which is what a label
    boxes."""
    a = rgba[..., 3:4] / 255.0
    pre = np.concatenate([rgba[..., :3] * a, a * 255.0], axis=2)   # premultiplied
    if shade is not None:
        pre = np.concatenate([pre, shade[..., None] * a * 255.0], axis=2)
    got = _warp_rgba(pre.astype(np.float32), dst, draw.shape)
    if got is None:
        return None
    w, (x0, y0, x1, y1) = got
    extent = np.clip(w[..., 3] / 255.0, 0, 1)
    if blur > 0.05:
        import cv2

        w = cv2.GaussianBlur(w, (0, 0), blur)
        w = w if w.ndim == 3 else w[..., None]
    alpha = np.clip(w[..., 3] / 255.0, 0, 1)
    sh = np.where(alpha > 1e-3, w[..., 4] / np.maximum(w[..., 3], 1e-3), 1.0) if shade is not None else 1.0
    ink = np.where(alpha[..., None] > 1e-3, w[..., :3] / np.maximum(alpha[..., None], 1e-3), 0.0)
    drawn = alpha * draw[y0:y1, x0:x1]
    lit = ink * (light[y0:y1, x0:x1] * sh)[..., None]
    reg = frame[y0:y1, x0:x1].astype(np.float32)
    frame[y0:y1, x0:x1] = np.clip(reg * (1 - drawn[..., None]) + lit * drawn[..., None], 0, 255)
    return extent, extent * draw[y0:y1, x0:x1], (x0, y0, x1, y1)


def print_logo(frame: np.ndarray, m: np.ndarray, sp: SlotPrint, base, draw: np.ndarray,
               body: np.ndarray, light: np.ndarray, rng: np.random.Generator, settings) -> Label | None:
    """Print one slot's logo on the torso mapped by `m`. `draw`: pixels it may
    cover (the player's shirt, arms excluded); `body`: pixels where it would be
    seen if nothing stood in front (this player and anyone covering him), the
    reference for the visible share. None if the artwork cannot be printed."""
    chosen = K.choose_ink(sp.art, base, settings.generic_synth_print_visible,
                          settings.generic_gallery_mono_max_solidity)
    if chosen is None:
        return None
    art = chosen[0]
    tw, th = settings.generic_synth_torso_cm
    asp = art.width / art.height
    wcm = float(np.sqrt(sp.area_cm2 * asp))
    du, dv = wcm / tw, sp.area_cm2 / wcm / th
    # bend and fold the print on a canvas with a margin (the cylinder narrows it)
    pad = max(2, round(0.15 * art.width))
    canvas = np.zeros((art.height + 2 * pad, art.width + 2 * pad, 4), np.float32)
    canvas[pad:-pad, pad:-pad] = np.asarray(art, np.float32)
    s = K.surface(*canvas.shape[:2], rng, settings.generic_synth_bend_max,
                  fold_amp_px=settings.generic_synth_fold_amp * art.height, fold_len_px=art.width,
                  fold_shade=settings.generic_synth_fold_shade)
    import cv2

    a = canvas[..., 3:4] / 255.0
    pre = np.concatenate([canvas[..., :3] * a, canvas[..., 3:4]], axis=2)
    bent = cv2.remap(pre, s.flat_x, s.flat_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                     borderValue=0)
    ba = bent[..., 3:4] / 255.0
    bent[..., :3] = np.where(ba > 1e-3, bent[..., :3] / np.maximum(ba, 1e-3), 0)
    fu, fv = du * (1 + 2 * pad / art.width), dv * (1 + 2 * pad / art.height)
    u, v = sp.uv
    uv = np.array([[u - fu / 2, v - fv / 2], [u + fu / 2, v - fv / 2],
                   [u + fu / 2, v + fv / 2], [u - fu / 2, v + fv / 2]])
    got = _composite(frame, bent, _uv_to_px(m, uv), draw, light, s.shade,
                     float(rng.uniform(*settings.generic_synth_print_blur_px)))
    if got is None:
        return None
    alpha, drawn, (x0, y0, x1, y1) = got
    seen = alpha * body[y0:y1, x0:x1]
    visible = float(drawn.sum() / seen.sum()) if seen.sum() > 1e-6 else 0.0
    ys, xs = np.nonzero(drawn > 0.5)
    if len(xs):
        box = (x0 + xs.min(), y0 + ys.min(), x0 + xs.max() + 1, y0 + ys.max() + 1)
        short = min(box[2] - box[0], box[3] - box[1])
        if visible >= settings.generic_synth_min_visible and short >= settings.generic_synth_min_box_px:
            return Label(tuple(float(c) for c in box), "logo", sp.brand, sp.slot, visible)
    ys, xs = np.nonzero(seen > 0.5)
    if not len(xs):
        return None
    return Label((float(x0 + xs.min()), float(y0 + ys.min()), float(x0 + xs.max() + 1),
                  float(y0 + ys.max() + 1)), "ignore", sp.brand, sp.slot, visible)


def _box(mask: np.ndarray) -> tuple[float, float, float, float] | None:
    ys, xs = np.nonzero(mask)
    return (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)) if len(xs) else None


def render_frame(frame: np.ndarray, people: list[Person], pack: ClubPack, slots: dict[str, Slot],
                 kit: str, logos: dict[str, list[Image.Image]], band_colours: list[tuple[int, int, int]],
                 rng: np.random.Generator, settings) -> tuple[np.ndarray, list[Label]]:
    """All players of one RGB frame repainted and printed; returns the new frame
    and its labels (positives and ignore regions)."""
    out = frame.copy()
    shape = frame.shape[:2]
    everyone = np.zeros(shape, bool)
    for p in people:
        everyone |= p.mask
    labels: list[Label] = []
    for p in people:
        t = torso(p)
        if t is None or t.shoulder_px < settings.generic_synth_min_shoulder_px:
            if (b := _box(p.mask)) is not None:
                labels.append(Label(b, "ignore"))
            continue
        m = torso_map(t)
        mg = settings.generic_synth_torso_margin
        shirt = _poly_mask(shape, _uv_to_px(m, np.array([[-mg, -mg], [1 + mg, -mg], [1 + mg, 1.0],
                                                           [-mg, 1.0]])))
        arms = arm_mask(p, shape, settings.generic_synth_arm_width * t.shoulder_px)
        region = shirt & p.mask & ~arms
        if region.sum() < 16:
            if (b := _box(p.mask)) is not None:
                labels.append(Label(b, "ignore"))
            continue
        base = dominant_colour(frame, region)
        light = shirt_light(frame, region, base, round(settings.generic_synth_light_window * t.shoulder_px))
        reskin(out, region, base, light)
        if band_colours and rng.random() < settings.generic_synth_band_share:
            far = [c for c in band_colours if G.contrast(c, base) >= 60]
            if far:
                draw_band(out, m, region, far[int(rng.integers(len(far)))], light, rng)
        if t.facing == "back" and rng.random() < settings.generic_synth_number_share:
            ink = (20, 20, 20) if sum(base) > 380 else (240, 240, 240)
            draw_number(out, m, region, ink, light, rng, tuple(settings.generic_synth_print_blur_px))
        if rng.random() >= settings.generic_synth_blank_share:
            # within a print's footprint, any person's pixel is where it would be
            # seen: his own (arms included) or someone standing in front of him
            for sp in layout(pack, slots, kit, t.facing, logos, rng, settings):
                if (lab := print_logo(out, m, sp, base, region, everyone, light, rng, settings)) is not None:
                    labels.append(lab)
        labels += [Label(b, "ignore") for b in unpainted_boxes(p, m, arms, mg)]
    return out, labels


def unpainted_boxes(p: Person, m: np.ndarray, arms: np.ndarray, margin: float) -> list[tuple]:
    """Where real logos stay on a repainted player, as separate boxes (so they
    do not swallow the shirt): his arms, each side beyond the repainted torso
    (shoulders, sleeves) and everything below the hip line (shorts, socks)."""
    ys, xs = np.nonzero(p.mask)
    if not len(xs):
        return []
    uv = _uv_to_px(np.linalg.inv(m), np.c_[xs, ys].astype(np.float64))
    u, v = uv[:, 0], uv[:, 1]
    parts = [v > 1.0, (v <= 1.0) & (v > -0.3) & (u < -margin), (v <= 1.0) & (v > -0.3) & (u > 1 + margin)]
    out = []
    for sel in parts:
        if sel.sum() >= 4:
            out.append((float(xs[sel].min()), float(ys[sel].min()), float(xs[sel].max() + 1),
                        float(ys[sel].max() + 1)))
    if (b := _box(arms & p.mask)) is not None:
        out.append(b)
    return out
