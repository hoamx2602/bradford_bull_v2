"""Synthetic step 2 (design/16 §2): where a club's logos go on a torso and how
one is printed into the frame.

- `layout`: the club pack's brands at their shirt slots for the facing, moved
  a little (`slot_jitter`) and, for a share of players, dealt to other shirt
  slots at random (`layout_shuffle`): a fixed position on the torso would be a
  prior the detector could lean on, and other clubs place sponsors elsewhere.
- `warp_print`: the artwork bent and folded (`kit_paste.surface`) and mapped
  onto the torso by the shoulder/hip homography, as a premultiplied stack cut
  to its box.
- `blend`: that stack drawn on the player's own pixels, lit like the shirt,
  after an optical blur.
- `match_blur`: the blur whose result is as sharp as a real print of the same
  player in the same frame (motion and focus blur differ per player, review 06
  measured fixed blur 1.4-1.7x too sharp on panning shots).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app.generic.registry.schema import ClubPack, Slot
from app.generic.synth import kit_paste as K
from app.generic.synth.people import Torso

# Torso zones (pipeline/bodyzones, viewer-sided) in torso coordinates: u from the
# viewer-left shoulder (0) to the viewer-right one (1), v from the shoulder line
# (0) to the hip line (1). Same spine fractions as bodyzones.build_anchors.
ZONE_UV = {"chest-center": (0.5, 0.42), "chest-l": (0.27, 0.24), "chest-r": (0.73, 0.24),
           "abdomen": (0.5, 0.75), "back-top": (0.5, 0.18), "back-center": (0.5, 0.45),
           "back-lower": (0.5, 0.75)}
COLLAR_V = 0.06              # collar patches sit just under the neckline
NUMBER_V = (0.3, 0.65)       # back number band, between back_upper and back_lower
NAME_V = (0.22, 0.285)       # player's name, just above the number
BLUR_STEPS = (0.0, 0.5, 0.8, 1.1, 1.5, 2.0, 2.6, 3.4, 4.5)


@dataclass(frozen=True)
class SlotPrint:
    brand: str
    slot: str
    art: Image.Image
    uv: tuple[float, float]
    area_cm2: float
    size_cm: tuple[float, float] | None = None   # the panel's (limbs); None = torso


def _slot_uv(slot: Slot, facing: str) -> tuple[float, float] | None:
    zone = next((z for z in slot.anchors.get(facing, []) if z in ZONE_UV), None)
    if zone is None:
        return None
    u, v = ZONE_UV[zone]
    return (u, COLLAR_V) if slot.group == "collar" else (u, v)


def layout(pack: ClubPack, slots: dict[str, Slot], kit: str, facing: str,
           logos: dict[str, list[Image.Image]], rng: np.random.Generator, settings) -> list[SlotPrint]:
    """The shirt prints seen from `facing`: the club's own table, or (share
    `layout_shuffle`) its artworks dealt to random shirt slots of the league;
    each centred on its zone +- `slot_jitter`, `slot_fill` of the slot's area."""
    own = [(key, sid) for key, b in sorted(pack.brands.items()) if logos.get(key)
           for sid in b.slots.get(kit, [])]
    usable = {sid: s for sid, s in slots.items()
              if s.garment == "shirt" and s.max_area_cm2 and _slot_uv(s, facing) is not None}
    pairs = [(k, sid) for k, sid in own if sid in usable]
    if pairs and rng.random() < settings.generic_synth_layout_shuffle:
        sids = list(usable)
        rng.shuffle(sids)
        brands = [k for k in sorted(logos) if logos[k]]
        pairs = [(brands[int(rng.integers(len(brands)))], sid) for sid in sids[:len(pairs)]]
    lo, hi = settings.generic_synth_slot_fill
    j = settings.generic_synth_slot_jitter
    out = []
    for key, sid in pairs:
        u, v = _slot_uv(usable[sid], facing)
        arts = logos[key]
        out.append(SlotPrint(key, sid, arts[int(rng.integers(len(arts)))],
                             (u + float(rng.uniform(-j, j)), v + float(rng.uniform(-j, j) / 2)),
                             usable[sid].max_area_cm2 * float(rng.uniform(lo, hi))))
    return out


def _seen_accent(px: np.ndarray, main: np.ndarray, ink: tuple[int, int, int], max_chroma: float,
                 base: tuple[int, int, int] | None = None,
                 contrast: tuple[float, float] = (0.6, 1.2)) -> np.ndarray:
    """Accent colours `px` (N, 3 RGB) seen as the main colour `main` is seen
    in `ink`: chroma capped at `max_chroma`, and lightness on the ink's side
    of the shirt `base`, at `contrast` (lo, hi) times the ink's lightness
    contrast with the shirt. A plain shift by the main colour's change put
    light file accents (mcp ring, acs triangle) at L* 75-97 on white shirts
    and dark ones at L* 1-3 (review 11). Without `base`, that shift."""
    import cv2

    if not len(px):
        return px.astype(np.uint8)
    rows = [px, main[None], np.float32(ink)[None]] + ([np.float32(base)[None]] if base is not None else [])
    lab = cv2.cvtColor(np.clip(np.vstack(rows), 0, 255).astype(np.uint8)[None],
                       cv2.COLOR_RGB2LAB)[0].astype(np.float32)
    n = len(px)
    acc, m, k = lab[:n], lab[n], lab[n + 1]
    acc[:, 0] = np.clip(acc[:, 0] + (k[0] - m[0]), 0, 255)          # L* x 255/100 on both sides
    if base is not None:
        b = lab[n + 2][0]
        span = k[0] - b
        if abs(span) > 1e-3:
            t = np.clip((acc[:, 0] - b) / span, *contrast)
            acc[:, 0] = np.clip(b + t * span, 0, 255)
    ab = acc[:, 1:] - 128
    c = np.linalg.norm(ab, axis=1, keepdims=True)    # 8-bit OpenCV Lab: a*, b* offset by 128, unscaled
    acc[:, 1:] = 128 + ab * np.minimum(1.0, max_chroma / np.maximum(c, 1e-3))
    return cv2.cvtColor(acc.astype(np.uint8)[None], cv2.COLOR_LAB2RGB)[0]


def recolour(art: Image.Image, ink: tuple[int, int, int], max_solidity: float,
             keep_accent: bool = True, accent_dist: float = 60.0,
             accent_chroma: float = 255.0, base: tuple[int, int, int] | None = None,
             accent_contrast: tuple[float, float] = (0.6, 1.2)) -> Image.Image | None:
    """The artwork's mark (gallery.mono_variants: plate and badge fill left
    out) in `ink`, or None when the mark is not separable or is a blob.

    With `keep_accent`, only the mark's main colour (the largest colour group)
    takes `ink`; parts in a clearly different colour (more than `accent_dist`
    on some channel: acs's red triangle, Fairway's magenta roof) keep it, as
    kits print a two-ink mark in two inks (review 09: a whole-mark recolour
    turned them grey). The accent is seen through the same video as the main
    ink: at most `accent_chroma` (review 10: file colours kept as they were
    were much brighter than any real Bradford accent), and on the shirt
    `base` a lightness contrast within `accent_contrast` of the ink's
    (`_seen_accent`)."""
    from app.generic import gallery as G

    variants = G.mono_variants(art, max_solidity=max_solidity)
    if not variants:
        return None
    a = np.asarray(variants[0]).copy()
    if keep_accent:
        orig = np.asarray(art.convert("RGBA"), np.float32)[..., :3]
        mark = a[..., 3] > 128
        q = (orig[mark] // 48).astype(np.int32)
        keys, counts = np.unique(q[:, 0] * 64 + q[:, 1] * 8 + q[:, 2], return_counts=True)
        main = orig[mark][(q[:, 0] * 64 + q[:, 1] * 8 + q[:, 2]) == keys[counts.argmax()]].mean(axis=0)
        accent = mark & (np.abs(orig - main).max(axis=2) > accent_dist)
        if accent.sum() < 0.5 * mark.sum():
            a[..., :3] = ink
            a[accent, :3] = _seen_accent(orig[accent], main, ink, accent_chroma, base, accent_contrast)
            return Image.fromarray(a, "RGBA")
    a[..., :3] = ink
    return Image.fromarray(a, "RGBA")


def reinked(wp: Warped, ink: tuple[float, float, float]) -> Warped:
    """The same one-ink print in another `ink` (premultiplied stack)."""
    st = wp.stack.copy()
    st[..., :3] = np.asarray(ink, np.float32) * (st[..., 3:4] / 255.0)
    return Warped(st, wp.box)


def faded(wp: Warped, strength: float) -> Warped:
    """The same print at `strength` (0-1) of its ink: worn, thin or washed-out
    prints read weaker than the artwork."""
    return Warped(wp.stack * float(np.clip(strength, 0.0, 1.0)), wp.box)


def torso_map(t: Torso) -> np.ndarray:
    """The map from torso coordinates (unit square: u across, v down) to the
    frame: bilinear between the four joints, given as the quad (4, 2) itself.

    Not a homography: the quad narrows from shoulders to hips because the
    body tapers, not because the hips are farther away. A homography reads
    the taper as depth and stretches v near the shoulders and squeezes it
    near the hips (review 12: a mark at v 0.2 came out at ~0.8 of its width
    per height)."""
    return np.asarray(t.quad, np.float64)


def uv_to_px(m: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Torso coordinates (N, 2) to frame px through `torso_map`'s quad."""
    a, b, c, d = (np.asarray(q, np.float64) for q in m)
    u, v = np.asarray(uv, np.float64)[:, :1], np.asarray(uv, np.float64)[:, 1:2]
    return ((1 - v) * ((1 - u) * a + u * b) + v * ((1 - u) * d + u * c)).astype(np.float32)


def px_to_uv(m: np.ndarray, px: np.ndarray, iters: int = 8) -> np.ndarray:
    """Frame px (N, 2) to torso coordinates: `uv_to_px` inverted by Newton
    steps from the centre (exact to float precision for a convex quad)."""
    a, b, c, d = (np.asarray(q, np.float64) for q in m)
    p = np.asarray(px, np.float64)
    uv = np.full((len(p), 2), 0.5)
    e, f, g = b - a, d - a, a - b + c - d
    for _ in range(iters):
        u, v = uv[:, :1], uv[:, 1:2]
        r = a + u * e + v * f + u * v * g - p
        ju, jv = e + v * g, f + u * g                      # d/du, d/dv (N, 2)
        det = ju[:, 0] * jv[:, 1] - ju[:, 1] * jv[:, 0]
        det = np.where(np.abs(det) < 1e-9, 1e-9, det)
        du = (r[:, 0] * jv[:, 1] - r[:, 1] * jv[:, 0]) / det
        dv = (ju[:, 0] * r[:, 1] - ju[:, 1] * r[:, 0]) / det
        uv -= np.c_[du, dv]
    return uv


def poly_mask(shape: tuple[int, int], pts: np.ndarray) -> np.ndarray:
    import cv2

    out = np.zeros(shape, np.uint8)
    cv2.fillPoly(out, [np.round(pts).astype(np.int32)], 1)
    return out.astype(bool)


@dataclass
class Warped:
    """A print mapped into the frame: premultiplied RGB, alpha*255 and shade*alpha*255
    channels over `box` (x0, y0, x1, y1)."""

    stack: np.ndarray
    box: tuple[int, int, int, int]

    @property
    def extent(self) -> np.ndarray:            # the print's own coverage, before any blur
        return np.clip(self.stack[..., 3] / 255.0, 0, 1)


def prefilter(stack: np.ndarray, dst: np.ndarray, oversample: float) -> np.ndarray:
    """`stack` area-averaged down to `oversample` x the size it will have at
    `dst` (premultiplied, so the average is the coverage). Without it, a 3,000 px
    logo mapped to 40 px is point-sampled: a stroke 0.3 px wide at that size
    comes out either missing or as a full-ink pixel, so prints read bolder and
    harder than real ones, in broken, speckled strokes (design/16 §2.6)."""
    import cv2

    h, w = stack.shape[:2]
    d = np.asarray(dst, np.float64)
    out_w = max(np.linalg.norm(d[1] - d[0]), np.linalg.norm(d[2] - d[3]))
    out_h = max(np.linalg.norm(d[3] - d[0]), np.linalg.norm(d[2] - d[1]))
    nw, nh = max(2, round(out_w * oversample)), max(2, round(out_h * oversample))
    if nw >= w and nh >= h:
        return stack
    nw, nh = min(nw, w), min(nh, h)
    parts = [cv2.resize(np.ascontiguousarray(stack[..., i:i + 4]), (nw, nh), interpolation=cv2.INTER_AREA)
             for i in range(0, stack.shape[2], 4)]
    return np.concatenate([q if q.ndim == 3 else q[..., None] for q in parts], axis=2)


def _warp(stack: np.ndarray, dst: np.ndarray, shape: tuple[int, int], oversample: float = 1.0) -> Warped | None:
    import cv2

    stack = prefilter(stack, dst, oversample)
    h, w = stack.shape[:2]
    x0, y0 = np.floor(dst.min(0)).astype(int)
    x1, y1 = np.ceil(dst.max(0)).astype(int) + 1
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(shape[1], x1), min(shape[0], y1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    mm = cv2.getPerspectiveTransform(src, (dst - [x0, y0]).astype(np.float32))
    parts = [cv2.warpPerspective(np.ascontiguousarray(stack[..., i:i + 4]), mm, (x1 - x0, y1 - y0),
                                 flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
             for i in range(0, stack.shape[2], 4)]
    out = np.concatenate([q if q.ndim == 3 else q[..., None] for q in parts], axis=2)
    return Warped(out, (int(x0), int(y0), int(x1), int(y1)))


def _stack(rgba: np.ndarray, shade: np.ndarray | None) -> np.ndarray:
    a = rgba[..., 3:4] / 255.0
    sh = np.ones(rgba.shape[:2], np.float32) if shade is None else shade
    return np.concatenate([rgba[..., :3] * a, a * 255.0, sh[..., None] * a * 255.0], axis=2).astype(np.float32)


def warp_print(sp: SlotPrint, art: Image.Image, m: np.ndarray, shape: tuple[int, int],
               rng: np.random.Generator, settings) -> Warped | None:
    """`art` (the ink chosen for this shirt) at slot `sp`, bent and folded, in the frame.

    Sizes go from cm to torso coordinates in keypoint units: u spans the
    joints, `torso_cm[0]` apart at the shoulders and `torso_hip_ratio` of that
    at the hips, so one u holds fewer cm lower on the torso (review 12: a
    fixed shirt-sized 45 cm squeezed every mark to ~0.57 of its width)."""
    import cv2

    if sp.size_cm is None:                          # torso: narrows from shoulders to hips
        tw, th = settings.generic_synth_torso_cm
        v = float(sp.uv[1])
        tw_v = tw * (1 - v + v * settings.generic_synth_torso_hip_ratio)
    else:
        tw_v, th = sp.size_cm
    wcm = float(np.sqrt(sp.area_cm2 * art.width / art.height))
    du, dv = wcm / tw_v, sp.area_cm2 / wcm / th
    pad = max(2, round(0.15 * art.width))            # the cylinder narrows the print
    canvas = np.zeros((art.height + 2 * pad, art.width + 2 * pad, 4), np.float32)
    canvas[pad:-pad, pad:-pad] = np.asarray(art, np.float32)
    s = K.surface(*canvas.shape[:2], rng, settings.generic_synth_bend_max,
                  fold_amp_px=settings.generic_synth_fold_amp * art.height, fold_len_px=art.width,
                  fold_shade=settings.generic_synth_fold_shade)
    a = canvas[..., 3:4] / 255.0
    pre = np.concatenate([canvas[..., :3] * a, canvas[..., 3:4]], axis=2)
    bent = cv2.remap(pre, s.flat_x, s.flat_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    ba = bent[..., 3:4] / 255.0
    bent[..., :3] = np.where(ba > 1e-3, bent[..., :3] / np.maximum(ba, 1e-3), 0)
    fu, fv = du * (1 + 2 * pad / art.width), dv * (1 + 2 * pad / art.height)
    u, v = sp.uv
    uv = np.array([[u - fu / 2, v - fv / 2], [u + fu / 2, v - fv / 2],
                   [u + fu / 2, v + fv / 2], [u - fu / 2, v + fv / 2]])
    return _warp(_stack(bent, s.shade), uv_to_px(m, uv), shape, settings.generic_synth_print_oversample)


def chroma_420(rgb: np.ndarray) -> np.ndarray:
    """`rgb` with its colour (YCrCb chroma) halved in resolution and scaled
    back, luma untouched: what one 4:2:0 encode does to colour edges."""
    import cv2

    h, w = rgb.shape[:2]
    if min(h, w) < 2:
        return rgb
    ycc = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2YCrCb)
    small = cv2.resize(ycc[..., 1:], ((w + 1) // 2, (h + 1) // 2), interpolation=cv2.INTER_AREA)
    ycc[..., 1:] = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)


def blend(region: np.ndarray, wp: Warped, draw: np.ndarray, light: np.ndarray, blur: float,
          chroma: float | bool = True) -> np.ndarray:
    """`region` (the frame cut to wp.box) with the print drawn on `draw`
    pixels (same cut), lit by `light`, after a Gaussian blur of `blur` px.
    Returns the new region; the input is not changed.

    The edge of `draw` (an arm or another player in front, a skin pixel) is
    blurred with the print: the optics that blur the print blur where it is
    cut off, too (review 08: hard cut-offs and pin holes). The softening stays
    inside `draw`: the print fades out towards the edge but never spills onto
    what is in front of it (review 10's arm test: it spilt ~2 sigma onto the
    player's own arm). With `chroma`, the
    print's colour goes through one 4:2:0 resampling: real footage reached us
    through the broadcaster's encode, so its colour edges are softer than its
    lightness edges, while a print drawn in full RGB keeps them sharp (review
    08: colour/lightness edge slope 0.72-0.82 drawn vs 0.57-0.67 real). A
    number `chroma` (px) adds that much Gaussian blur to the colour only:
    one 4:2:0 pass left the colour edges about as sharp as the lightness ones
    (review 10: 0.89-1.06 drawn vs 0.57-0.67 real), as the broadcast chain
    resamples colour more than once."""
    import cv2

    w = wp.stack
    cover = draw.astype(np.float32)
    if blur > 0.05:
        w = cv2.GaussianBlur(w, (0, 0), blur)
        cover = cv2.GaussianBlur(cover, (0, 0), blur) * cover
    alpha = np.clip(w[..., 3] / 255.0, 0, 1)
    sh = np.where(alpha > 1e-3, w[..., 4] / np.maximum(w[..., 3], 1e-3), 1.0)
    ink = np.where(alpha[..., None] > 1e-3, w[..., :3] / np.maximum(alpha[..., None], 1e-3), 0.0)
    drawn = (alpha * cover)[..., None]
    lit = ink * (light * sh)[..., None]
    out = np.clip(region.astype(np.float32) * (1 - drawn) + lit * drawn, 0, 255).astype(region.dtype)
    if chroma is not False:
        near = cv2.dilate((drawn[..., 0] > 0.01).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        near &= draw.astype(bool)              # the fabric round the print, never what is in front
        soft = chroma_420(out)
        if not isinstance(chroma, bool) and chroma > 0.05:
            ycc = cv2.cvtColor(soft, cv2.COLOR_RGB2YCrCb)
            ycc[..., 1:] = cv2.GaussianBlur(ycc[..., 1:], (0, 0), float(chroma))
            soft = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)
        out[near] = soft[near]
    return out


def piece_sharpness(img: np.ndarray, where: np.ndarray, min_px: int = 12) -> float | None:
    """Median `erase.sharpness` over the separate pieces (8-connected, at
    least `min_px`) of `where`: per letter or digit, as real prints are
    measured in `frame_render.analyse`."""
    import cv2

    from app.generic.synth.erase import sharpness

    n, lab = cv2.connectedComponents(where.astype(np.uint8), connectivity=8)
    pieces = [lab == i for i in range(1, n) if (lab == i).sum() >= min_px] or [where]
    vals = [v for pc in pieces if (v := sharpness(img, pc)) is not None]
    return float(np.median(vals)) if vals else None


def match_blur(region: np.ndarray, wp: Warped, draw: np.ndarray, light: np.ndarray,
               target: float) -> float:
    """The blur (from BLUR_STEPS) whose drawn print is closest in sharpness to
    `target` (erase.sharpness of a real print of the same player).

    Measured as the target is: the median over the print's separate stroke
    pieces (letters, digits), not over the whole mark. |Laplacian|/std of a
    whole logo box and of one letter differ at the same blur (review 09:
    about half the true blur picked against a same-brand reference)."""
    where = (wp.extent * draw) > 0.3
    best, err = 0.0, np.inf
    for b in BLUR_STEPS:
        s = piece_sharpness(blend(region, wp, draw, light, b), where)
        if s is not None and abs(np.log(max(s, 1e-3) / target)) < err:
            best, err = b, abs(np.log(max(s, 1e-3) / target))
    return best


def _text_print(text: str, colour: tuple[int, int, int], band: tuple[float, float], bold: int,
                m: np.ndarray, shape: tuple[int, int], v_per_u: float, max_u: float = 0.85) -> Warped | None:
    """Block lettering `text` filling the torso band `band` (v) at the centre,
    its width kept in proportion: `v_per_u` is how many v one u is worth in
    cm (torso width at the band / torso height)."""
    font = ImageFont.load_default(size=96)
    l, t, r, b = font.getbbox(text, stroke_width=bold)
    canvas = Image.new("RGBA", (r - l + 8, b - t + 8), (0, 0, 0, 0))
    ImageDraw.Draw(canvas).text((4 - l, 4 - t), text, font=font, fill=(*colour, 255),
                                stroke_width=bold, stroke_fill=(*colour, 255))
    hv = band[1] - band[0]
    wu = min(max_u, hv * canvas.width / canvas.height / v_per_u)
    uv = np.array([[0.5 - wu / 2, band[0]], [0.5 + wu / 2, band[0]],
                   [0.5 + wu / 2, band[1]], [0.5 - wu / 2, band[1]]])
    return _warp(_stack(np.asarray(canvas, np.float32), None), uv_to_px(m, uv), shape)


def number_print(colour: tuple[int, int, int], rng: np.random.Generator, m: np.ndarray,
                 shape: tuple[int, int], v_per_u: float = 1.0) -> Warped | None:
    """A back number (unlabelled: numbers are not sponsor logos), mapped onto the torso."""
    # shirt numbers are block figures, not hairline type (review 09)
    return _text_print(str(int(rng.integers(1, 31))), colour, NUMBER_V, 7, m, shape, v_per_u)


def name_print(colour: tuple[int, int, int], rng: np.random.Generator, m: np.ndarray,
               shape: tuple[int, int], v_per_u: float = 1.0) -> Warped | None:
    """A player's surname above the number (unlabelled): random capitals, 4-9
    letters. Real backs carry one, and a sponsor above a name reads
    differently to a detector from one on a blank back (review 13: mcp
    found at conf 0.5 4/16 without the name line, 11/16 with one)."""
    letters = "ABCDEFGHIJKLMNOPRSTUVWY"
    text = "".join(letters[int(i)] for i in rng.integers(0, len(letters), int(rng.integers(4, 10))))
    return _text_print(text, colour, NAME_V, 4, m, shape, v_per_u)
