"""Synthetic step 2 (design/16): sponsor logos drawn onto the shirts of real
players in real broadcast frames, with the labels a detector trains on.

Mechanism: a detector learns what separates its positives from everything
else in the frame. Drawing on the players of a real frame takes size, viewing
angle, motion, occlusion and surroundings from the footage; only the print is
synthetic. Per player with a usable torso (`analyse`):

1. the real prints on the torso are found and erased locally (`erase`): the
   shirt, its stripes and folds stay; erase marks are also made where nothing
   will be drawn, and backs may get a number again (hard negatives);
2. the club's logos are laid out on the shirt (`printing.layout`), printed
   with the blur of a real print of the same player (`printing.match_blur`),
   only on his own pixels and never over his arms; whoever stands in front
   owns those pixels in the seg masks, so occlusion comes for free;
3. labels (design/16 §3): positives are the visible box of a print seen
   enough (share, size at the model's input, ink contrast); the rest is an
   ignore MASK: players not used (no torso, off the pitch, skin-coloured or
   unreadable shirt, missed by pose), the arms, sides and lower bodies of
   used players (real logos left there), weak prints and the spots where a
   real logo was erased and nothing drawn over (a ghost may remain). The
   ignore mask never covers a positive, nor the rest of a used shirt, so
   false alarms there are still penalised (review 06: box ignores swallowed
   86 % of positives).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from PIL import Image

from app.generic import gallery as G
from app.generic.registry.schema import ClubPack, Slot
from app.generic.synth import erase as E
from app.generic.synth import kit_paste as K
from app.generic.synth import limbs as M
from app.generic.synth import printing as P
from app.generic.synth import profile as R
from app.generic.synth.people import Person, Torso, arm_mask, torso


@dataclass(frozen=True)
class Label:
    box: tuple[float, float, float, float]   # xyxy, frame px
    kind: str                                # "logo" (positive) or "weak" (in the ignore mask)
    brand: str = ""
    slot: str = ""
    visible: float = 1.0                     # share of the print not hidden
    ink: float = 0.0                         # mean RGB change the print made
    contrast: float = 0.0                    # profile.print_contrast after drawing (CIELAB)
    blur: float = 0.0                        # Gaussian blur given to the print (px)
    ink_source: str = ""                     # "profile" (a real ink of the video) or the artwork's


@dataclass
class Rendered:
    frame: np.ndarray
    labels: list[Label]
    ignore: np.ndarray                       # (H, W) bool
    strokes: list[tuple[int, int, np.ndarray]]   # per label: (x0, y0, stroke mask cut to its box)
    erased: list[tuple[int, int, int, int]] = field(default_factory=list)   # boxes of erased real prints


@dataclass
class Shirt:
    person: Person
    torso: Torso
    m: np.ndarray                            # torso -> frame homography
    region: np.ndarray                       # torso pixels of this player, arms excluded
    arms: np.ndarray
    fabric: np.ndarray
    base: tuple[int, int, int]
    light: np.ndarray
    prints: list[np.ndarray]                 # masks of the real prints found
    sharp: list[tuple[tuple[float, float], float, float]]   # per real stroke piece: (uv centre, sharpness, stroke px)
    paint: np.ndarray | None = None          # where a print may be drawn (region without skin patches)

    @property
    def canvas(self) -> np.ndarray:
        return self.region if self.paint is None else self.paint


def on_pitch(frame: np.ndarray, p: Person, everyone: np.ndarray, min_green: float,
             min_px: int = 50) -> bool:
    """Whether the ground around the player's legs is grass (stewards, bench
    and crowd stand on concrete, seats or boards). The ground is the lower
    third of his box widened by half its width each side and a tenth of its
    height below, without any person's pixels: right under the feet is often
    another player or a graphic. True when too little ground is seen."""
    import cv2

    x0, y0, x1, y1 = p.box
    w, h = x1 - x0, y1 - y0
    H, W = frame.shape[:2]
    a0, a1 = int(max(0, x0 - 0.5 * w)), int(min(W, x1 + 0.5 * w))
    b0, b1 = int(max(0, y1 - h / 3)), int(min(H, y1 + 0.1 * h))
    ground = ~everyone[b0:b1, a0:a1]
    if ground.sum() < min_px:
        return True
    hsv = cv2.cvtColor(np.ascontiguousarray(frame[b0:b1, a0:a1]), cv2.COLOR_RGB2HSV)
    green = (hsv[..., 0] >= 30) & (hsv[..., 0] <= 90) & (hsv[..., 1] > 40) & (hsv[..., 2] > 40)
    return float(green[ground].mean()) >= min_green


def skin_colour(frame: np.ndarray, p: Person, t: Torso, kp_conf: float = 0.3,
                min_a: float = 6.0, dark_l: float = 25.0) -> tuple[int, int, int] | None:
    """The wearer's own skin colour: his face (around the nose keypoint) or,
    seen from behind, his forearms (elbow to wrist; rugby and football shirts
    are short-sleeved), inside his mask; None when neither is seen.

    A sample both dark (L* < `dark_l`) and not reddish (a* < `min_a`) is not
    skin but a long sleeve, a glove or hair, and the next spot is tried
    (review 10: such a sample, L* 14-18, kept a navy back number out of the
    shirt). Lighter samples are kept whatever their a*: under warm floodlights
    real forearms read a* < 6 (review 11: a* alone dropped 57-62 % of the
    players' samples in three clips)."""
    import cv2

    from app.generic.synth.erase import dominant_colour

    H, W = frame.shape[:2]
    r = max(2, round(0.12 * t.shoulder_px))
    spots = []
    if t.facing != "back" and p.kpts[0, 2] >= kp_conf:
        # seen from behind, the "nose" keypoint lands on hair (review 09: L 14-47),
        # and a dark number then reads as skin and is never erased
        spots.append(p.kpts[0, :2])
    for e, w in ((7, 9), (8, 10)):
        if p.kpts[e, 2] >= kp_conf and p.kpts[w, 2] >= kp_conf:
            spots.append((p.kpts[e, :2] + p.kpts[w, :2]) / 2)
    for x, y in spots:
        box = np.zeros((H, W), bool)
        box[max(0, int(y) - r):int(y) + r + 1, max(0, int(x) - r):int(x) + r + 1] = True
        skin = box & p.mask
        if skin.sum() >= 12:
            c = dominant_colour(frame, skin)
            lab = cv2.cvtColor(np.uint8([[c]]), cv2.COLOR_RGB2LAB)[0, 0].astype(float)
            if lab[0] * 100 / 255 >= dark_l or lab[1] - 128 >= min_a:
                return c
    return None


def _uv_of(m: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ys, xs = np.nonzero(mask)
    uv = P.px_to_uv(m, np.c_[xs, ys].astype(np.float64))
    return ys, xs, uv


def analyse(frame: np.ndarray, p: Person, everyone: np.ndarray, settings) -> Shirt | None:
    """The player's shirt torso, its fabric, light and real prints; None when it
    cannot be used (then the whole player is an ignore region)."""
    t = torso(p)
    if t is None or t.shoulder_px < settings.generic_synth_min_shoulder_px:
        return None
    if not on_pitch(frame, p, everyone, settings.generic_synth_pitch_green_min):
        return None
    m = P.torso_map(t)
    mg = settings.generic_synth_torso_margin
    shape = frame.shape[:2]
    quad = P.poly_mask(shape, P.uv_to_px(m, np.array([[-mg, -mg], [1 + mg, -mg], [1 + mg, 1.0], [-mg, 1.0]])))
    arms = arm_mask(p, shape, settings.generic_synth_arm_width * t.shoulder_px)
    region = quad & p.mask & ~arms
    if region.sum() < 16:
        return None
    base = E.dominant_colour(frame, region)
    rough = E.fabric_mask(frame, region, base)
    skin = skin_colour(frame, p, t, min_a=settings.generic_synth_skin_min_a,
                       dark_l=settings.generic_synth_skin_dark_l)
    if E.bare_torso(base, skin, settings.generic_synth_skin_dist) or rough.sum() < settings.generic_synth_min_fabric_share * region.sum():
        return None
    # light from fabric, fabric from light, twice: grey ink on a white shirt first
    # pulls the light down where it is printed, and would pass as shaded fabric
    window = round(settings.generic_synth_light_window * t.shoulder_px)
    fabric = rough
    for _ in range(2):
        light = E.shirt_light(frame, fabric, window)
        fabric = E.fabric_mask(frame, region, base, light)
    paint = None
    if skin is not None:                       # a hand or forearm in front of the shirt is not a print
        import cv2

        # a hand or forearm reaches in from outside the shirt: a skin-coloured piece
        # counts only when it carries on into skin outside the torso, on the
        # player (review 09: a navy number near a dark skin sample was cut out
        # and never erased; review 10: touching the arm band was not enough, the
        # mid-tone rim of a number touched it too)
        H_, W_ = shape
        bx0, by0, bx1, by1 = (int(v) for v in p.box)
        y0, y1, x0, x1 = max(0, by0), min(H_, by1 + 1), max(0, bx0), min(W_, bx1 + 1)
        inside = region[y0:y1, x0:x1]
        sk_all = E.skin_pixels(frame[y0:y1, x0:x1], skin, base, 2 * settings.generic_synth_skin_dist)
        sk_all &= p.mask[y0:y1, x0:x1]
        # the reach test runs on the opened mask: a thin mid-tone rim round a
        # number that touches a real forearm no longer links the number to it
        # (review 11: the "26" on a back stayed unerased, with a hole in it)
        k = max(3, 2 * round(settings.generic_synth_skin_open * t.shoulder_px) + 1)
        ker = np.ones((k, k), np.uint8)
        body = cv2.morphologyEx(sk_all.astype(np.uint8), cv2.MORPH_OPEN, ker)
        n_, lab_ = cv2.connectedComponents(body, connectivity=8)
        outside_px = np.bincount(lab_[body.astype(bool) & ~inside], minlength=n_)
        hand = np.flatnonzero(outside_px >= (settings.generic_synth_hand_min * t.shoulder_px) ** 2)
        patches = np.isin(lab_, hand[hand > 0]) & inside
        sk = sk_all & inside & cv2.dilate(patches.astype(np.uint8), ker).astype(bool)
        # prints are drawn around single skin-coloured pixels, cut only by whole
        # patches of skin: on cream, amber or orange kits single fabric pixels fall
        # near skin colour, and cutting them out punched pin holes in the prints
        # (review 08). The analysis leaves the whole hand out, its rim included.
        paint = region.copy()
        paint[y0:y1, x0:x1] &= ~patches
        region = region.copy()
        region[y0:y1, x0:x1] &= ~sk
    ys, xs, uv = _uv_of(m, region)
    uv_full = np.zeros((*shape, 2), np.float32)
    uv_full[ys, xs] = uv
    prints = E.print_components(region, fabric, uv_full, settings.generic_synth_stripe_span,
                                round(settings.generic_synth_stripe_thick * t.shoulder_px),
                                round(settings.generic_synth_print_gap * t.shoulder_px))
    if sum(int(pm.sum()) for pm in prints) > settings.generic_synth_max_print_share * region.sum():
        return None                            # a busy design (stripes not told apart): cannot be cleaned
    import cv2

    sharp = []
    for pm in prints:          # measured per stroke piece: a whole print may hold a number and a logo
        n, lab = cv2.connectedComponents((pm & ~fabric).astype(np.uint8), connectivity=8)
        for i in range(1, n):
            piece = lab == i
            if (v := E.sharpness(frame, piece)) is not None:
                py, px, puv = _uv_of(m, piece)
                sharp.append(((float(puv[:, 0].mean()), float(puv[:, 1].mean())), v, R.stroke_px(piece)))
    return Shirt(p, t, m, region, arms, fabric, base, light, prints, sharp, paint)


def analyse_panel(frame: np.ndarray, shirt: Shirt, panel: M.Panel, settings) -> Shirt | None:
    """`analyse` for a panel of `shirt`'s player beside or below his torso. Only
    cloth of the panel's colour and what lies inside it (the prints) is used:
    skin, hands and the shirt above stay outside. It may overlap the torso,
    which is already cleaned in `frame`, so a print across the two is erased.
    The real strokes to match are the torso's. None when the panel is bare, the
    player's skin was not seen, or it is too busy to clean (stays ignored)."""
    import cv2

    p, t = shirt.person, shirt.torso
    shape = frame.shape[:2]
    skin = skin_colour(frame, p, t, min_a=settings.generic_synth_skin_min_a,
                       dark_l=settings.generic_synth_skin_dark_l)
    if skin is None:                                  # bare thigh or arm cannot be told from cloth
        return None
    region = P.poly_mask(shape, panel.quad) & p.mask & ~M.hands(p, shape, settings.generic_synth_hand_radius * t.shoulder_px)
    if panel.garment != "shirt":
        region &= ~shirt.arms
    if region.sum() < 16:
        return None
    base = E.dominant_colour(frame, region)
    if E.bare_torso(base, skin, 2 * settings.generic_synth_skin_dist):
        return None
    sk = E.skin_pixels(frame, skin, base, 2 * settings.generic_synth_skin_dist)
    k = max(3, 2 * round(settings.generic_synth_skin_open * t.shoulder_px) + 1)
    region = region & ~cv2.morphologyEx((sk & region).astype(np.uint8), cv2.MORPH_OPEN,
                                        np.ones((k, k), np.uint8)).astype(bool)
    rough = E.fabric_mask(frame, region, base)
    if region.sum() < 16 or rough.sum() < settings.generic_synth_min_fabric_share * region.sum():
        return None
    region = region & M.enclosed(rough, round(settings.generic_synth_print_gap * t.shoulder_px))
    window = round(settings.generic_synth_light_window * t.shoulder_px)
    fabric = rough
    for _ in range(2):
        light = E.shirt_light(frame, fabric, window)
        fabric = E.fabric_mask(frame, region, base, light)
    ys, xs, uv = _uv_of(panel.quad, region)
    uv_full = np.zeros((*shape, 2), np.float32)
    uv_full[ys, xs] = uv
    prints = E.print_components(region, fabric, uv_full, settings.generic_synth_stripe_span,
                                round(settings.generic_synth_stripe_thick * t.shoulder_px),
                                round(settings.generic_synth_print_gap * t.shoulder_px))
    if sum(int(pm.sum()) for pm in prints) > settings.generic_synth_max_print_share * region.sum():
        return None
    return Shirt(p, t, panel.quad, region, shirt.arms, fabric, base, light, prints, shirt.sharp)


def _erase_prints(out: np.ndarray, sh: Shirt, rng: np.random.Generator, settings,
                  erased: np.ndarray, erased_boxes: list) -> None:
    """Remove the real prints of a shirt or panel and remember where they were."""
    grow = max(settings.generic_synth_erase_grow_min_px, round(settings.generic_synth_erase_grow * sh.torso.shoulder_px))
    all_prints = np.zeros(erased.shape, bool)
    for pm in sh.prints:
        all_prints |= pm
    # one pass for all the prints: erasing them one by one added the grain
    # again wherever grown holes overlapped (review 12: rim grain 3.55 vs 1.92 real)
    E.erase(out, all_prints, sh.fabric, rng, grow_px=grow,
            texture_sigma=settings.generic_synth_erase_texture * sh.torso.shoulder_px)
    for pm in sh.prints:
        # an erased real logo may leave a ghost a detector still reads
        # (review 07: an old detector fired on 31 % at confidence 0.5): never background
        erased |= pm
        ys_, xs_ = np.nonzero(pm)
        erased_boxes.append((int(xs_.min()), int(ys_.min()), int(xs_.max()) + 1, int(ys_.max()) + 1))


def unused_parts(sh: Shirt, margin: float) -> np.ndarray:
    """A used player's pixels where real logos stay: arms, each side beyond
    the torso (shoulders, sleeves) and everything below the hip line."""
    p = sh.person
    ys, xs, uv = _uv_of(sh.m, p.mask)
    u, v = uv[:, 0], uv[:, 1]
    sel = (v > 1.0) | ((v > -0.3) & ((u < -margin) | (u > 1 + margin)))
    out = sh.arms & p.mask
    out[ys[sel], xs[sel]] = True
    return out


def _target(sh: Shirt, stroke: float, frame_sharp: float | None) -> float | None:
    """Sharpness to match: the median over this player's real stroke pieces
    whose stroke width is within x0.5-2 of the drawn mark's (`stroke` px), else
    over all his pieces, else the frame's. Not the print nearest the slot: on
    a back that is often the number, whose thick strokes read differently at
    the same blur, and the drawn logo got 2-4.5 px of blur (review 10)."""
    alike = [s for _, s, w in sh.sharp if 0.5 * stroke <= w <= 2 * stroke]
    if alike:
        return float(np.median(alike))
    if sh.sharp:
        return float(np.median([s for _, s, _ in sh.sharp]))
    return frame_sharp


def _print(out: np.ndarray, sh: Shirt, sp: P.SlotPrint, everyone: np.ndarray, frame_sharp: float | None,
           keep_pos: np.ndarray, weak: np.ndarray, rng: np.random.Generator, settings,
           profile: R.Profile | None = None) -> tuple[Label, tuple[int, int, np.ndarray]] | None:
    art = sp.art
    if rng.random() >= settings.generic_synth_plate_share:      # most shirts print the mark, not its box
        art = G.strip_plate(art) or art
    chosen = None
    side = R.ink_side(profile, sh.base, settings.generic_synth_profile_base_dist,
                      settings.generic_synth_profile_min_contrast, settings.generic_synth_profile_min_px,
                      settings.generic_synth_profile_max_ink_chroma)
    if rng.random() < settings.generic_synth_mono_share:        # kit prints are mostly one ink
        chosen = K.mono_ink(art, sh.base, settings.generic_gallery_mono_max_solidity, side=side)
    chosen = chosen or K.choose_ink(art, sh.base, settings.generic_synth_print_visible,
                                    settings.generic_gallery_mono_max_solidity, side=side)
    refs = dict(max_chroma=settings.generic_synth_profile_max_ink_chroma,
                light_l=settings.generic_synth_profile_light_base_l, dark_l=settings.generic_synth_profile_dark_base_l)
    real_ink = R.ink_for(profile, sh.base, rng, settings.generic_synth_profile_base_dist,
                         settings.generic_synth_profile_min_contrast, settings.generic_synth_profile_min_px, **refs)
    if real_ink is not None and rng.random() < settings.generic_synth_profile_ink_share:
        # the ink this kit's real prints show in this video, as seen (lit, blurred, compressed)
        mark = P.recolour(art, real_ink, settings.generic_gallery_mono_max_solidity,
                          accent_chroma=settings.generic_synth_accent_max_chroma, base=sh.base,
                          accent_contrast=tuple(settings.generic_synth_accent_contrast))
        chosen = (mark, "profile") if mark is not None else chosen
    if chosen is None:
        return None
    wp = P.warp_print(sp, chosen[0], sh.m, out.shape[:2], rng, settings)
    if wp is None:
        return None
    x0, y0, x1, y1 = wp.box
    reg = out[y0:y1, x0:x1].copy()
    draw, light = sh.canvas[y0:y1, x0:x1], sh.light[y0:y1, x0:x1]
    cs = settings.generic_synth_print_chroma_blur
    mark = (wp.extent * draw) > 0.5
    target = _target(sh, R.stroke_px(mark) if mark.any() else 1.0, frame_sharp)
    blur = (P.match_blur(reg, wp, draw, light, target) if target is not None
            else float(rng.uniform(*settings.generic_synth_print_blur_px)))
    # within the range real prints show: a sharpness match on an odd target
    # gave 4.5 px blobs, and 0 px on motion-blurred players (review 13)
    blur = float(np.clip(blur, *settings.generic_synth_print_blur_range))
    new = P.blend(reg, wp, draw, light, blur, cs)
    strokes = (wp.extent * draw) > 0.5
    got = R.print_contrast(new, strokes, sh.region[y0:y1, x0:x1])
    if got is not None:
        ys_, xs_ = np.nonzero(strokes)
        short_ = float(min(ys_.max() - ys_.min() + 1, xs_.max() - xs_.min() + 1))
        target = R.contrast_for(profile, sh.base, short_, rng, settings.generic_synth_profile_base_dist,
                                settings.generic_synth_profile_min_px, weight=R.shape_of(strokes, strokes)[1],
                                min_contrast=settings.generic_synth_profile_min_contrast, **refs)
        if target is not None and got[0] > target:
            # no stronger than this video's real prints of about this size on such a shirt
            new = P.blend(reg, P.faded(wp, target / got[0]), draw, light, blur, cs)
            got = R.print_contrast(new, strokes, sh.region[y0:y1, x0:x1]) or got
        elif target is not None and chosen[1] == "profile" and got[0] < target:
            # nor weaker: the real ink was measured as seen (already blurred and
            # compressed once) and is blurred again here. Push it away from the
            # shirt in lightness only, and only by about what the second blur
            # takes (review 08: an unbounded RGB push made navy black and trim red
            # a red no kit shows)
            k = min(settings.generic_synth_profile_max_reink, target / max(got[0], 1e-3))
            new = P.blend(reg, P.reinked(wp, R.push_lightness(real_ink, sh.base, k)), draw, light, blur, cs)
            got = R.print_contrast(new, strokes, sh.region[y0:y1, x0:x1]) or got
    drawn = wp.extent * draw
    covered = keep_pos[y0:y1, x0:x1][drawn > 0.5]
    if covered.size and covered.mean() > 0.1:         # over a logo already placed: both would be garbled
        return None
    out[y0:y1, x0:x1] = new
    seen = wp.extent * everyone[y0:y1, x0:x1]
    if seen.sum() < 1e-6:
        return None
    visible = float(drawn.sum() / seen.sum())
    on = drawn > 0.5
    ink = float(np.linalg.norm(new[on].astype(np.float32) - reg[on].astype(np.float32), axis=1).mean()) if on.any() else 0.0
    ys, xs = np.nonzero(on if on.any() else seen > 0.3)
    if not len(xs):
        return None
    box = (float(x0 + xs.min()), float(y0 + ys.min()), float(x0 + xs.max() + 1), float(y0 + ys.max() + 1))
    short = min(box[2] - box[0], box[3] - box[1])
    at_input = short * settings.generic_synth_model_input_px / max(out.shape[:2])
    good = (visible >= settings.generic_synth_min_visible and short >= settings.generic_synth_min_box_px
            and at_input >= settings.generic_synth_min_box_input_px and ink >= settings.generic_synth_min_ink_contrast)
    foot = seen > 0.3
    if good:
        import cv2

        k = np.ones((5, 5), np.uint8)
        keep_pos[y0:y1, x0:x1] |= cv2.dilate(foot.astype(np.uint8), k).astype(bool)
    else:
        weak[y0:y1, x0:x1] |= foot
    return Label(box, "logo" if good else "weak", sp.brand, sp.slot, visible, ink,
                 round(got[0], 2) if got else 0.0, blur, chosen[1]), (x0, y0, strokes)


def _v_per_u(band: tuple[float, float], settings) -> float:
    """cm of torso width per u over cm of torso height per v, at the band's
    centre (`printing.warp_print`'s keypoint units)."""
    tw, th = settings.generic_synth_torso_cm
    v = 0.5 * (band[0] + band[1])
    return tw * (1 - v + v * settings.generic_synth_torso_hip_ratio) / th


def _lettering(out: np.ndarray, sh: Shirt, wp: P.Warped | None, frame_sharp: float | None, settings) -> None:
    """An unlabelled back number or name drawn like a print: blur matched to
    the player's real strokes of its width, colour softened like a print."""
    if wp is None:
        return
    x0, y0, x1, y1 = wp.box
    reg, draw, light = out[y0:y1, x0:x1], sh.canvas[y0:y1, x0:x1], sh.light[y0:y1, x0:x1]
    fig = (wp.extent * draw) > 0.5
    tgt = _target(sh, R.stroke_px(fig), frame_sharp) if fig.any() else frame_sharp
    b = P.match_blur(reg, wp, draw, light, tgt) if tgt else 1.0
    out[y0:y1, x0:x1] = P.blend(reg, wp, draw, light, b, settings.generic_synth_print_chroma_blur)


def number_ink(profile: R.Profile | None, base: tuple[int, int, int], rng: np.random.Generator,
               settings) -> tuple[int, int, int]:
    """Ink for a redrawn back number: a reference ink of this kit's real prints
    of number size (>= NUMBER_INK_MIN_PX), else of any reference print, else
    black or white. Small prints read lighter, blurred into the shirt (review
    11: L* 44 at 16-32 px vs 25.5 at >= 64 px; a fixed (20, 20, 20) gave
    L* 11 vs 27 real, review 10)."""
    refs = dict(max_chroma=settings.generic_synth_profile_max_ink_chroma,
                light_l=settings.generic_synth_profile_light_base_l,
                dark_l=settings.generic_synth_profile_dark_base_l)
    for min_px in (settings.generic_synth_number_ink_min_px, settings.generic_synth_profile_min_px):
        ink = R.ink_for(profile, base, rng, settings.generic_synth_profile_base_dist,
                        settings.generic_synth_profile_min_contrast, min_px, **refs)
        if ink is not None:
            return ink
    side = R.ink_side(profile, base, settings.generic_synth_profile_base_dist,
                      settings.generic_synth_profile_min_contrast, settings.generic_synth_profile_min_px,
                      settings.generic_synth_profile_max_ink_chroma)
    dark = side < 0 if side else sum(base) > 380
    return (20, 20, 20) if dark else (240, 240, 240)


def render_frame(frame: np.ndarray, people: list[Person], extra: list[np.ndarray], pack: ClubPack,
                 slots: dict[str, Slot], kit: str, logos: dict[str, list[Image.Image]],
                 rng: np.random.Generator, settings, profile: R.Profile | None = None) -> Rendered:
    """All usable players of one RGB frame: real prints erased, the club's
    printed; `extra`: masks of persons seen but not usable (ignore);
    `profile`: the video's render profile (ink colours, contrast)."""
    out = frame.copy()
    shape = frame.shape[:2]
    everyone = np.zeros(shape, bool)
    for msk in [p.mask for p in people] + list(extra):
        everyone |= msk
    shirts = [(p, analyse(frame, p, everyone, settings)) for p in people]
    all_sharp = [s for _, sh in shirts if sh for _, s, _ in sh.sharp]
    frame_sharp = float(np.median(all_sharp)) if all_sharp else None
    ign = np.zeros(shape, bool)
    keep_shirt = np.zeros(shape, bool)
    keep_pos = np.zeros(shape, bool)
    weak = np.zeros(shape, bool)
    erased = np.zeros(shape, bool)
    erased_boxes: list[tuple[int, int, int, int]] = []
    for msk in extra:
        ign |= msk
    labels: list[Label] = []
    strokes: list[tuple[int, int, np.ndarray]] = []
    for p, sh in shirts:
        if sh is None:
            ign |= p.mask
            continue
        keep_shirt |= sh.region
        ign |= unused_parts(sh, settings.generic_synth_torso_margin)
        _erase_prints(out, sh, rng, settings, erased, erased_boxes)
        if sh.torso.facing == "back" and rng.random() < settings.generic_synth_number_share:
            ink = number_ink(profile, sh.base, rng, settings)
            draws = [(P.number_print, P.NUMBER_V)]
            if rng.random() < settings.generic_synth_name_share:
                draws.append((P.name_print, P.NAME_V))
            for make, band in draws:
                _lettering(out, sh, make(ink, rng, sh.m, shape, _v_per_u(band, settings)), frame_sharp, settings)
        printed = rng.random() >= settings.generic_synth_blank_share
        surfaces = [(sh, P.layout(pack, slots, kit, sh.torso.facing, logos, rng, settings) if printed else [])]
        for panel in (M.panels(sh.person, sh.torso, settings) if settings.generic_synth_limbs else []):
            part = analyse_panel(out, sh, panel, settings)
            if part is None:
                continue
            keep_shirt |= part.region               # cleaned and drawable: no longer ignored
            _erase_prints(out, part, rng, settings, erased, erased_boxes)
            surfaces.append((part, M.layout(panel, pack, slots, kit, logos, rng, settings) if printed else []))
        for surface, prints in surfaces:
            for sp in prints:
                if (got := _print(out, surface, sp, everyone, frame_sharp, keep_pos, weak, rng, settings, profile)):
                    labels.append(got[0])
                    strokes.append(got[1])
        # erase marks where nothing is drawn: an erase must not signal a logo
        for _ in range(int(rng.poisson(settings.generic_synth_fake_erase_rate))):
            E.fake_erase(out, sh.fabric, 0.2 * sh.torso.shoulder_px, rng, keep_pos | weak,
                         settings.generic_synth_erase_texture * sh.torso.shoulder_px)
    ignore = (ign & ~keep_shirt & ~keep_pos) | ((weak | erased) & ~keep_pos)
    return Rendered(out, labels, ignore, strokes, erased_boxes)


def demote_faint(r: Rendered, frame: np.ndarray, min_contrast: float) -> Rendered:
    """`r` with each positive's contrast measured on `frame` (the image after
    the broadcast chain, what a detector sees) and the ones fainter than
    `min_contrast` (CIELAB) turned into ignore regions. The positive test of
    `_print` reads the ink before blur and compression; a print that the chain
    washes out is not a logo anyone could label (review 08: 17-32 % of
    positives were below 15)."""
    labels, ignore = [], r.ignore.copy()
    for lb, (x0, y0, st) in zip(r.labels, r.strokes):
        if lb.kind != "logo":
            labels.append(lb)
            continue
        h, w = st.shape
        got = R.print_contrast(frame[y0:y0 + h, x0:x0 + w], st, ~r.ignore[y0:y0 + h, x0:x0 + w])
        c = round(got[0], 2) if got else 0.0
        if c < min_contrast:
            bx0, by0, bx1, by1 = (int(v) for v in lb.box)
            ignore[by0:by1, bx0:bx1] = True
            labels.append(replace(lb, kind="weak", contrast=c))
        else:
            labels.append(replace(lb, contrast=c))
    return Rendered(r.frame, labels, ignore, r.strokes, r.erased)
