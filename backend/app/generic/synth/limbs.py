"""Synthetic step 2 (design/16 §2.9): the parts of the kit below and beside the
torso (shorts, sleeves, socks) as panels a logo can be printed on.

Mechanism: a detector learns where logos are from where its positives are. With
prints on the torso only, shorts, sleeves and socks held either nothing or
ignore regions, so a model never learnt a logo there. Each panel is a quad from
the pose keypoints (viewer-sided, like the torso quad: top-left, top-right,
bottom-right, bottom-left), so the torso's erase and print code applies to it
unchanged.

Zones are the viewer-sided ids of the league's slot anchors
(pipeline/bodyzones); `ZONE_UV` places each in its panel.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from app.generic.registry.schema import ClubPack, Slot
from app.generic.synth import printing as P
from app.generic.synth.people import L_ELB, L_SHO, L_WRI, R_ELB, R_SHO, R_WRI, Person, Torso

L_KNE, R_KNE, L_ANK, R_ANK = 13, 14, 15, 16          # COCO-17
WRISTS = ((L_ELB, L_WRI), (R_ELB, R_WRI))
GARMENTS = ("shorts", "shirt", "socks")               # "shirt" here = the sleeves

# zone -> (u, v) in its panel. u: viewer-left 0 .. 1; v: top 0 .. 1.
ZONE_UV = {
    "shorts": {"shorts-front-l": (0.27, 0.6), "shorts-front-r": (0.73, 0.6), "shorts-back": (0.5, 0.2),
               "shorts-leg-l": (0.27, 0.68), "shorts-leg-r": (0.73, 0.68)},
    "sleeve-l": {"shoulder-l": (0.5, 0.25), "sleeve-l": (0.5, 0.65)},
    "sleeve-r": {"shoulder-r": (0.5, 0.25), "sleeve-r": (0.5, 0.65)},
    "sock-l": {"sock-l": (0.5, 0.35)},
    "sock-r": {"sock-r": (0.5, 0.35)},
}
SOCK_LOWER_V = 0.75                                   # slots named *_lower sit above the boot


@dataclass(frozen=True)
class Panel:
    name: str                      # "shorts", "sleeve-l", "sleeve-r", "sock-l", "sock-r" (viewer side)
    garment: str                   # the slot garment it carries
    quad: np.ndarray               # (4, 2) float32, image px
    size_cm: tuple[float, float]   # width, height of the quad on the body
    facing: str


def _pt(person: Person, i: int, conf: float) -> np.ndarray | None:
    x, y, c = person.kpts[i]
    return np.array([x, y], np.float64) if c >= conf else None


def _strip(a: np.ndarray, b: np.ndarray, start: float, end: float, half: float) -> np.ndarray | None:
    """A quad along the limb a -> b from `start` to `end` (shares of its
    length), `half` px to each side; top is the `a` end."""
    d = b - a
    n = float(np.linalg.norm(d))
    if n < 1.0:
        return None
    side = np.array([d[1], -d[0]]) / n * half         # image +x for a limb hanging down
    top, bottom = a + start * d, a + end * d
    return np.stack([top - side, top + side, bottom + side, bottom - side]).astype(np.float32)


def _shorts(person: Person, t: Torso, conf: float) -> np.ndarray | None:
    knees = [_pt(person, i, conf) for i in (L_KNE, R_KNE)]
    if any(k is None for k in knees):
        return None
    kl, kr = sorted(knees, key=lambda p: p[0])        # COCO leg sides are unreliable: order by x
    hr, hl = np.asarray(t.quad[2], np.float64), np.asarray(t.quad[3], np.float64)
    top = (hl + hr) / 2
    across = hr - hl
    width = float(np.linalg.norm(across))
    across = across / width if width > 1.0 else np.array([1.0, 0.0])
    # hip keypoints sit inside the body, and a side view brings them together
    half = max(0.9 * width, 0.45 * t.shoulder_px)
    hem = top + 0.75 * ((kl + kr) / 2 - top)          # rugby shorts end above the knee
    if hem[1] <= top[1] + 0.2 * t.shoulder_px:        # lying or folded up: no usable panel
        return None
    half_hem = max(half, 0.75 * float(np.linalg.norm(kr - kl)) / 2 + 0.2 * t.shoulder_px)
    return np.stack([top - across * half, top + across * half,
                     hem + across * half_hem, hem - across * half_hem]).astype(np.float32)


def hands(person: Person, shape: tuple[int, int], radius: float, kp_conf: float = 0.3) -> np.ndarray:
    """Discs just past each wrist: the arm capsules stop at the wrist, and a
    hand resting on the shorts must not be printed on."""
    import cv2

    out = np.zeros(shape, np.uint8)
    for elbow, wrist in WRISTS:
        w = _pt(person, wrist, kp_conf)
        if w is None:
            continue
        e = _pt(person, elbow, kp_conf)
        if e is not None and (n := float(np.linalg.norm(w - e))) > 1.0:
            w = w + (w - e) / n * radius * 0.6
        cv2.circle(out, (int(round(w[0])), int(round(w[1]))), max(1, round(radius)), 1, -1)
    return out.astype(bool)


def enclosed(fabric: np.ndarray, gap_px: int) -> np.ndarray:
    """`fabric` with gaps narrower than `gap_px` and its holes filled."""
    import cv2

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(1, gap_px) | 1,) * 2)
    closed = cv2.morphologyEx(np.pad(fabric.astype(np.uint8), gap_px + 1), cv2.MORPH_CLOSE, k)
    closed = closed[gap_px + 1:-(gap_px + 1), gap_px + 1:-(gap_px + 1)]
    flood = np.pad(closed, 1)
    cv2.floodFill(flood, None, (0, 0), 2)
    return flood[1:-1, 1:-1] != 2


def panels(person: Person, t: Torso, settings, kp_conf: float = 0.3) -> list[Panel]:
    """The panels of one player whose joints are seen."""
    out = []
    quad = _shorts(person, t, kp_conf)
    if quad is not None:
        out.append(Panel("shorts", "shorts", quad, tuple(settings.generic_synth_shorts_cm), t.facing))
    wearer_left, wearer_right = (L_SHO, L_ELB, L_KNE, L_ANK), (R_SHO, R_ELB, R_KNE, R_ANK)
    viewer_left = wearer_right if t.facing == "front" else wearer_left
    viewer_right = wearer_left if t.facing == "front" else wearer_right
    for side, (sho, elb, _, _) in (("l", viewer_left), ("r", viewer_right)):
        a, b = _pt(person, sho, kp_conf), _pt(person, elb, kp_conf)
        if a is None or b is None:
            continue
        quad = _strip(a, b, 0.0, 0.8, settings.generic_synth_sleeve_half_width * t.shoulder_px)
        if quad is not None:
            out.append(Panel(f"sleeve-{side}", "shirt", quad, tuple(settings.generic_synth_sleeve_cm), t.facing))
    legs = [(k, a) for k, a in ((_pt(person, L_KNE, kp_conf), _pt(person, L_ANK, kp_conf)),
                                (_pt(person, R_KNE, kp_conf), _pt(person, R_ANK, kp_conf)))
            if k is not None and a is not None]
    for i, (knee, ankle) in enumerate(sorted(legs, key=lambda leg: leg[0][0])):
        side = ("l" if i == 0 else "r") if len(legs) == 2 else ("l" if knee[0] < t.quad[:, 0].mean() else "r")
        quad = _strip(knee, ankle, 0.1, 0.8, settings.generic_synth_sock_half_width * t.shoulder_px)
        if quad is not None:
            out.append(Panel(f"sock-{side}", "socks", quad, tuple(settings.generic_synth_sock_cm), t.facing))
    return out


def layout(panel: Panel, pack: ClubPack, slots: dict[str, Slot], kit: str,
           logos: dict[str, list[Image.Image]], rng: np.random.Generator, settings) -> list[P.SlotPrint]:
    """The club's prints on `panel`; with share `layout_shuffle` the slot shows
    another of the club's brands, so a place never implies a brand."""
    zones = ZONE_UV[panel.name]
    drawable = [k for k in sorted(logos) if logos[k]]
    lo, hi = settings.generic_synth_slot_fill
    j = settings.generic_synth_slot_jitter
    out = []
    for key, brand in sorted(pack.brands.items()):
        for sid in brand.slots.get(kit, []):
            slot = slots.get(sid)
            if slot is None or slot.garment != panel.garment or not slot.max_area_cm2 or not logos.get(key):
                continue
            zone = next((z for z in slot.anchors.get(panel.facing, []) if z in zones), None)
            if zone is None:
                continue
            u, v = zones[zone]
            if panel.garment == "socks" and sid.endswith("_lower"):
                v = SOCK_LOWER_V
            who = drawable[int(rng.integers(len(drawable)))] if rng.random() < settings.generic_synth_layout_shuffle else key
            arts = logos[who]
            out.append(P.SlotPrint(who, sid, arts[int(rng.integers(len(arts)))],
                                   (u + float(rng.uniform(-j, j)), v + float(rng.uniform(-j, j) / 2)),
                                   slot.max_area_cm2 * float(rng.uniform(lo, hi)), panel.size_cm))
    return out
