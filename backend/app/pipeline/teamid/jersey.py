"""Jersey-region extraction — which pixels belong to a player's shirt.

The reference builder (scripts/build_team_refs.py) and the runtime tracker
MUST look at the same pixels, so this is the single place that decides it.

Per detection:
    1. Locate the shirt — from shoulder/hip keypoints when they are available,
       otherwise the upper-body band of the bbox (SHIRT_TOP .. SHIRT_BOTTOM).
    2. Drop grass-green and skin pixels.
Returns the crop (BGR) plus a boolean mask of kept shirt pixels — used both for
the colour histogram and to black out the background before SigLIP.
"""
from __future__ import annotations

import cv2
import numpy as np

# Upper-body band of the bbox (skip head, stop before shorts). The FULL bbox
# width is intentional: rugby shirts carry big white numbers in the centre of
# the back, so centre-only sampling skews dark kits bright — sleeves and sides
# balance it out.
SHIRT_TOP = 0.15
SHIRT_BOTTOM = 0.45

# Minimum shirt pixels for a feature to be considered reliable.
MIN_SHIRT_PX = 25

# COCO pose keypoints (same indices as pipeline.bodyseg_yolo).
L_SHO, R_SHO, L_HIP, R_HIP = 5, 6, 11, 12
KP_CONF = 0.3

# Shoulder-to-hip width is narrower than the shirt; widen towards the sleeves.
TORSO_X_PAD = 0.18

# Head keypoints (nose, eyes, ears) — used only to tell which way the torso
# hangs when the hips are out of frame.
HEAD_KPS = (0, 1, 2, 3, 4)
# Shoulder-to-hip distance as a multiple of shoulder width, for the same case.
TORSO_H_PER_SHOULDER_W = 1.5


def _green_mask(region_bgr: np.ndarray) -> np.ndarray:
    """Grass-green pixels (OpenCV HSV: H in [30,90], S > 40)."""
    hsv = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2HSV)
    h, s = hsv[:, :, 0], hsv[:, :, 1]
    return (h >= 30) & (h <= 90) & (s > 40)


def _skin_mask(region_bgr: np.ndarray) -> np.ndarray:
    """Skin pixels via YCrCb thresholds (face / arms)."""
    ycrcb = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2YCrCb)
    cr, cb = ycrcb[:, :, 1], ycrcb[:, :, 2]
    # Bradford's saturated red/yellow chevrons also fall in the broad YCrCb
    # skin box. Preserve those kit colours instead of erasing the identity cue.
    sat = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2HSV)[:, :, 1]
    return (cr >= 133) & (cr <= 173) & (cb >= 77) & (cb <= 127) & (sat < 140)


def box_iou(b1, b2) -> float:
    xa, ya = max(b1[0], b2[0]), max(b1[1], b2[1])
    xb, yb = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0.0, xb - xa) * max(0.0, yb - ya)
    if inter <= 0:
        return 0.0
    a1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    a2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    return float(inter / (a1 + a2 - inter + 1e-6))


def boxes_contested(boxes, iou_thr: float = 0.40) -> list[bool]:
    """Per-box flag: True when another person box overlaps it heavily — the
    jersey band there mixes two players' kits (tackles, mauls)."""
    n = len(boxes)
    out = [False] * n
    for i in range(n):
        for j in range(i + 1, n):
            if box_iou(boxes[i], boxes[j]) > iou_thr:
                out[i] = out[j] = True
    return out


def box_trustworthy(box, frame_h: int) -> bool:
    """False when the bbox cannot contain a readable jersey band.

    A box clipped at the TOP of the frame has lost head+shoulders, so the
    "shirt band" of what remains is some other body part (a touchline
    official's trousers classified an entire track wrong this way). Squat
    boxes (h/w too low) are partial bodies or merged players. Bottom/side
    clipping is fine — the band sits in the upper-centre of the box.
    """
    x1, y1, x2, y2 = (float(v) for v in box)
    w, h = x2 - x1, y2 - y1
    if y1 <= 2:                      # clipped at frame top
        return False
    if h < 28 or w < 8:              # too small to read a kit colour
        return False
    return h / max(w, 1.0) >= 1.15   # upright-person aspect


def _shoulders_only_torso(kpts, sho):
    """Estimate the shirt quad from both shoulders when the hips are missing.

    Extreme close-ups frame players from the chest up: the hips are gone while
    both shoulders stay crisp. Shoulder width fixes the scale. The direction is
    perpendicular to the shoulder line and points away from the head, so a
    player leaning into a tackle is not projected upwards into the grass.
    Needs BOTH shoulders — one shoulder gives no width, hence no scale.
    """
    if len(sho) < 2:
        return None
    ax, ay = float(sho[0][0]), float(sho[0][1])
    bx, by = float(sho[1][0]), float(sho[1][1])
    width = float(np.hypot(bx - ax, by - ay))
    if width < 4:
        return None

    px, py = -(by - ay) / width, (bx - ax) / width      # unit normal
    head = [kpts[i] for i in HEAD_KPS if kpts[i][2] >= KP_CONF]
    if head:
        hx = float(np.mean([p[0] for p in head]))
        hy = float(np.mean([p[1] for p in head]))
        mx, my = (ax + bx) / 2, (ay + by) / 2
        if (mx - hx) * px + (my - hy) * py < 0:
            px, py = -px, -py
    elif py < 0:
        px, py = -px, -py                                # no head: assume downward

    h = TORSO_H_PER_SHOULDER_W * width
    xs = (ax, bx, ax + px * h, bx + px * h)
    ys = (ay, by, ay + py * h, by + py * h)
    return min(xs), min(ys), max(xs), max(ys)


def torso_box_from_keypoints(kpts, frame_shape) -> tuple[int, int, int, int] | None:
    """Shirt box from one person's shoulder/hip keypoints, or None.

    The bbox band assumes a whole upright player, which broadcast close-ups
    rarely give: a box clipped at the frame top puts the band on shorts or
    grass, so box_trustworthy() has to reject it outright. Keypoints say where
    the shirt actually is, so those frames stay usable. Shoulders + hips bound the
    shirt directly; with both shoulders alone the extent is estimated from
    shoulder width (see _shoulders_only_torso). One shoulder and no hip gives
    no scale, so it abstains — a wrong crop votes as hard as a right one.
    """
    if kpts is None or len(kpts) <= R_HIP:
        return None
    H, W = frame_shape[:2]
    have = {i: kpts[i] for i in (L_SHO, R_SHO, L_HIP, R_HIP) if kpts[i][2] >= KP_CONF}
    sho = [have[i] for i in (L_SHO, R_SHO) if i in have]
    hip = [have[i] for i in (L_HIP, R_HIP) if i in have]

    if sho and hip:
        y1, y2 = min(p[1] for p in sho), max(p[1] for p in hip)
        xs = [p[0] for p in sho + hip]
        x1, x2 = min(xs), max(xs)
    else:
        est = _shoulders_only_torso(kpts, sho)
        if est is None:
            return None
        x1, y1, x2, y2 = est

    pad = TORSO_X_PAD * max(x2 - x1, 1.0)
    x1, x2 = int(x1 - pad), int(x2 + pad)
    x1, y1 = max(0, x1), max(0, int(y1))
    x2, y2 = min(W, x2), min(H, int(y2))
    if x2 - x1 < 3 or y2 - y1 < 6:
        return None
    return x1, y1, x2, y2


def match_pose_boxes(boxes, pose_boxes, threshold: float = 0.3) -> dict[int, int]:
    """One-to-one box -> pose association; a tackle must not reuse a skeleton."""
    pairs = sorted(((box_iou(b, p), i, j) for i, b in enumerate(boxes)
                    for j, p in enumerate(pose_boxes)), reverse=True)
    matches: dict[int, int] = {}
    used: set[int] = set()
    for score, i, j in pairs:
        if score >= threshold and i not in matches and j not in used:
            matches[i] = j
            used.add(j)
    return matches


def get_jersey_region(frame_bgr: np.ndarray, box, kpts=None,
                      ) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Extract the shirt crop and a bool mask of kept shirt pixels.

    With `kpts` (one person's COCO keypoints) the crop follows the shoulders
    and hips; without them it falls back to the bbox band.

    Returns (region_bgr, pixel_mask) or (None, None) if the crop is degenerate.
    """
    H, W = frame_bgr.shape[:2]
    torso = torso_box_from_keypoints(kpts, frame_bgr.shape)
    if torso is not None:
        sx1, sy1, sx2, sy2 = torso
    else:
        x1, y1, x2, y2 = (int(v) for v in box)
        x1, x2 = max(0, x1), min(W, x2)
        y1, y2 = max(0, y1), min(H, y2)
        if x2 - x1 < 3 or y2 - y1 < 6:
            return None, None

        h = y2 - y1
        sy1 = y1 + int(SHIRT_TOP * h)
        sy2 = y1 + int(SHIRT_BOTTOM * h)
        if sy2 <= sy1 + 4:
            return None, None
        sx1, sx2 = x1, x2

    region = frame_bgr[sy1:sy2, sx1:sx2]
    if region.size == 0:
        return None, None

    keep = ~_green_mask(region) & ~_skin_mask(region)

    # Fallbacks so we never return an all-False mask on a real player.
    if keep.sum() < MIN_SHIRT_PX:
        alt = ~_green_mask(region)  # drop only grass
        keep = alt if alt.sum() >= MIN_SHIRT_PX else np.ones(region.shape[:2], dtype=bool)

    return region, keep


def jersey_quality(region_bgr: np.ndarray | None, pixel_mask: np.ndarray | None) -> float:
    """Soft reliability weight in [0.2, 1.0] for one shirt crop.

    Combines shirt-pixel coverage with sharpness (variance of Laplacian).
    Used to weight temporal votes and to filter reference crops.
    """
    if region_bgr is None or pixel_mask is None or region_bgr.size == 0:
        return 0.0
    coverage = float(pixel_mask.mean())
    gray = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2GRAY)
    sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    q_cov = min(coverage / 0.25, 1.0)
    q_sharp = min(sharp / 150.0, 1.0)
    return 0.2 + 0.8 * q_cov * q_sharp


def bradford_home_evidence(region_bgr: np.ndarray | None,
                           center_only: bool = True) -> str | None:
    """Conservative colour evidence for the configured white/red/yellow kit.

    `center_only` trims to the middle 60% to drop exposed arms — right for the
    bbox band, which is as wide as the whole player. Pass False for a crop that
    is already bounded by the shoulders: there the trim instead cuts away the
    red/yellow chevron at the sleeves and leaves the big dark player number in
    the middle, so a white kit reads as neither warm nor bright and this
    abstains on a perfectly readable shirt. Saturation distinguishes
    shaded white fabric from Hull's cyan/purple and green officials; brightness
    alone cannot. None means abstain, not opponent. Not used for away kits.
    """
    if region_bgr is None or region_bgr.shape[1] < 8:
        return None
    # A dark shirt is not this kit. Without this rule the evidence had no way
    # to say "opponent" for a black kit: York's black-with-yellow-trim reads as
    # neutral + warm, so it abstained most frames and occasionally voted
    # TARGET -- and with no counter-votes at all, one stray vote made a York
    # player Bradford with full margin. Measured on 770 pose-located crops from
    # two matches: every crop with >=40% near-black pixels was a York shirt;
    # Bradford's darkest (night, large black number) sat at ~27%. Measured over
    # the WHOLE crop on purpose -- the centre of a Bradford back is the number.
    # No "little white" condition: York's backs carry big white numbers (15-17%
    # white), and such a guard exempted exactly the players who were leaking.
    v_full = cv2.cvtColor(region_bgr, cv2.COLOR_BGR2HSV)[:, :, 2]
    if float((v_full < 50).mean()) >= .40:
        return "other"
    w = region_bgr.shape[1]
    sub = (region_bgr[:, int(.2*w):max(int(.8*w), int(.2*w)+1)] if center_only
           else region_bgr)
    hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    warm = float((((h < 30) | (h > 170)) & (s > 140)).mean())
    cool = float(((h >= 90) & (h <= 160) & (s > 90)).mean())
    green = float(((h > 30) & (h < 90) & (s > 80)).mean())
    neutral = float((s < 90).mean())
    # Mixed warm/cool patches can be two overlapping players. Do not let a
    # neighbour's purple shirt cast an opponent vote for a Bradford player.
    if (green > .55 and warm < .02 and neutral < .30) or (cool > .25 and warm < .025):
        return "other"
    if cool < .12 and green < .20 and (
        (warm > .035 and neutral > .30)
        or (neutral > .75 and float(v.mean()) > 115)
    ):
        return "target"
    return None
