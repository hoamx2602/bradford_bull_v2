"""Synthetic step 1b (design/15 §2.5): how the camera sees the printed shirt.

Mechanism: on air a shirt logo is rarely seen square-on. The body leans
(tackles, players going to ground: in-plane roll), turns away from the camera
(yaw: the print is foreshortened across) and the gantry camera looks down at a
torso that may itself lean (pitch: foreshortened up-down). The detection box
stays axis-aligned, so a rolled logo's box also takes in more of what is
around it. `kit_paste` prints on a square-on patch; this module turns that
patch in 3D and projects it back:

- `sample_angles`: roll, yaw and pitch for one view. Until pose statistics of
  full matches give their real distribution (design/15 §5), the ranges are
  estimates [SL] held in Settings.
- `turn`: the printed patch, extended with its own (logo-free) fabric so the
  turn never shows an empty or mirrored-logo corner, rotated about the logo
  centre and projected with a distant camera (`focal` x the window size; near
  affine, as broadcast cameras are far from the players).
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from PIL import Image

from app.generic.synth.kit_paste import KitSample


@dataclass(frozen=True)
class ViewAngles:
    """Radians. roll: in-plane lean; yaw: turn about the body's vertical axis;
    pitch: tilt about the horizontal axis (camera elevation, torso lean)."""

    roll: float = 0.0
    yaw: float = 0.0
    pitch: float = 0.0


def sample_angles(rng: np.random.Generator, settings) -> ViewAngles:
    """One view's angles: roll mostly upright (normal, `roll_sd`), a
    `roll_wide_share` of views at any lean up to `roll_max` (players in contact
    or on the ground); yaw and pitch uniform within their maxima."""
    rmax = np.radians(settings.generic_synth_roll_max_deg)
    if rng.random() < settings.generic_synth_roll_wide_share:
        roll = float(rng.uniform(-rmax, rmax))
    else:
        roll = float(np.clip(rng.normal(0.0, np.radians(settings.generic_synth_roll_sd_deg)), -rmax, rmax))
    yaw = float(rng.uniform(-1, 1)) * np.radians(settings.generic_synth_yaw_max_deg)
    pitch = float(rng.uniform(-1, 1)) * np.radians(settings.generic_synth_pitch_max_deg)
    return ViewAngles(roll, yaw, pitch)


def homography(size: int, angles: ViewAngles, focal: float) -> np.ndarray:
    """3x3 map of a size x size window turned by `angles` about its centre and
    seen by a camera `focal` x size away; the centre stays in place."""
    import cv2

    c = size / 2.0
    f = focal * size
    cr, sr = np.cos(angles.roll), np.sin(angles.roll)
    cp, sp = np.cos(angles.pitch), np.sin(angles.pitch)
    cy, sy = np.cos(angles.yaw), np.sin(angles.yaw)
    rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rot = rz @ rx @ ry
    src = np.array([[0, 0], [size, 0], [size, size], [0, size]], np.float32)
    dst = []
    for x, y in src:
        p = rot @ np.array([x - c, y - c, 0.0])
        dst.append([c + f * p[0] / (f + p[2]), c + f * p[1] / (f + p[2])])
    return cv2.getPerspectiveTransform(src, np.array(dst, np.float32))


def turn(sample: KitSample, angles: ViewAngles, focal: float, reach: float = 1.5) -> KitSample | None:
    """`sample` seen at `angles`: a window `reach` x the logo's long side around
    its centre, filled beyond the patch with the patch's logo-free fabric
    (mirrored, so no seam), turned and projected. None if the logo vanishes."""
    import cv2

    x0, y0, x1, y1 = sample.box
    half = max(2, round(reach * max(x1 - x0, y1 - y0)))
    printed = np.asarray(sample.image, np.float32)
    h, w = sample.alpha.shape
    f_ext = np.pad(np.asarray(sample.fabric, np.float32), ((half, half), (half, half), (0, 0)),
                   mode="symmetric")
    ext = f_ext.copy()
    ext[half:half + h, half:half + w] = printed
    a_ext = np.pad(sample.alpha.astype(np.float32), half)
    cx, cy = round((x0 + x1) / 2) + half, round((y0 + y1) / 2) + half
    win = np.s_[cy - half:cy + half, cx - half:cx + half]
    m = homography(2 * half, angles, focal)
    size = (2 * half, 2 * half)

    def warp(a: np.ndarray, border: int) -> np.ndarray:
        return cv2.warpPerspective(a, m, size, flags=cv2.INTER_LINEAR, borderMode=border, borderValue=0)

    a_out = warp(a_ext[win], cv2.BORDER_CONSTANT)
    ys, xs = np.nonzero(a_out > 0.5)
    if len(xs) == 0:
        return None
    box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    return replace(sample, image=_img(warp(ext[win], cv2.BORDER_REPLICATE)), box=box, alpha=a_out,
                   fabric=_img(warp(f_ext[win], cv2.BORDER_REPLICATE)))


def _img(a: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
