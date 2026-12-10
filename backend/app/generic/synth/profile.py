"""Synthetic step 2 (design/16 §2.8): a render profile measured on the footage
itself, label-free, so drawn prints take the look of that video's real ones.

Mechanism: fixed ranges (CRF 23-33, black or white ink, full-strength ink)
describe no video in particular. A detector trained on prints that are darker,
bolder or cleaner than the kit prints of the match it runs on learns that
look and misses the real ones (review 07: drawn prints 1.40x the contrast of
real ones; an old detector recognised 14/39 redrawn logos, 39/39 originals).
Everything here is measured on unlabelled frames of the same video:

- `calibrate_crf`: the encoder quality whose bits on the video's own keyframes
  match the bits the video spent on them (ffprobe packet sizes), so a drawn
  print goes through about as much compression as the footage did. The
  decoded keyframe has already lost detail, so this leans towards a lower CRF
  (milder) than the source's.
- `measure_prints`: for every real print found on a used shirt (the ones
  erased anyway, frame_render.analyse): the shirt's base colour, the ink
  colour, the print's contrast against the fabric around it (`print_contrast`,
  the same measure the generator then applies to its own prints) and size.

Which ink a club prints on which shirt colour, and how strongly it reads
after the broadcast chain, then come from `ink_for` and `contrast_for`.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class PrintStat:
    base: tuple[int, int, int]
    ink: tuple[int, int, int]
    contrast: float          # CIELAB distance ink core vs fabric ring
    short_px: float
    fill: float = 1.0        # stroke pixels / filled print outline
    weight: float = 1.0      # stroke width / short side of the print


@dataclass
class Profile:
    video: str
    width: int = 0
    height: int = 0
    fps: float = 0.0
    codec: str = ""
    crf: list[int] = field(default_factory=list)    # per calibrated keyframe
    prints: list[PrintStat] = field(default_factory=list)
    frames: int = 0
    shirts: int = 0

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=1))

    @classmethod
    def load(cls, path: Path) -> Profile:
        d = json.loads(path.read_text())
        d["prints"] = [PrintStat(**(p | {"base": tuple(p["base"]), "ink": tuple(p["ink"])})) for p in d["prints"]]
        return cls(**d)


def _lab(rgb: np.ndarray) -> np.ndarray:
    """(N, 3) RGB -> CIELAB with L in 0-100 (OpenCV 8-bit Lab rescaled)."""
    import cv2

    lab = cv2.cvtColor(np.asarray(rgb, np.uint8).reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3)
    lab = lab.astype(np.float32)
    lab[:, 0] *= 100 / 255
    return lab


def rgb_from_lab(lab: np.ndarray) -> np.ndarray:
    """Inverse of `_lab`: (N, 3) CIELAB (L 0-100) -> uint8 RGB."""
    import cv2

    q = np.asarray(lab, np.float32).reshape(-1, 3).copy()
    q[:, 0] *= 255 / 100
    q = np.clip(np.round(q), 0, 255).astype(np.uint8)
    return cv2.cvtColor(q.reshape(-1, 1, 3), cv2.COLOR_LAB2RGB).reshape(-1, 3)


def push_lightness(ink: tuple[int, int, int], base: tuple[int, int, int], k: float) -> tuple[int, int, int]:
    """`ink` moved `k` times as far from `base` in lightness only (its hue and
    chroma kept): a print that reads weaker gets darker or lighter, never a
    new, more saturated colour (review 08: pushing all of RGB turned navy into
    black and trim red into a red no kit shows)."""
    i, b = _lab(np.array([ink]))[0], _lab(np.array([base]))[0]
    i[0] = np.clip(b[0] + (i[0] - b[0]) * k, 0, 100)
    return tuple(int(v) for v in rgb_from_lab(i[None])[0])  # type: ignore[return-value]


def stroke_px(strokes: np.ndarray) -> float:
    """Stroke width in px: twice the median distance to the background along
    the stroke skeleton (1.0 for an empty or skeleton-free mask)."""
    import cv2
    from skimage.morphology import skeletonize

    if not strokes.any():
        return 1.0
    sk = skeletonize(strokes)
    if not sk.any():
        return 1.0
    dt = cv2.distanceTransform(np.pad(strokes, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    return float(2 * np.median(dt[sk]))


def shape_of(strokes: np.ndarray, group: np.ndarray) -> tuple[float, float]:
    """(fill, weight) of a print: stroke pixels / its filled outline, and
    stroke width (twice the median distance to the background along the
    stroke skeleton) / the outline's short side."""
    from skimage.morphology import skeletonize

    ys, xs = np.nonzero(group)
    if not len(ys) or not strokes.any():
        return 1.0, 1.0
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    st = strokes[y0:y1, x0:x1]
    fill = float(st.sum() / group[y0:y1, x0:x1].sum())
    if not skeletonize(st).any():
        return fill, 1.0
    return fill, stroke_px(st) / min(y1 - y0, x1 - x0)


def plausible(q: PrintStat, light_l: float, dark_l: float) -> bool:
    """Not a highlight or a shadow of the fabric: on a light shirt (base L* >=
    `light_l`) a print is darker than the shirt, on a dark one (<= `dark_l`)
    lighter (review 09: 11 % of the reference inks on light kits were lighter
    than the shirt, and drew a white-on-white mark)."""
    li, lb = _lab(np.array([q.ink, q.base]))[:, 0]
    return not ((lb >= light_l and li > lb) or (lb <= dark_l and li < lb))


def neutral(q: PrintStat, max_chroma: float) -> bool:
    """A real print whose ink, as seen, has CIELAB chroma <= `max_chroma`
    (navy, charcoal, white). Coloured patches on a shirt cannot be told apart
    label-free: a sponsor's red ink or a piece of red kit trim cut off by an
    arm, a fold or a highlight of an amber shirt (review 08: on white kits 44 %
    of the reference inks were trim red, on amber kits 83 % shades of the
    fabric; a shape test did not separate them). The video's neutral inks are
    the reliable part; coloured inks come from the logo's own artwork."""
    lab = _lab(np.array([q.ink]))[0]
    return float(np.hypot(lab[1] - 128, lab[2] - 128)) <= max_chroma


def print_contrast(frame: np.ndarray, strokes: np.ndarray, region: np.ndarray,
                   ring_px: int = 4) -> tuple[float, tuple[int, int, int]] | None:
    """How strongly a print reads against its fabric: CIELAB distance between
    the core of its strokes (the half of stroke pixels farthest from the
    fabric, so soft edges do not count) and the fabric in a ring around it
    (inside `region`). Also returns the core's colour (the ink as seen)."""
    import cv2

    if strokes.sum() < 6:
        return None
    k = np.ones((2 * ring_px + 1, 2 * ring_px + 1), np.uint8)
    near = cv2.dilate(strokes.astype(np.uint8), k).astype(bool)
    ring = near & ~cv2.dilate(strokes.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & region
    if ring.sum() < 6:
        return None
    fab = np.median(_lab(frame[ring]), axis=0)
    lab = _lab(frame[strokes])
    d = np.linalg.norm(lab - fab, axis=1)
    core = d >= np.median(d)
    ink = np.median(frame[strokes][core], axis=0)
    return float(np.median(d[core])), tuple(int(v) for v in ink)


def measure_prints(frame: np.ndarray, shirts) -> list[PrintStat]:
    """PrintStat for each real print on the used shirts of one RGB frame
    (`shirts`: frame_render.Shirt)."""
    out = []
    for sh in shirts:
        for pm in sh.prints:
            strokes = pm & ~sh.fabric
            got = print_contrast(frame, strokes, sh.region)
            if got is None:
                continue
            ys, xs = np.nonzero(pm)
            fill, weight = shape_of(strokes, pm)
            out.append(PrintStat(sh.base, got[1], round(got[0], 2),
                                 float(min(ys.max() - ys.min() + 1, xs.max() - xs.min() + 1)),
                                 round(fill, 3), round(weight, 3)))
    return out


def _near_base(p: Profile, base: tuple[int, int, int], max_dist: float) -> list[PrintStat]:
    if not p.prints:
        return []
    labs = _lab(np.array([q.base for q in p.prints]))
    d = np.linalg.norm(labs - _lab(np.array([base]))[0], axis=1)
    return [q for q, dd in zip(p.prints, d) if dd < max_dist]


def ink_side(p: Profile | None, base: tuple[int, int, int], max_dist: float, min_contrast: float,
             min_px: float, max_chroma: float = 255.0, min_share: float = 0.6) -> int:
    """Which side of the shirt's lightness this video's real prints sit on, on
    shirts of `base` colour: -1 darker, +1 lighter, 0 unknown or mixed (no
    side holds `min_share` of the reference prints). On mid-tone shirts (a
    white kit in shadow, red, orange) the lightness alone does not say it, and
    white numbers and marks were drawn on white shirts in shade (review 12)."""
    if p is None:
        return 0
    near = [q for q in _near_base(p, base, max_dist)
            if q.contrast >= min_contrast and q.short_px >= min_px and neutral(q, max_chroma)]
    if not near:
        return 0
    li = _lab(np.array([q.ink for q in near]))[:, 0]
    lb = _lab(np.array([q.base for q in near]))[:, 0]
    dark = float(np.mean(li < lb))
    return -1 if dark >= min_share else 1 if 1 - dark >= min_share else 0


def _on_side(q: PrintStat, side: int) -> bool:
    li, lb = _lab(np.array([q.ink, q.base]))[:, 0]
    return side == 0 or (li < lb) == (side < 0)


def ink_for(p: Profile | None, base: tuple[int, int, int], rng: np.random.Generator,
            max_dist: float, min_contrast: float, min_px: float,
            max_chroma: float = 255.0, light_l: float = 101.0, dark_l: float = -1.0) -> tuple[int, int, int] | None:
    """An ink colour this video's real prints show on shirts of `base` colour
    (sampled, so a kit's two or three inks keep their shares), or None. Only
    prints at least `min_px` across (smaller "prints" are mostly folds,
    shadows and stripe edges: review 07) and `neutral` (review 08), on the
    side of the shirt's lightness most of them take (`ink_side`)."""
    if p is None:
        return None
    side = ink_side(p, base, max_dist, min_contrast, min_px, max_chroma)
    cands = [q.ink for q in _near_base(p, base, max_dist)
             if q.contrast >= min_contrast and q.short_px >= min_px and neutral(q, max_chroma)
             and plausible(q, light_l, dark_l) and _on_side(q, side)]
    return cands[int(rng.integers(len(cands)))] if cands else None


def contrast_for(p: Profile | None, base: tuple[int, int, int], short_px: float,
                 rng: np.random.Generator, max_dist: float, min_px: float,
                 max_chroma: float = 255.0, weight: float | None = None, min_contrast: float = 0.0,
                 light_l: float = 101.0, dark_l: float = -1.0) -> float | None:
    """A contrast this video's real prints of about this size (x0.5-2, and at
    least `min_px` across, as in `ink_for`) show on shirts of `base` colour,
    or None; only prints `ink_for` would take as references, including its
    contrast floor (review 09: without it 27-37 % of the targets were under
    15 Lab, and those prints were faded and then dropped). With `weight`
    (the drawn mark's stroke weight), prints of about
    that weight (x0.6-1.6) are preferred: thin lettering reads fainter than
    bold lettering of the same size (review 08: real top_notch 22 Lab, klg 36)."""
    if p is None:
        return None
    side = ink_side(p, base, max_dist, min_contrast, min_px, max_chroma)
    near = [q for q in _near_base(p, base, max_dist) if q.short_px >= min_px and q.contrast >= min_contrast
            and neutral(q, max_chroma) and plausible(q, light_l, dark_l) and _on_side(q, side)]
    ref = max(short_px, min_px)
    sized = [q for q in near if 0.5 * ref <= q.short_px <= 2 * ref] or near
    if weight is not None:
        sized = [q for q in sized if 0.6 * weight <= q.weight <= 1.6 * weight] or sized
    return float(sized[int(rng.integers(len(sized)))].contrast) if sized else None


# ---- compression -------------------------------------------------------------------------

def probe(video: Path, ffprobe: str | None = None) -> tuple[dict, list[tuple[float, int]]]:
    """Stream info and the keyframes' (time s, bytes), from ffprobe."""
    exe = ffprobe or shutil.which("ffprobe")
    if exe is None:
        raise FileNotFoundError("ffprobe not found")
    out = subprocess.run([exe, "-v", "error", "-select_streams", "v:0",
                          "-show_entries", "stream=codec_name,width,height,avg_frame_rate",
                          "-show_entries", "packet=pts_time,size,flags", "-of", "json", str(video)],
                         capture_output=True, check=True, text=True).stdout
    d = json.loads(out)
    st = d["streams"][0]
    num, den = (int(v) for v in st.get("avg_frame_rate", "0/1").split("/"))
    info = {"codec": st.get("codec_name", ""), "width": int(st["width"]), "height": int(st["height"]),
            "fps": num / den if den else 0.0}
    keys = [(float(pk["pts_time"]), int(pk["size"])) for pk in d.get("packets", [])
            if "K" in pk.get("flags", "") and "pts_time" in pk]
    return info, keys


def h264_bytes(frame: np.ndarray, crf: int, ffmpeg: str | None = None) -> int:
    """Bytes libx264 spends on `frame` alone (an intra frame), with the same
    settings as degrade.h264."""
    exe = ffmpeg or shutil.which("ffmpeg")
    if exe is None:
        raise FileNotFoundError("ffmpeg not found")
    h, w = frame.shape[:2]
    enc = subprocess.run([exe, "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                          "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
                          "-pix_fmt", "yuv420p", "-f", "h264", "-"],
                         input=np.ascontiguousarray(frame, np.uint8).tobytes(), capture_output=True, check=True)
    return len(enc.stdout)


def calibrate_crf(frame: np.ndarray, target_bytes: int, grid: tuple[int, ...] = tuple(range(14, 46, 2)),
                  encode=h264_bytes) -> int:
    """The CRF on `grid` whose intra-frame size for `frame` is nearest (in log
    size) to `target_bytes`."""
    sizes = np.array([encode(frame, c) for c in grid], np.float64)
    return int(grid[int(np.argmin(np.abs(np.log(np.maximum(sizes, 1)) - np.log(max(target_bytes, 1)))))])


def build(video: Path, frames, detect, settings) -> Profile:
    """The profile of one video: CRF from up to `profile_keyframes` keyframes,
    real prints from `frames` ((index, BGR) pairs) whose persons `detect(bgr)`
    returns as (people, extra)."""
    import cv2

    from app.generic.synth import frame_render as F

    info, keys = probe(video)
    p = Profile(video.name, info["width"], info["height"], info["fps"], info["codec"])
    if shutil.which("ffmpeg") and keys and info["fps"]:
        cap = cv2.VideoCapture(str(video))
        step = max(1, len(keys) // settings.generic_synth_profile_keyframes)
        for t, size in keys[::step][:settings.generic_synth_profile_keyframes]:
            cap.set(cv2.CAP_PROP_POS_FRAMES, round(t * info["fps"]))
            ok, bgr = cap.read()
            if ok and bgr.shape[0] % 2 == 0 and bgr.shape[1] % 2 == 0:
                p.crf.append(calibrate_crf(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), size))
        cap.release()
    for _, bgr in frames:
        ppl, extra = detect(bgr)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        everyone = np.zeros(rgb.shape[:2], bool)
        for m in [q.mask for q in ppl] + list(extra):
            everyone |= m
        shirts = [sh for q in ppl if (sh := F.analyse(rgb, q, everyone, settings)) is not None]
        p.prints += measure_prints(rgb, shirts)
        p.frames += 1
        p.shirts += len(shirts)
    return p


def contrast_by_size(rows: list[tuple[float, float]]) -> dict:
    """Median contrast and count per short-side bucket (realism.BUCKETS) of
    (short_px, contrast) rows: real prints of a profile vs drawn ones after the
    broadcast chain. Label-free; the same video, so a consistency check of the
    calibration, not evidence about other videos."""
    from app.generic.synth.realism import BUCKETS

    out = {}
    for lo, hi in BUCKETS:
        v = [c for s, c in rows if lo <= s < hi]
        key = f"{lo}-{hi if hi < 10000 else ''}"
        out[key] = {"n": len(v), "contrast": round(float(np.median(v)), 2)} if v else {"n": 0}
    return out
