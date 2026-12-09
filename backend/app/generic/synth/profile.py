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
        d["prints"] = [PrintStat(tuple(p["base"]), tuple(p["ink"]), p["contrast"], p["short_px"])
                       for p in d["prints"]]
        return cls(**d)


def _lab(rgb: np.ndarray) -> np.ndarray:
    """(N, 3) RGB -> CIELAB with L in 0-100 (OpenCV 8-bit Lab rescaled)."""
    import cv2

    lab = cv2.cvtColor(np.asarray(rgb, np.uint8).reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3)
    lab = lab.astype(np.float32)
    lab[:, 0] *= 100 / 255
    return lab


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
            out.append(PrintStat(sh.base, got[1], round(got[0], 2),
                                 float(min(ys.max() - ys.min() + 1, xs.max() - xs.min() + 1))))
    return out


def _near_base(p: Profile, base: tuple[int, int, int], max_dist: float) -> list[PrintStat]:
    if not p.prints:
        return []
    labs = _lab(np.array([q.base for q in p.prints]))
    d = np.linalg.norm(labs - _lab(np.array([base]))[0], axis=1)
    return [q for q, dd in zip(p.prints, d) if dd < max_dist]


def ink_for(p: Profile | None, base: tuple[int, int, int], rng: np.random.Generator,
            max_dist: float, min_contrast: float, min_px: float) -> tuple[int, int, int] | None:
    """An ink colour this video's real prints show on shirts of `base` colour
    (sampled, so a kit's two or three inks keep their shares), or None. Only
    prints at least `min_px` across: smaller "prints" are mostly folds,
    shadows and stripe edges, not logos (review 07)."""
    if p is None:
        return None
    cands = [q.ink for q in _near_base(p, base, max_dist) if q.contrast >= min_contrast and q.short_px >= min_px]
    return cands[int(rng.integers(len(cands)))] if cands else None


def contrast_for(p: Profile | None, base: tuple[int, int, int], short_px: float,
                 rng: np.random.Generator, max_dist: float, min_px: float) -> float | None:
    """A contrast this video's real prints of about this size (x0.5-2, and at
    least `min_px` across, as in `ink_for`) show on shirts of `base` colour,
    or None."""
    if p is None:
        return None
    near = [q for q in _near_base(p, base, max_dist) if q.short_px >= min_px]
    ref = max(short_px, min_px)
    sized = [q.contrast for q in near if 0.5 * ref <= q.short_px <= 2 * ref]
    pool = sized or [q.contrast for q in near]
    return float(pool[int(rng.integers(len(pool)))]) if pool else None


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
