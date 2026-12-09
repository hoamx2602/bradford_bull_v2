"""Synthetic step 2 (design/16): the broadcast chain applied to a whole frame
after the prints are drawn.

Mechanism: a detector learns any cue that separates its positives. If only
the drawn prints are sharp, saturated and free of compression while the
footage around them has been through a broadcast encoder, sharpness itself
marks a logo (review 05 measured the step-1 prints at about 2x the contrast,
sharpness and saturation of real crops). So the frame as a whole, prints and
footage alike, goes through one chain: a resample (a lower-resolution feed
upscaled, or a zoomed camera), then H.264 with 4:2:0 chroma at a random
constant-quality level. ffmpeg (libx264) does the encoding; without it a JPEG
with 4:2:0 chroma stands in and the summary says so.
"""
from __future__ import annotations

import io
import shutil
import subprocess

import numpy as np
from PIL import Image


def resample(frame: np.ndarray, scale: float) -> np.ndarray:
    """Down to `scale` (area filter, as a sensor or scaler integrates) and back
    up to the frame size (bilinear, as a player upscales)."""
    import cv2

    if scale >= 0.999:
        return frame
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (max(2, round(w * scale)), max(2, round(h * scale))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def h264(frame: np.ndarray, crf: int, ffmpeg: str | None = None) -> np.ndarray:
    """One RGB frame through libx264 (yuv420p, constant quality `crf`) and back.
    Width and height must be even."""
    exe = ffmpeg or shutil.which("ffmpeg")
    if exe is None:
        raise FileNotFoundError("ffmpeg not found")
    h, w = frame.shape[:2]
    enc = subprocess.run([exe, "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                          "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
                          "-pix_fmt", "yuv420p", "-f", "h264", "-"],
                         input=np.ascontiguousarray(frame, np.uint8).tobytes(), capture_output=True, check=True)
    dec = subprocess.run([exe, "-v", "error", "-f", "h264", "-i", "-", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         input=enc.stdout, capture_output=True, check=True)
    return np.frombuffer(dec.stdout, np.uint8)[: h * w * 3].reshape(h, w, 3).copy()


def jpeg420(frame: np.ndarray, quality: int) -> np.ndarray:
    buf = io.BytesIO()
    Image.fromarray(frame).save(buf, format="JPEG", quality=quality, subsampling=2)
    buf.seek(0)
    with Image.open(buf) as im:
        return np.asarray(im.convert("RGB")).copy()


def broadcast(frame: np.ndarray, rng: np.random.Generator, settings, crf_choices: list[int] | None = None
              ) -> tuple[np.ndarray, dict]:
    """The frame after a resample and encode; returns it and what was done.
    `crf_choices`: the video's own calibrated CRFs (profile.calibrate_crf);
    then no resample either, the footage is at its own resolution and the
    prints' softness is matched to its real prints. Otherwise random within
    the settings' ranges."""
    if crf_choices:
        scale, crf = 1.0, int(crf_choices[int(rng.integers(len(crf_choices)))])
    else:
        lo, hi = settings.generic_synth_frame_scale
        scale = float(rng.uniform(lo, hi))
        crf = int(rng.integers(settings.generic_synth_crf[0], settings.generic_synth_crf[1] + 1))
    out = resample(frame, scale)
    h, w = out.shape[:2]
    if shutil.which("ffmpeg") and h % 2 == 0 and w % 2 == 0:
        return h264(out, crf), {"scale": round(scale, 3), "codec": "h264", "crf": crf,
                                "source": "profile" if crf_choices else "settings"}
    q = int(np.interp(crf, [18, 40], [92, 40]))
    return jpeg420(out, q), {"scale": round(scale, 3), "codec": "jpeg420", "quality": q}
