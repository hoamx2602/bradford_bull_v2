"""Scene clip files (design/12): cut, thumbnail and join scenes with ffmpeg.

The scene list (`scenes.build_scenes`) is computed in the analysis; the video
files are made on request from the kept upload and cached, so an analysis that
nobody opens costs nothing.

Clips are re-encoded (H.264 + AAC, faststart), not stream-copied: a copy can
only start on a keyframe, which in broadcast files is often seconds away, and
would start the clip inside the previous shot. Seeking with -ss before -i is
frame-accurate when re-encoding. All clips share one encoding, so a reel is a
plain concat with no second encode.
"""
from __future__ import annotations

import logging
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path

from app.pipeline.av import ffmpeg_exe

log = logging.getLogger("app.pipeline")

_ENCODE = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "21", "-preset", "veryfast",
           "-c:a", "aac", "-b:a", "128k", "-ar", "48000", "-ac", "2", "-movflags", "+faststart"]


def _run(cmd: list[str], out: Path, timeout: int) -> Path | None:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.stem}.part{out.suffix}")
    try:
        subprocess.run([*cmd, str(tmp)], check=True, capture_output=True, timeout=timeout)
    except Exception as exc:
        log.warning("ffmpeg failed for %s: %s", out.name, exc)
        tmp.unlink(missing_ok=True)
        return None
    tmp.replace(out)  # atomic: a half-written file is never served from the cache
    return out


def cut_clip(src: Path, start: float, end: float, out: Path, max_width: int = 1280) -> Path | None:
    """[start, end) of `src` as a browser-playable MP4 (cached: reused when it exists)."""
    if out.exists():
        return out
    ffmpeg = ffmpeg_exe()
    if ffmpeg is None or end <= start:
        return None
    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
           "-ss", f"{start:.3f}", "-i", str(src), "-t", f"{end - start:.3f}",
           "-map", "0:v:0", "-map", "0:a:0?",
           "-vf", f"scale='min({max_width},iw)':-2", *_ENCODE]
    return _run(cmd, out, timeout=300)


def thumbnail(src: Path, t: float, out: Path, width: int = 480) -> Path | None:
    """One JPEG frame at time t (cached)."""
    if out.exists():
        return out
    ffmpeg = ffmpeg_exe()
    if ffmpeg is None:
        return None
    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-ss", f"{max(0.0, t):.3f}",
           "-i", str(src), "-frames:v", "1", "-vf", f"scale={width}:-2", "-q:v", "4"]
    return _run(cmd, out, timeout=60)


def concat_clips(parts: Sequence[Path], out: Path) -> Path | None:
    """Join clips made by `cut_clip` (same encoding) without re-encoding (cached)."""
    if out.exists():
        return out
    ffmpeg = ffmpeg_exe()
    if ffmpeg is None or not parts:
        return None
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as fh:
        for p in parts:
            fh.write(f"file '{Path(p).resolve().as_posix()}'\n")
        listing = Path(fh.name)
    try:
        cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0",
               "-i", str(listing), "-c", "copy", "-movflags", "+faststart"]
        return _run(cmd, out, timeout=300)
    finally:
        listing.unlink(missing_ok=True)
