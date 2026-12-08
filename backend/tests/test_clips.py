"""Design/12: scene clips are cut frame-accurately, cached, and join into a reel."""
from __future__ import annotations

import subprocess

import pytest

from app.pipeline import clips
from app.pipeline.av import ffmpeg_exe

ffmpeg = ffmpeg_exe()
pytestmark = pytest.mark.skipif(ffmpeg is None, reason="ffmpeg not available")


def _duration(path) -> float:
    err = subprocess.run([ffmpeg, "-hide_banner", "-i", str(path)], capture_output=True, text=True).stderr
    hms = err.split("Duration: ")[1].split(",")[0]
    h, m, s = hms.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


@pytest.fixture()
def source(tmp_path):
    """10 s test video with sound and a keyframe only every 10 s (like a broadcast GOP)."""
    p = tmp_path / "src.mp4"
    subprocess.run([ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", "testsrc=duration=10:size=160x90:rate=25",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=10",
                    "-c:v", "libx264", "-g", "250", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(p)],
                   check=True)
    return p


def test_cut_starts_between_keyframes_and_is_cached(source, tmp_path):
    out = clips.cut_clip(source, 3.0, 7.0, tmp_path / "c" / "scene-0.mp4")
    assert out is not None and abs(_duration(out) - 4.0) < 0.15
    mtime = out.stat().st_mtime_ns
    assert clips.cut_clip(source, 3.0, 7.0, out) == out and out.stat().st_mtime_ns == mtime


def test_reel_is_the_sum_of_its_scenes(source, tmp_path):
    a = clips.cut_clip(source, 1.0, 3.0, tmp_path / "a.mp4")
    b = clips.cut_clip(source, 6.0, 9.0, tmp_path / "b.mp4")
    reel = clips.concat_clips([a, b], tmp_path / "reel.mp4")
    assert reel is not None and abs(_duration(reel) - 5.0) < 0.2


def test_thumbnail(source, tmp_path):
    out = clips.thumbnail(source, 5.0, tmp_path / "t.jpg", width=80)
    assert out is not None and out.stat().st_size > 0
