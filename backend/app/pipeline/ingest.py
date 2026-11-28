"""Stage 1 — ingest: validate the upload and read video metadata.

Duration comes from the container/stream timing (PTS), not from the header
frame count: trimmed or concatenated MP4s carry edit lists whose `nb_frames`
over-states what actually decodes (clip_005: header 226 frames, 178 decode,
duration 7.53 s reported vs 6.03 s real — doc 01 W2).
"""
from __future__ import annotations

import logging
from pathlib import Path

from app.config import get_settings
from app.pipeline.datatypes import VideoMeta

log = logging.getLogger("app.pipeline")


class IngestError(ValueError):
    pass


def validate_extension(filename: str) -> None:
    ext = Path(filename).suffix.lower()
    allowed = get_settings().allowed_ext_set
    if ext not in allowed:
        raise IngestError(
            f"Unsupported file type '{ext}'. Allowed: {', '.join(sorted(allowed))}"
        )


def probe(video_path: Path) -> VideoMeta:
    """Read duration / fps / resolution / interlacing with PyAV (libav* demuxer)."""
    import av

    settings = get_settings()
    try:
        container = av.open(str(video_path))
    except (av.FFmpegError, OSError) as exc:
        raise IngestError(f"Could not open video: {video_path.name}") from exc
    try:
        if not container.streams.video:
            raise IngestError(f"No video stream in {video_path.name}")
        stream = container.streams.video[0]
        rate = stream.average_rate or stream.base_rate or stream.guessed_rate
        fps = float(rate) if rate else 0.0
        if fps <= 0:
            fps = settings.ingest_default_fps
        if stream.duration is not None and stream.time_base is not None:
            duration = float(stream.duration * stream.time_base)
        elif container.duration is not None:
            duration = container.duration / 1_000_000  # AV_TIME_BASE
        else:
            duration = (stream.frames or 0) / fps
        header_frames = int(stream.frames or 0)
        width = int(stream.codec_context.width or 0)
        height = int(stream.codec_context.height or 0)
        interlaced = _any_interlaced(container, stream, settings.ingest_interlace_probe_frames)
    finally:
        container.close()

    if duration <= 0:
        raise IngestError("Video appears to have zero duration or is corrupt.")
    frame_count = max(1, round(duration * fps))
    if header_frames and abs(header_frames - frame_count) > settings.ingest_header_tolerance * frame_count:
        log.warning(
            "%s: header says %d frames but stream timing gives %.3f s x %.3f fps = %d; "
            "using the timing (edit list / trimmed file?)",
            video_path.name, header_frames, duration, fps, frame_count,
        )

    return VideoMeta(
        duration_seconds=round(duration, 3),
        fps=round(fps, 3),
        width=width,
        height=height,
        frame_count=frame_count,
        interlaced=interlaced,
    )


def _any_interlaced(container, stream, n_frames: int) -> bool:
    """True if any of `n_frames` frames at the start or at the middle of the
    file is flagged interlaced.

    A station ident or a progressive leader at the start must not hide a 1080i
    match, and turning deinterlacing on is safe even for a mixed file: bwdif
    (`deint=interlaced`) only touches frames that carry the flag.
    """
    def probe_from(offset: int | None) -> bool:
        try:
            if offset is not None:
                container.seek(offset, stream=stream)
            for k, frame in enumerate(container.decode(stream)):
                if frame.interlaced_frame:
                    return True
                if k + 1 >= n_frames:
                    break
        except Exception:  # undecodable / unseekable: leave it to the sampler
            pass
        return False

    if probe_from(None):
        return True
    if stream.duration:
        return probe_from(int(stream.duration // 2) + int(stream.start_time or 0))
    return False
