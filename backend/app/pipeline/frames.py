"""Stage 2 — frame sampling on a PTS time grid.

Samples the frame whose presentation timestamp is nearest to each grid point
k / sample_fps (doc 01 C1). Compared with the old `idx % round(fps/sample_fps)`
cadence this:

- gives exactly `sample_fps` samples per second on 25 / 50 fps sources
  (round(25/2) = 12 used to yield 2.083 fps while every "second" was costed at
  0.5 s, a +4.2 % bias);
- does not drift on variable-frame-rate recordings (HLS / stream captures);
- reports time from the stream's PTS, not `idx / fps`.

`PtsClock` turns raw PTS into a monotonic clock that starts at 0: a frame
without PTS continues from the previous frame, a backwards jump (PTS reset in a
concatenated transport stream) is rebased. Forward gaps depend on the container
[SL — a policy, not measured on real captures]: in MPEG-TS/HLS a jump longer than
`pts_hole_seconds` is a discontinuity and recorded as a *hole* (missing content);
in MP4/MOV the packets carry no evidence either way (a held picture and a cut-out
stretch look identical) and players show the last frame, so the gap counts as
screen time. Each sample's weight is the gap to the next sample minus any hole
inside it (`sample_durations`).

Deliberately NO quality filtering: blurry/wide/action frames are when sponsors
are often visible, and dropping them would bias the time estimate. Sharpness is
recorded as a feature instead (`app.pipeline.sharpness`).

Decoding uses PyAV with frame threading; colour conversion is done only for the
frames that are kept. Every frame is still decoded (H.264 cannot skip), which
costs < 2 % of a job (doc 01 W8).
"""
from __future__ import annotations

import errno
import logging
import math
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np

from app.pipeline.datatypes import Detection, VideoMeta

log = logging.getLogger("app.pipeline")

_EPS = 1e-6
_CLAMP_S = 1e-3  # a clamped out-of-order frame sits 1 ms after its predecessor


class PtsClock:
    """Monotonic seconds since the first frame, robust to missing / reset PTS.

    - A frame without PTS continues from the previous frame; when real PTS
      arrive after such frames, the clock is anchored so it keeps running.
    - A backward step longer than `reset_seconds` is a PTS reset (concatenated
      streams): the clock is rebased onto the running time.
    - A smaller backward step (an out-of-order or jittery PTS) is clamped just
      after the previous frame and does not shift later timestamps.
    """

    def __init__(self, nominal_dur: float, hole_seconds: float | None, reset_seconds: float = 1.0):
        """hole_seconds=None: never record holes (gaps are held pictures)."""
        self.nominal = nominal_dur
        self.hole_seconds = hole_seconds
        self.reset_seconds = reset_seconds
        self.holes: list[tuple[float, float]] = []
        self.rebased = 0
        self._t0: float | None = None
        self._offset = 0.0
        self._prev_t: float | None = None
        self._prev_dur = 0.0

    def __call__(self, pts: float | None, dur: float | None) -> tuple[float, float]:
        dur = dur or self.nominal or self._prev_dur
        if pts is None:  # elementary / broken stream: continue the clock
            t = 0.0 if self._prev_t is None else self._prev_t + self._prev_dur
        else:
            if self._t0 is None:  # anchor so frames seen without PTS keep their time
                self._t0 = pts if self._prev_t is None else pts - (self._prev_t + self._prev_dur)
            t = pts - self._t0 + self._offset
            if self._prev_t is not None:
                expected = self._prev_t + self._prev_dur
                if t < self._prev_t - self.reset_seconds:  # PTS reset: rebase onto the clock
                    self._offset += expected - t
                    self.rebased += 1
                    log.warning("PTS reset at %.2fs; rebased", expected)
                    t = expected
                elif t <= self._prev_t:  # small jitter / out-of-order: clamp, keep the offset
                    t = self._prev_t + _CLAMP_S
                elif self.hole_seconds is not None and t - expected > self.hole_seconds:
                    self.holes.append((expected, t))
        self._prev_t, self._prev_dur = t, dur
        return t, dur


class FrameSampler:
    """Iterate `(t_seconds, BGR ndarray)` on the PTS grid.

    After iteration `end_time` holds the end of the last decoded frame (its time
    plus its duration) and `holes` the timestamp gaps not covered by any frame.
    """

    def __init__(self, video_path: Path, sample_fps: float, deinterlace: bool = False,
                 hole_seconds: float = 1.0, hole_formats: frozenset[str] = frozenset({"mpegts", "hls"}),
                 reset_seconds: float = 1.0):
        self.video_path = Path(video_path)
        self.step = 1.0 / max(0.1, sample_fps)
        self.deinterlace = deinterlace
        self.reset_seconds = reset_seconds
        self.hole_seconds = hole_seconds
        self.hole_formats = hole_formats
        self.end_time: float | None = None
        self.holes: list[tuple[float, float]] = []

    def __iter__(self) -> Iterator[tuple[float, np.ndarray]]:
        import av

        container = av.open(str(self.video_path))
        try:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            clock = PtsClock(nominal_frame_duration(stream),
                             hole_seconds_for(container, self.hole_seconds, self.hole_formats),
                             reset_seconds=self.reset_seconds)
            yield from self._select(_decoded_frames(container, stream, self.deinterlace, clock))
            self.holes = clock.holes
        finally:
            container.close()

    def _select(self, decoded: Iterator[tuple[float, float, object]]) -> Iterator[tuple[float, np.ndarray]]:
        prev: tuple[float, object] | None = None
        last_emitted = -math.inf
        k = 0
        frame_dur = 0.0
        for t, dur, frame in decoded:
            frame_dur = dur or frame_dur
            while t >= k * self.step - _EPS:
                target = k * self.step
                cand = prev if prev is not None and (target - prev[0]) < (t - target) else (t, frame)
                # A frame drop can leave several grid points nearest to one
                # frame: emit it once, its dt then spans the gap.
                if cand[0] > last_emitted + _EPS:
                    last_emitted = cand[0]
                    yield round(cand[0], 4), _to_bgr(cand[1])
                k += 1
            prev = (t, frame)
        if prev is None:
            self.end_time = 0.0
            return
        self.end_time = prev[0] + frame_dur
        # A grid point inside the first half of the last frame still has that
        # frame as its nearest one.
        if k * self.step < prev[0] + frame_dur / 2 and prev[0] > last_emitted + _EPS:
            yield round(prev[0], 4), _to_bgr(prev[1])


def hole_seconds_for(container, hole_seconds: float, formats) -> float | None:
    """Hole threshold for this container, or None where gaps are held pictures."""
    names = set((container.format.name or "").lower().split(","))
    return hole_seconds if names & set(formats) else None


def nominal_frame_duration(stream) -> float:
    rate = stream.average_rate or stream.base_rate
    return 1.0 / float(rate) if rate else 0.0


def frame_pts_seconds(frame, stream) -> tuple[float | None, float | None]:
    """(pts, duration) in seconds, None where the frame does not carry them."""
    tb = frame.time_base or stream.time_base
    pts = float(frame.pts * tb) if frame.pts is not None and tb is not None else None
    dur = float(frame.duration * tb) if getattr(frame, "duration", None) and tb is not None else None
    return pts, dur


def _decoded_frames(container, stream, deinterlace: bool, clock: PtsClock
                    ) -> Iterator[tuple[float, float, object]]:
    """Yield (t_seconds, frame_duration_seconds, av.VideoFrame), optionally
    through a bwdif deinterlacer (1080i50 broadcast recordings)."""
    graph = _bwdif_graph(stream) if deinterlace else None

    def _stamp(frame):
        t, dur = clock(*frame_pts_seconds(frame, stream))
        return t, dur, frame

    for frame in container.decode(stream):
        if graph is None:
            yield _stamp(frame)
            continue
        graph.push(frame)
        yield from (_stamp(f) for f in _drain(graph))
    if graph is not None:
        graph.push(None)
        yield from (_stamp(f) for f in _drain(graph))


def _bwdif_graph(stream):
    import av.filter

    graph = av.filter.Graph()
    src = graph.add_buffer(template=stream)
    bwdif = graph.add("bwdif", "mode=send_frame:parity=auto:deint=interlaced")
    sink = graph.add("buffersink")
    src.link_to(bwdif)
    bwdif.link_to(sink)
    graph.configure()
    return graph


def _drain(graph) -> list:
    import av

    out = []
    while True:
        try:
            out.append(graph.pull())
        except (BlockingIOError, av.error.EOFError):
            return out
        except av.FFmpegError as exc:  # EAGAIN surfaces as FFmpegError on some builds
            if getattr(exc, "errno", None) in (errno.EAGAIN, errno.EWOULDBLOCK):
                return out
            raise


def _to_bgr(frame) -> np.ndarray:
    return frame.to_ndarray(format="bgr24")


def iter_sampled_frames(
    video_path: Path, meta: VideoMeta, sample_fps: float, deinterlace: bool = False
) -> Iterator[tuple[float, np.ndarray]]:
    """Functional wrapper around `FrameSampler` for callers that don't need `end_time`."""
    yield from FrameSampler(video_path, sample_fps, deinterlace=deinterlace and meta.interlaced)


def expected_sample_count(meta: VideoMeta, sample_fps: float) -> int:
    """Grid points 0, 1/fps, … strictly before the end of the video."""
    return max(1, math.ceil(meta.duration_seconds * max(0.1, sample_fps) - _EPS))


def sample_durations(times: list[float], end_time: float | None, sample_fps: float,
                     holes: Sequence[tuple[float, float]] = (), max_hold: float | None = None,
                     ) -> tuple[list[float], list[tuple[float, float]]]:
    """Screen time each sample stands for: the gap to the next sample (the last
    one: to the end of the video), minus timestamp holes inside that gap,
    capped at `max_hold` seconds.

    A held picture is real screen time, but in an MP4/MKV a long gap can as well
    be a stretch cut out of a remuxed stream capture; the cap bounds what one
    sampled frame can be credited with. Returns (dts, long_holds) where
    long_holds = [(t, seconds not credited)] for every capped sample.
    """
    nominal = 1.0 / max(0.1, sample_fps)
    out: list[float] = []
    long_holds: list[tuple[float, float]] = []
    for i, t in enumerate(times):
        nxt = times[i + 1] if i + 1 < len(times) else end_time
        if nxt is None:
            out.append(nominal)
            continue
        missing = sum(max(0.0, min(nxt, b) - max(t, a)) for a, b in holes)
        if missing > 0:
            log.warning("sample at %.2fs: %.2fs of its interval has no frames", t, missing)
        dt = max(0.0, nxt - t - missing)
        if max_hold is not None and dt > max_hold + _EPS:
            log.warning("sample at %.2fs stands for %.2fs; credited %.2fs", t, dt, max_hold)
            long_holds.append((round(t, 3), round(dt - max_hold, 3)))
            dt = max_hold
        out.append(dt)
    return out, long_holds


def assign_sample_durations(detections: list[Detection], times: list[float], dts: list[float]) -> None:
    """Set det.dt from the sample its timestamp belongs to."""
    by_t = {round(t, 4): dt for t, dt in zip(times, dts)}
    for d in detections:
        d.dt = by_t.get(round(d.t, 4), d.dt)
