"""Logo segments (design/18): the whole video as short pieces, keeping every piece
in which a logo was detected.

Scenes (design/12) answer "which moments show a logo clearly" and drop the rest.
Segments answer "let me check what was detected anywhere in the match", so no
detection is left out: pieces follow the shot cuts, short shots are joined, long
shots are split, and only pieces without any logo are dropped.

Computed on request from stored exposure facts and cut times, so it also works
for older analyses. Those without cut times are split by length only. All
lengths are seconds, so the result does not depend on the sampling rate.
"""
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence

from app.config import display_name
from app.pipeline.colors import brand_hex


def split_video(duration: float, cuts: Sequence[float], lo: float, hi: float) -> list[tuple[float, float]]:
    """Cover [0, duration) with pieces of at most `hi` seconds. Boundaries are shot
    cuts where possible; shots are joined until a piece reaches `lo`."""
    edges = [0.0, *(c for c in sorted(set(cuts)) if 0.0 < c < duration), duration]
    out: list[tuple[float, float]] = []
    start = 0.0
    for a, b in zip(edges, edges[1:]):
        if b - start > hi and a > start:      # this shot does not fit any more
            out.append((start, a))
            start = a
        if b - start > hi:                    # one shot longer than the maximum: equal parts
            n = math.ceil((b - start) / hi - 1e-9)
            step = (b - start) / n
            out += [(start + i * step, start + (i + 1) * step) for i in range(n)]
            start = b
        elif b - start >= lo:
            out.append((start, b))
            start = b
    if duration - start > 1e-6:
        out.append((start, duration))
    return out


def segment_id(start: float, end: float) -> str:
    """From the times, so a stored clip is never served for a different piece."""
    return f"{round(start * 1000)}-{round(end * 1000)}"


def _intervals(times: dict[float, float], start: float, end: float) -> list[list[float]]:
    """Sample times (t -> seconds it stands for) as [from, to] runs inside the piece,
    in seconds from the start of the clip."""
    runs: list[list[float]] = []
    for t in sorted(times):
        a, b = max(0.0, t - start), min(end, t + times[t]) - start
        if runs and a <= runs[-1][1] + 1e-6:
            runs[-1][1] = max(runs[-1][1], b)
        elif b > a:
            runs.append([a, b])
    return [[round(a, 2), round(b, 2)] for a, b in runs]


def _record(start: float, end: float, facts: Sequence[dict], min_side: float) -> dict:
    present: dict[str, dict[float, float]] = defaultdict(dict)
    clear: dict[str, dict[float, float]] = defaultdict(dict)
    per_t: dict[float, float] = defaultdict(float)
    measured = any(f.get("side") is not None for f in facts)
    for f in facts:
        key, t, dt = f["brandKey"], f["t"], f.get("durSec") or 0.5
        present[key][t] = dt
        per_t[t] += f.get("size") or 0.0
        if (f.get("side") or 0.0) >= min_side:
            clear[key][t] = dt
    names = {f["brandKey"]: f.get("brandName") or display_name(f["brandKey"]) for f in facts}
    brands = sorted(
        ({"class": b, "name": names[b], "color": brand_hex(b), "screenSeconds": round(sum(ts.values()), 1),
          "clearSeconds": round(sum(clear[b].values()), 1) if measured else None,
          "intervals": _intervals(ts, start, end)}
         for b, ts in present.items()),
        key=lambda r: (-(r["clearSeconds"] or 0), -r["screenSeconds"], r["class"]))
    return {
        "id": segment_id(start, end), "start": round(start, 3), "end": round(end, 3),
        "duration": round(end - start, 2), "detections": len(facts), "brands": brands,
        "clear": any(r["clearSeconds"] for r in brands) if measured else None,
        "peak": max(per_t, key=lambda t: (per_t[t], -t)),      # thumbnail: most logo on screen
    }


def build_segments(facts: Sequence[dict], duration: float, cuts: Sequence[float], *,
                   lo: float, hi: float, min_side: float) -> list[dict]:
    """Pieces with at least one detected logo, in time order.

    `min_side`: short side of a box, as a share of the frame height, from which a
    logo counts as clearly visible (same rule as scenes).
    """
    pieces = split_video(duration, cuts, lo, hi)
    ordered = sorted(facts, key=lambda f: f["t"])
    out, i = [], 0
    for n, (a, b) in enumerate(pieces):
        j = i
        last = n == len(pieces) - 1            # a sample on the very end belongs to the last piece
        while j < len(ordered) and (last or ordered[j]["t"] < b):
            j += 1
        if j > i:
            out.append(_record(a, b, ordered[i:j], min_side))
        i = j
    return out
