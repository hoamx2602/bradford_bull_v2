"""Scene clips (design/12): cut a long match into short scenes with visible logos.

Input: the shot cuts of the structure pass (TransNetV2), the kept live logo
detections, and per sample the height of the tallest person box (shot type).

Mechanism. A wide shot of a full pitch carries many logo detections, but each
logo is a few pixels: present for the detector, unreadable for a viewer. So a
scene is anchored on a *shot* in which one brand is clearly visible (short side
of its box >= `scene_min_logo_height_pct` of the frame height) for
>= `scene_min_logo_seconds`,
and is built from whole shots so it never starts or ends mid-shot when it can
avoid it:

1. Shots are walked in time order. An anchor shot not yet inside a scene opens
   a scene.
2. The scene grows backwards first (the play that led to the close-up is the
   context a viewer needs), then forwards, one whole shot at a time, until it
   reaches `scene_min_seconds`. Neighbouring anchor shots are also absorbed
   while the scene stays <= `scene_max_seconds`.
3. A neighbour that does not fit whole is trimmed: the tail of the shot before,
   the head of the shot after. A single anchor shot longer than the maximum is
   cut to the window with the most clearly-visible logo seconds.
4. Scenes never overlap: growth backwards stops at the end of the previous scene.

All lengths are seconds and the logo threshold a share of the frame height, so the
result does not depend on sampling rate or resolution.

A brand reel = that brand's scenes ranked by its clearly-visible seconds, taken
until `scene_reel_max_seconds`, then played in match order.
"""
from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from statistics import median

from app.config import get_settings
from app.pipeline.datatypes import Detection


@dataclass
class _Sample:
    t: float
    dt: float
    size: dict[str, float] = field(default_factory=dict)  # brand -> largest box short side / frame height


@dataclass
class Shot:
    start: float
    end: float
    kind: str | None = None                 # "wide" | "medium" | "close-up" | None
    legible: dict[str, float] = field(default_factory=dict)  # brand -> clearly-visible seconds

    @property
    def length(self) -> float:
        return self.end - self.start


def _samples(dets: Sequence[Detection], default_dt: float) -> _Timeline:
    by_t: dict[float, _Sample] = {}
    for d in dets:
        s = by_t.setdefault(d.t, _Sample(d.t, d.dt or default_dt))
        side = min(d.xyxy[2] - d.xyxy[0], d.xyxy[3] - d.xyxy[1]) / max(1, d.frame_h)
        s.size[d.brand_key] = max(side, s.size.get(d.brand_key, 0.0))
    return _Timeline([by_t[t] for t in sorted(by_t)])


class _Timeline(list):
    """Samples in time order, with their times kept for bisection."""

    def __init__(self, samples: Sequence[_Sample]):
        super().__init__(samples)
        self.times = [s.t for s in samples]


def _legible(samples: _Timeline, start: float, end: float, min_size: float) -> dict[str, float]:
    times = samples.times
    out: dict[str, float] = defaultdict(float)
    for s in samples[bisect_left(times, start):bisect_left(times, end)]:
        for b, v in s.size.items():
            if v >= min_size:
                out[b] += s.dt
    return dict(out)


def shot_kind(heights: Sequence[float]) -> str | None:
    """Shot type from the tallest-person heights (share of frame) of its samples."""
    if not heights:
        return None
    s = get_settings()
    h = median(heights)
    if h >= s.shot_closeup_person_height:
        return "close-up"
    if h >= s.shot_medium_person_height:
        return "medium"
    return "wide"


def build_shots(duration: float, cuts: Sequence[float], samples: _Timeline,
                person_h: Mapping[float, float], min_size: float) -> list[Shot]:
    edges = [0.0] + [c for c in sorted(cuts) if 0.0 < c < duration] + [duration]
    ph_t = sorted(person_h)
    shots = []
    for a, b in zip(edges, edges[1:]):
        if b <= a:
            continue
        hs = [person_h[t] for t in ph_t[bisect_left(ph_t, a):bisect_left(ph_t, b)]]
        shots.append(Shot(a, b, shot_kind(hs), _legible(samples, a, b, min_size)))
    return shots


def _best_window(samples: _Timeline, start: float, end: float, length: float,
                 min_size: float) -> tuple[float, float]:
    """Window of `length` inside [start, end) with the most clearly-visible seconds."""
    best, best_v = start, -1.0
    for s in samples:
        if not start <= s.t < end:
            continue
        a = min(max(start, s.t), end - length)
        v = sum(_legible(samples, a, a + length, min_size).values())
        if v > best_v + 1e-9:
            best, best_v = a, v
    return best, best + length


def _scene_record(i: int, start: float, end: float, shots: Sequence[Shot], samples: _Timeline,
                  names: Mapping[str, str], min_size: float) -> dict:
    legible = _legible(samples, start, end, min_size)
    present = _legible(samples, start, end, 0.0)
    kinds = [sh.kind for sh in shots if sh.end > start and sh.start < end]
    brands = sorted(
        ({"class": b, "name": names[b], "legibleSeconds": round(legible.get(b, 0.0), 1),
          "screenSeconds": round(v, 1)} for b, v in present.items()),
        key=lambda r: (-r["legibleSeconds"], -r["screenSeconds"]))
    return {
        "id": f"scene-{i}",
        "start": round(start, 2),
        "end": round(end, 2),
        "duration": round(end - start, 2),
        "shots": len(kinds),
        "shotTypes": [k or "unknown" for k in kinds],
        "legibleSeconds": round(sum(legible.values()), 1),
        "topBrand": brands[0]["class"] if brands else None,
        "brands": brands,
    }


def build_scenes(detections: Sequence[Detection], duration: float, cuts: Sequence[float],
                 person_h: Mapping[float, float], sample_fps: float) -> dict:
    """The `scenes` block of an analysis result: scenes + one reel per brand."""
    s = get_settings()
    min_size = s.scene_min_logo_height_pct / 100.0
    lo, hi = s.scene_min_seconds, max(s.scene_min_seconds, s.scene_max_seconds)
    samples = _samples(detections, 1.0 / max(0.1, sample_fps))
    names = {d.brand_key: d.brand_name for d in detections}
    shots = build_shots(duration, cuts, samples, person_h, min_size)
    anchor = [max(sh.legible.values(), default=0.0) >= s.scene_min_logo_seconds for sh in shots]

    spans: list[tuple[float, float]] = []
    used_until, i = 0.0, 0
    while i < len(shots):
        if not anchor[i]:
            i += 1
            continue
        if shots[i].length > hi:
            spans.append(_best_window(samples, shots[i].start, shots[i].end, hi, min_size))
            used_until, i = shots[i].end, i + 1
            continue
        a, b = i, i                       # whole shots shots[a..b]
        start, end = shots[i].start, shots[i].end
        # absorb following anchor shots while they fit
        while b + 1 < len(shots) and anchor[b + 1] and shots[b + 1].end - start <= hi:
            b += 1
            end = shots[b].end
        # grow to the minimum: backwards first (context), then forwards
        while end - start < lo:
            if a - 1 >= 0 and shots[a - 1].start >= used_until - 1e-9:
                if end - shots[a - 1].start <= hi:
                    a -= 1
                    start = shots[a].start
                else:
                    start = max(shots[a - 1].start, end - lo)
                    break
            elif b + 1 < len(shots):
                if shots[b + 1].end - start <= hi:
                    b += 1
                    end = shots[b].end
                else:
                    end = min(shots[b + 1].end, start + lo)
                    break
            else:
                start = max(used_until, min(start, end - lo))
                break
        spans.append((start, end))
        used_until, i = end, b + 1
        while i < len(shots) and shots[i].end <= used_until + 1e-9:
            i += 1

    scenes = [_scene_record(k, a, b, shots, samples, names, min_size) for k, (a, b) in enumerate(spans)]

    reels = []
    for brand in sorted(names):
        ranked = sorted((sc for sc in scenes
                         if any(r["class"] == brand and r["legibleSeconds"] > 0 for r in sc["brands"])),
                        key=lambda sc: -next(r["legibleSeconds"] for r in sc["brands"] if r["class"] == brand))
        picked, total = [], 0.0
        for sc in ranked:
            if picked and total + sc["duration"] > s.scene_reel_max_seconds:
                continue
            picked.append(sc)
            total += sc["duration"]
        if picked:
            picked.sort(key=lambda sc: sc["start"])
            reels.append({"class": brand, "name": names[brand], "sceneIds": [sc["id"] for sc in picked],
                          "seconds": round(total, 1),
                          "legibleSeconds": round(sum(next(r["legibleSeconds"] for r in sc["brands"]
                                                           if r["class"] == brand) for sc in picked), 1)})
    reels.sort(key=lambda r: -r["legibleSeconds"])

    kinds = defaultdict(float)
    for sh in shots:
        kinds[sh.kind or "unknown"] += sh.length
    return {
        "definition": (f"scenes of whole shots around shots where one brand is clearly visible "
                       f"(box short side >= {s.scene_min_logo_height_pct} % of frame height) "
                       f"for >= {s.scene_min_logo_seconds} s"),
        "shots": len(shots),
        "anchorShots": sum(anchor),
        "shotSecondsByType": {k: round(v, 1) for k, v in sorted(kinds.items())},
        "scenes": scenes,
        "reels": reels,
    }
