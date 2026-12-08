"""Brand analytics (design/12): per-brand screen metrics beyond exposure seconds.

Runs after exposure aggregation on the kept *live* detections (team-filtered,
broadcast graphics removed), with no visibility floor: these metrics describe
what was on screen, not what is priced.

Every time quantity is a sum of `dt` (the real PTS gap a sample stands for), so
the numbers estimate on-screen time and do not change with the sampling rate.

Per brand:
- `detections`: number of boxes (several players can carry the logo at once).
- `screenSeconds`: seconds with at least one box (= exposure.screen_seconds).
- coverage (as ExposureEngine, arXiv 2510.04739 §IV-D, but time-weighted): per
  sample c = min(1, sum of the brand's box areas / frame area); reported as the
  mean over the seconds the brand is on screen, the mean over the whole video,
  and the maximum. Boxes are axis-aligned, so tilted logos read slightly larger
  than they are; overlapping boxes of one brand are summed, as in the paper.
- `sovPct`: share of all brands' screen seconds.
- `cleanSeconds`: seconds when it is the only brand on screen.
- `avgOtherBrands`: mean number of other brands on screen while it is (clutter).
- `appearances` / `longestSeconds`: presence runs, same gap and cut rules as the
  exposure segments.
- `overTime`: screen seconds per `analytics_bucket_seconds` bucket.
- `heatmap`: share of its screen seconds whose box centre falls in each cell of
  a cols x rows grid over the frame (largest box per sample).
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

from app.config import get_settings
from app.pipeline.datatypes import Detection
from app.pipeline.exposure import presence_runs


def _area_frac(d: Detection) -> float:
    return d.area / max(1.0, d.frame_w * d.frame_h)


def _samples(dets: list[Detection]) -> dict[float, dict[str, list[Detection]]]:
    """{t: {brand: [boxes]}} over the samples that hold any detection."""
    out: dict[float, dict[str, list[Detection]]] = defaultdict(lambda: defaultdict(list))
    for d in dets:
        out[d.t][d.brand_key].append(d)
    return out


def _cell(d: Detection, cols: int, rows: int) -> tuple[int, int]:
    col = min(cols - 1, max(0, int(cols * d.cx / max(1, d.frame_w))))
    row = min(rows - 1, max(0, int(rows * d.cy / max(1, d.frame_h))))
    return row, col


def brand_analytics(detections: list[Detection], duration: float, sample_fps: float,
                    cuts: Sequence[float] = ()) -> dict:
    """The `brandAnalytics` block of an analysis result."""
    s = get_settings()
    default_dt = 1.0 / max(0.1, sample_fps)
    cols, rows = s.analytics_heatmap_cols, s.analytics_heatmap_rows
    bucket = s.analytics_bucket_seconds
    n_buckets = max(1, int(-(-duration // bucket))) if duration > 0 else 1
    samples = _samples(detections)

    names: dict[str, str] = {d.brand_key: d.brand_name for d in detections}
    acc: dict[str, dict] = {
        b: {"detections": 0, "screen": 0.0, "cov_dt": 0.0, "cov_max": 0.0, "clean": 0.0,
            "others_dt": 0.0, "first": None, "over": [0.0] * n_buckets,
            "heat": [[0.0] * cols for _ in range(rows)]}
        for b in names
    }
    any_logo = 0.0
    for t in sorted(samples):
        brands = samples[t]
        dt = next(iter(brands.values()))[0].dt or default_dt
        any_logo += dt
        for b, boxes in brands.items():
            a = acc[b]
            cov = min(1.0, sum(_area_frac(d) for d in boxes))
            a["detections"] += len(boxes)
            a["screen"] += dt
            a["cov_dt"] += dt * cov
            a["cov_max"] = max(a["cov_max"], cov)
            a["others_dt"] += dt * (len(brands) - 1)
            if len(brands) == 1:
                a["clean"] += dt
            if a["first"] is None:
                a["first"] = t
            a["over"][min(n_buckets - 1, int(t // bucket))] += dt
            r, c = _cell(max(boxes, key=_area_frac), cols, rows)
            a["heat"][r][c] += dt

    by_brand: dict[str, list[Detection]] = defaultdict(list)
    for d in detections:
        by_brand[d.brand_key].append(d)
    total_screen = sum(a["screen"] for a in acc.values())

    brands = []
    for b, a in acc.items():
        runs = presence_runs(by_brand[b], sample_fps, s.segment_gap_seconds, cuts)
        scr = a["screen"]
        brands.append({
            "class": b,
            "name": names[b],
            "detections": a["detections"],
            "screenSeconds": round(scr, 1),
            "sovPct": round(100.0 * scr / total_screen, 1) if total_screen else 0.0,
            "coveragePresentPct": round(100.0 * a["cov_dt"] / scr, 3) if scr else 0.0,
            "coverageOverallPct": round(100.0 * a["cov_dt"] / duration, 4) if duration else 0.0,
            "coverageMaxPct": round(100.0 * a["cov_max"], 2),
            "cleanSeconds": round(a["clean"], 1),
            "avgOtherBrands": round(a["others_dt"] / scr, 2) if scr else 0.0,
            "appearances": len(runs),
            "longestSeconds": round(max((p for _, _, p in runs), default=0.0), 1),
            "firstSeenSeconds": round(a["first"], 1) if a["first"] is not None else None,
            "overTime": [round(x, 1) for x in a["over"]],
            "heatmap": [[round(v / scr, 4) if scr else 0.0 for v in row] for row in a["heat"]],
        })
    brands.sort(key=lambda r: r["screenSeconds"], reverse=True)
    return {
        "definition": "kept live detections, no visibility floor; times are seconds of video",
        "durationSeconds": round(duration, 1),
        "anyLogoSeconds": round(any_logo, 1),
        "bucketSeconds": bucket,
        "heatmapGrid": {"cols": cols, "rows": rows},
        "brands": brands,
    }
