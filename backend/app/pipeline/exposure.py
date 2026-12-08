"""Tier 2 — per-brand exposure aggregation (sampling-rate invariant).

Implements LOGOS_Exposure_Pricing_Algorithm.md §Tầng 2 with the doc 01 C2 fix:
the unit of counting is a *sampled frame in which the brand is visible*, not a
tracker ID.

- Screen time = Σ dt_i over sampled frames where the brand has ≥ 1 detection
  above `visibility_floor` (dt_i = real PTS gap to the next sample). Uniform
  sampling makes this an unbiased estimator of on-screen time *given fixed
  per-frame labels*: −0.1 % at 2 fps vs 30 fps with tracker vote, floor, cuts
  and mask off. With the IoU tracker's brand vote it measured −4.7 % at 2 fps
  (doc 03 §8.3); the vote is now off (rfdetr_brand_vote), which removes that
  bias. Two players showing the same sponsor in one frame count once.
- Segments are brand-level runs: consecutive visible samples, bridging absences
  ≤ `segment_gap_seconds` (seconds, not samples) and broken at shot cuts. They
  replace the old per-track segments, whose count and length depended on how
  badly the IoU tracker fragmented (726 tracks for 9 brands on clip H).
- Quality seconds = Σ_segments duration_weight(presence) x Σ_i dt_i x vis_i,
  vis_i = best visibility of the brand in frame i. Duration weights
  (0.5 / 1.0 / 1.2) are unchanged here; their redesign belongs to doc 07.

There is no minimum-segment filter: dropping single-sample runs biases the time
estimate (missed short runs and over-counted ones cancel only when both are
kept), and the old 0.5 s rule was a no-op at 2 fps but a heavy cut at 3 fps.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

from app.config import get_settings
from app.pipeline.datatypes import Detection
from app.pipeline.structure import cut_between


def _duration_weight(duration: float) -> float:
    if duration < 1.0:
        return 0.5
    if duration <= 5.0:
        return 1.0
    return 1.2


def _mean(values) -> float:
    vals = list(values)
    return sum(vals) / len(vals) if vals else 0.0


def _area_frac(det: Detection) -> float:
    return det.area / max(1.0, det.frame_w * det.frame_h)


def _position_label(dets: list[Detection]) -> str:
    """Where on screen the run sat, as a 3x3 grid cell (e.g. "centre-left")."""
    fx = _mean(d.cx / max(1, d.frame_w) for d in dets)
    fy = _mean(d.cy / max(1, d.frame_h) for d in dets)
    col = "left" if fx < 1 / 3 else ("right" if fx > 2 / 3 else "centre")
    row = "top" if fy < 1 / 3 else ("bottom" if fy > 2 / 3 else "middle")
    return "centre" if (col, row) == ("centre", "middle") else f"{row}-{col}"


def _brand_frames(dets: list[Detection], default_dt: float) -> list[tuple[float, float, list[Detection]]]:
    """[(t, dt, detections in that frame)] for one brand, time-ordered."""
    by_t: dict[float, list[Detection]] = defaultdict(list)
    for d in dets:
        by_t[d.t].append(d)
    return [(t, (ds[0].dt or default_dt), ds) for t, ds in sorted(by_t.items())]


def _runs(frames: list[tuple[float, float, list[Detection]]], gap_s: float,
          cuts: Sequence[float]) -> list[list[tuple[float, float, list[Detection]]]]:
    runs: list[list] = []
    cur: list = []
    for fr in frames:
        if cur:
            t_prev, dt_prev, _ = cur[-1]
            absent = fr[0] - (t_prev + dt_prev)
            if absent > gap_s + 1e-6 or cut_between(cuts, t_prev, fr[0]):
                runs.append(cur)
                cur = []
        cur.append(fr)
    if cur:
        runs.append(cur)
    return runs


def presence_runs(dets: list[Detection], sample_fps: float, gap_s: float,
                  cuts: Sequence[float] = ()) -> list[tuple[float, float, float]]:
    """One brand's runs as (start, end, presence seconds), with the same rules as
    the exposure segments (absences <= gap_s bridged, broken at cuts) but no floor."""
    frames = _brand_frames(dets, 1.0 / max(0.1, sample_fps))
    return [(r[0][0], r[-1][0] + r[-1][1], sum(dt for _, dt, _ in r))
            for r in _runs(frames, gap_s, sorted(cuts))]


def _segment(run: list[tuple[float, float, list[Detection]]]) -> dict:
    dets = [d for _, _, ds in run for d in ds]
    presence = sum(dt for _, dt, _ in run)
    best_vis = [max(d.visibility for d in ds) for _, _, ds in run]
    weighted = sum(dt * v for (_, dt, _), v in zip(run, best_vis))
    weight = _duration_weight(presence)
    start = run[0][0]
    end = run[-1][0] + run[-1][1]
    return {
        "startTime": round(start, 2),
        "endTime": round(end, 2),
        "avgVisibility": round(_mean(best_vis), 3),
        "durationWeight": weight,
        "peakVisibility": round(max(best_vis), 3),
        # Reporting extras: the mean Tier-1 factors over the run, plus the
        # on-screen geometry a sponsor report is expected to quote. They are
        # descriptive only — visibility/quality are unchanged.
        "avgConfidence": round(_mean(d.conf for d in dets), 3),
        "avgSizeScore": round(_mean(d.f_size for d in dets), 4),
        "avgPositionScore": round(_mean(d.f_pos for d in dets), 4),
        "avgScreenAreaPct": round(100.0 * _mean(_area_frac(d) for d in dets), 4),
        "avgCenterXPct": round(100.0 * _mean(d.cx / max(1, d.frame_w) for d in dets), 1),
        "avgCenterYPct": round(100.0 * _mean(d.cy / max(1, d.frame_h) for d in dets), 1),
        "screenPosition": _position_label(dets),
        "frameHits": len(run),
        "_duration": presence,
        "_quality": weight * weighted,
    }


def aggregate_logos(detections: list[Detection], sample_fps: float,
                    cuts: Sequence[float] = ()) -> list[dict]:
    """Return one record per brand with segments + Tier-2 metrics.

    `detections` should carry `dt` (see `frames.assign_sample_durations`);
    `1/sample_fps` is the fallback for detections without it. `cuts` are shot
    boundary times in seconds (sorted); segments never span one.
    """
    settings = get_settings()
    default_dt = 1.0 / max(0.1, sample_fps)
    cuts = sorted(cuts)

    screen = screen_seconds(detections, sample_fps)
    by_brand: dict[str, list[Detection]] = defaultdict(list)
    display: dict[str, str] = {}
    raw_classes: dict[str, set[str]] = defaultdict(set)
    for d in detections:
        if d.visibility <= settings.visibility_floor:
            continue
        by_brand[d.brand_key].append(d)
        display[d.brand_key] = d.brand_name
        raw_classes[d.brand_key].add(d.raw_name)

    logos: list[dict] = []
    for brand_key, dets in sorted(by_brand.items()):
        frames = _brand_frames(dets, default_dt)
        segments = [_segment(r) for r in _runs(frames, settings.segment_gap_seconds, cuts)]

        total_exposure = sum(s["_duration"] for s in segments)
        quality_exposure = sum(s["_quality"] for s in segments)
        avg_vis = _mean(s["avgVisibility"] for s in segments)
        longest = max(s["_duration"] for s in segments)

        public_segments = [
            {k: v for k, v in s.items() if not k.startswith("_")} for s in segments
        ]
        logos.append(
            {
                "id": "",
                "name": display[brand_key],
                "class": brand_key,
                "rawClasses": sorted(raw_classes[brand_key]),
                "segments": public_segments,
                "totalExposureSeconds": round(total_exposure, 1),
                "screenSeconds": screen.get(brand_key, 0.0),
                "qualityExposureSeconds": round(quality_exposure, 2),
                "avgVisibilityScore": round(avg_vis, 2),
                "segmentCount": len(segments),
                "longestSegmentSeconds": round(longest, 1),
                "avgSegmentSeconds": round(total_exposure / len(segments), 2),
                "peakVisibilityScore": round(max(s["peakVisibility"] for s in segments), 3),
                "avgConfidence": round(_mean(s["avgConfidence"] for s in segments), 3),
                "avgScreenAreaPct": round(_mean(s["avgScreenAreaPct"] for s in segments), 4),
                "_qualityRaw": quality_exposure,  # unrounded, for pricing
            }
        )

    # Sort brands by quality exposure (most-seen first), then assign logo-N ids.
    logos.sort(key=lambda l: l["_qualityRaw"], reverse=True)
    for i, logo in enumerate(logos):
        logo["id"] = f"logo-{i}"
    return logos


def screen_seconds(detections: list[Detection], sample_fps: float) -> dict[str, float]:
    """Brand presence seconds with NO visibility floor ("Screen seconds", design/07):
    sum of dt over the sampled frames where the brand has at least one detection.

    Reported next to `totalExposureSeconds` (which drops detections at or below
    `visibility_floor`) so the report shows what the floor removes; not used for
    pricing. Pass the kept live detections.
    """
    default_dt = 1.0 / max(0.1, sample_fps)
    by_brand: dict[str, list[Detection]] = defaultdict(list)
    for d in detections:
        by_brand[d.brand_key].append(d)
    return {b: round(sum(dt for _, dt, _ in _brand_frames(ds, default_dt)), 1) for b, ds in by_brand.items()}


def screen_summary(detections: list[Detection], sample_fps: float) -> dict:
    """`screenSummary` block of the analysis result: every brand seen, including
    brands with no detection above the floor (absent from `logos`). Detector
    presence: the precision of detections below the floor is not verified."""
    names = {d.brand_key: d.brand_name for d in detections}
    secs = screen_seconds(detections, sample_fps)
    brands = [{"class": b, "name": names[b], "seconds": v} for b, v in sorted(secs.items(), key=lambda kv: -kv[1])]
    return {"definition": "kept live detections, no visibility floor, each brand once per frame; "
                          "detector presence, precision below the floor not verified",
            "total": round(sum(secs.values()), 1), "brands": brands}


def graphics_summary(detections: list[Detection]) -> list[dict]:
    """Per-brand screen time of detections tagged context="graphic".

    Reported beside, never inside, kit exposure (doc 01 §4.3): a logo on the
    scorebug or a channel watermark is broadcast furniture, not shirt exposure.
    """
    frames: dict[str, dict[float, float]] = defaultdict(dict)
    names: dict[str, str] = {}
    counts: dict[str, int] = defaultdict(int)
    for d in detections:
        if d.context != "graphic":
            continue
        frames[d.brand_key][d.t] = d.dt
        names[d.brand_key] = d.brand_name
        counts[d.brand_key] += 1
    out = [
        {"name": names[k], "class": k, "seconds": round(sum(ts.values()), 1),
         "detections": counts[k]}
        for k, ts in frames.items()
    ]
    out.sort(key=lambda r: r["seconds"], reverse=True)
    return out
