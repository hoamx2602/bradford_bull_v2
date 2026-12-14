"""QI valuation (design/20): a media value discounted by a 0-100 % quality score,
in the manner of the industry "quality index". The vendors' weights are not
published, so these are our own and are not calibrated against theirs.

Per sampled frame in which a brand was seen, using its best box:

    q = size x location x clarity x clutter x duration          each in 0..1
    size     = min(1, sqrt(box area / frame area) / full_size)
    location = floor + (1 - floor) x centre score
    clarity  = detector confidence (a proxy: it is not a legibility measure)
    clutter  = 1 / (1 + k x (other sponsors in the same frame))
    duration = short_factor while the appearance is shorter than full_seconds, else 1

    QI seconds = sum(q x seconds);  QI % = QI seconds / seconds on screen
    value = QI seconds / spot seconds x CPM / 1000 x audience x placement

Computed from the stored per-detection facts, so it applies to old analyses too and
the stored result is never changed.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from app.config import normalize_class
from app.pipeline.pricing import REFERENCE_SPOT_SECONDS, emv_for_logo, placement_multiplier
from app.pipeline.structure import cut_between


@dataclass(frozen=True)
class QiParams:
    full_size: float              # sqrt of the frame share at which size scores 1
    location_floor: float         # location score at the far edge of the frame
    clutter_k: float
    full_seconds: float           # an appearance this long is not discounted
    short_factor: float
    gap_seconds: float            # samples this close belong to one appearance


def _box_score(f: dict, p: QiParams) -> float:
    size = min(1.0, (f.get("size") or 0.0) / p.full_size)
    location = p.location_floor + (1.0 - p.location_floor) * (f.get("pos") or 0.0)
    return size * location * min(1.0, f.get("clarity") or 0.0)


def brand_scores(facts: Sequence[dict], params: QiParams, cuts: Sequence[float] = ()) -> dict[str, dict]:
    """brand key -> {"seconds": on screen, "qi": quality-weighted seconds}."""
    best: dict[str, dict[float, tuple[float, float]]] = defaultdict(dict)     # brand -> t -> (score, dt)
    present: dict[float, set[str]] = defaultdict(set)
    for f in facts:
        key, t = normalize_class(f.get("brandKey") or ""), f["t"]
        present[t].add(key)
        score = _box_score(f, params)
        if t not in best[key] or score > best[key][t][0]:
            best[key][t] = (score, f.get("durSec") or 0.5)

    cuts = sorted(cuts)
    out: dict[str, dict] = {}
    for key, frames in best.items():
        runs: list[list[float]] = []
        end = None
        for t in sorted(frames):
            if end is None or t - end > params.gap_seconds or cut_between(cuts, runs[-1][-1], t):
                runs.append([])
            runs[-1].append(t)
            end = t + frames[t][1]
        seconds = qi = 0.0
        for run in runs:
            length = sum(frames[t][1] for t in run)
            duration = params.short_factor if length < params.full_seconds else 1.0
            seconds += length
            qi += duration * sum(frames[t][0] * frames[t][1] / (1.0 + params.clutter_k * (len(present[t]) - 1))
                                 for t in run)
        out[key] = {"seconds": seconds, "qi": qi}
    return out


def apply_qi(result: dict, facts: Sequence[dict], params: QiParams) -> dict:
    """A copy of `result` valued by QI: `emvUsd`, quality seconds and their totals
    are replaced, `qiPct` added per brand. Without facts there is nothing to score:
    the values are zeroed and `metadata.valuationUnavailable` set, so that no page
    mixes the two methods."""
    md = dict(result.get("metadata") or {})
    md["valuationMethod"] = "qi"
    if not facts:
        md["valuationUnavailable"] = True
        return {**result, "metadata": md, "totalEmvUsd": 0.0,
                "logos": [{**x, "emvUsd": 0.0} for x in result.get("logos", [])]}

    cuts = (result.get("structure") or {}).get("cutTimes") or []
    scores = brand_scores(facts, params, cuts)
    audience, cpm = md.get("audienceSize") or 0, md.get("cpmBase") or 0.0
    placement = placement_multiplier(md.get("placementType") or "")
    spot = md.get("referenceSpotSeconds") or REFERENCE_SPOT_SECONDS

    def money(seconds: float) -> float:
        return emv_for_logo(seconds, cpm_base=cpm, audience_size=audience, placement_mult=placement,
                            reference_spot_seconds=spot)

    logos = []
    for logo in result.get("logos", []):
        s = scores.get(normalize_class(logo.get("class") or ""), {"seconds": 0.0, "qi": 0.0})
        logos.append({**logo, "qualityExposureSeconds": round(s["qi"], 2), "emvUsd": round(money(s["qi"]), 2),
                      "qiPct": round(100 * s["qi"] / s["seconds"], 1) if s["seconds"] else 0.0})
    listed = [scores.get(normalize_class(x.get("class") or "")) for x in logos]
    seconds = sum(s["seconds"] for s in listed if s)
    qi = sum(s["qi"] for s in listed if s)
    md["qiPct"] = round(100 * qi / seconds, 1) if seconds else 0.0
    md["fullMediaValue"] = round(money(seconds), 2)
    return {**result, "metadata": md, "logos": logos,
            "totalQualityExposureSeconds": round(qi, 2), "totalEmvUsd": round(money(qi), 2)}
