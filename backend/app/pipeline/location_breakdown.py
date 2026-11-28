"""AI-percentage per kit location, recomputed from stored exposure facts.

The location breakdown table (Location | Logo | Human % | AI % | Human-AI %) needs
the **AI %** column to react instantly when the user ticks/unticks algorithm
criteria in Settings — without re-running detection. So instead of a single baked
visibility number, the pipeline persists each detection's Tier-1 factor components
(`facts_json`), and this module recomputes the per-location quality share under any
chosen subset of factors.

A Location is a sponsor's place on the kit, so it owns the detections of ITS
brand (aliases normalised), wherever pose put them; AI % = its share of the
quality exposure over the configured locations (sums to 100 %). Only a brand
mapped to several locations is split between them by pose anchor. Until
2026-11-28 a location took every detection on its pose anchor, of any brand,
which credited e.g. "Sleeve 3 (Bartercard)" with mostly other brands' exposure
(design/05 Z1, §8).
"""
from __future__ import annotations

from collections import Counter, defaultdict

from app.config import normalize_class
from app.pipeline.exposure import _duration_weight

# The tickable criteria. `scope` documents where each factor acts; `affectsShare`
# flags whether toggling it actually changes the per-location AI % (placement is
# applied uniformly to every logo so it cancels out of a share; category/prime-time
# need maps/clock we don't persist yet, so they're listed for transparency but are
# no-ops for the share today).
AI_CRITERIA: list[dict] = [
    {"key": "size", "label": "Size Score", "scope": "per-frame", "affectsShare": True,
     "description": "sqrt(box area / frame area) — bigger logos count more."},
    {"key": "position", "label": "Position Score", "scope": "per-frame", "affectsShare": True,
     "description": "Gaussian centre weighting — centre of frame counts more than corners."},
    {"key": "clarity", "label": "Clarity (Confidence)", "scope": "per-frame", "affectsShare": True,
     "description": "Detector confidence — sharper / clearer logos count more."},
    {"key": "obb", "label": "OBB Penalty", "scope": "per-frame", "affectsShare": True,
     "description": "Angle penalty for tilted logos (1.0 on the current HBB model)."},
    {"key": "durationWeight", "label": "Duration Weight", "scope": "per-segment", "affectsShare": True,
     "description": "Longer continuous exposure is weighted up (0.5 / 1.0 / 1.2)."},
    {"key": "placement", "label": "Placement Multiplier", "scope": "per-video", "affectsShare": False,
     "description": "Broadcast-type multiplier — applied to all logos equally, so it does not change the share."},
    {"key": "category", "label": "Category (Share of Voice)", "scope": "per-brand", "affectsShare": False,
     "description": "Sponsor-category exclusivity multiplier (needs a category map; reserved)."},
    {"key": "primeTime", "label": "Prime-time Multiplier", "scope": "per-segment", "affectsShare": False,
     "description": "Start/end-of-match boost (needs a reliable match clock; reserved)."},
]

CRITERIA_KEYS = {c["key"] for c in AI_CRITERIA}


def _frame_weight(fact: dict, enabled: set[str]) -> float:
    """Product of the enabled per-frame factors for one detection (disabled = 1.0)."""
    w = 1.0
    if "size" in enabled:
        w *= fact.get("size", 1.0)
    if "position" in enabled:
        w *= fact.get("pos", 1.0)
    if "clarity" in enabled:
        w *= fact.get("clarity", 1.0)
    if "obb" in enabled:
        w *= fact.get("obb", 1.0)
    return w


def _zone_metrics(facts: list[dict], enabled: set[str]) -> dict:
    """Quality-weighted exposure for one zone PLUS the parameters behind it.

    Splits the zone's detections into time segments (gap > 2.5 sample intervals),
    then sums mean(frame_weight) × duration_weight × duration per segment — the
    same shape as exposure.aggregate, but with the recomputed per-frame weight.
    Also returns the factor means / counts so the AI % is fully explainable.
    """
    n = len(facts)
    base = {
        "quality": 0.0, "detections": n, "segments": 0, "totalDuration": 0.0,
        "meanSize": 0.0, "meanPos": 0.0, "meanClarity": 0.0, "meanObb": 0.0,
        "meanFrameWeight": 0.0,
    }
    if not facts:
        return base

    base["meanSize"] = sum(f.get("size", 1.0) for f in facts) / n
    base["meanPos"] = sum(f.get("pos", 1.0) for f in facts) / n
    base["meanClarity"] = sum(f.get("clarity", 1.0) for f in facts) / n
    base["meanObb"] = sum(f.get("obb", 1.0) for f in facts) / n
    base["meanFrameWeight"] = sum(_frame_weight(f, enabled) for f in facts) / n

    facts = sorted(facts, key=lambda f: f.get("t", 0.0))
    dt = facts[0].get("durSec", 0.5) or 0.5
    gap_limit = max(dt * 2.5, dt + 0.05)

    runs: list[list[dict]] = []
    cur: list[dict] = []
    for f in facts:
        if cur and (f.get("t", 0.0) - cur[-1].get("t", 0.0)) > gap_limit:
            runs.append(cur)
            cur = []
        cur.append(f)
    if cur:
        runs.append(cur)

    quality = 0.0
    duration_total = 0.0
    for run in runs:
        duration = max(run[-1].get("t", 0.0) - run[0].get("t", 0.0) + dt, dt)
        weights = [_frame_weight(f, enabled) for f in run]
        mean_w = sum(weights) / len(weights)
        dw = _duration_weight(duration) if "durationWeight" in enabled else 1.0
        quality += mean_w * dw * duration
        duration_total += duration

    base["quality"] = quality
    base["segments"] = len(runs)
    base["totalDuration"] = duration_total
    return base


def _round_to_total(raw: dict[str, float], target: float = 100.0) -> dict[str, float]:
    """Round each value to 2 decimals so the rounded values sum EXACTLY to target.

    Largest-remainder method: floor every value to whole cents, then hand the few
    leftover cents to the entries with the biggest fractional remainder. Avoids
    the "sum shows 100.01 %" artefact of rounding each value independently.
    """
    total = sum(raw.values())
    if total <= 0:
        return {k: 0.0 for k in raw}
    # Normalise to `target` first (guards against float drift), in whole cents.
    cents = {k: int(v / total * target * 100) for k, v in raw.items()}  # floor (v >= 0)
    remainder = {k: (raw[k] / total * target * 100) - cents[k] for k in raw}
    deficit = int(round(target * 100)) - sum(cents.values())
    for k in sorted(remainder, key=lambda k: remainder[k], reverse=True)[:max(0, deficit)]:
        cents[k] += 1
    return {k: round(c / 100.0, 2) for k, c in cents.items()}


def compute_ai_adjusted(
    ai_pct: dict[str, float], reference: dict[str, float], weight: float
) -> dict[str, float]:
    """Reconcile the measured AI % with a human reference, summing to 100 %.

    AI % alone is raw on-screen exposure share, which over-weights always-visible
    placements (sleeves) and any over-detected brand. The reference is what a
    human expects each placement to be worth — the manual Human-AI % when the
    user has entered it, otherwise the contractual Human %.

    Both distributions are normalised to 100 over the SAME locations, blended
    convexly — `weight` (β) in [0,1]: 0 = pure AI, 1 = pure reference — so the
    result also sums to 100, then rounded to exactly 100.00.
    """
    w = min(1.0, max(0.0, weight))
    keys = list(ai_pct)
    ai_sum = sum(ai_pct.values()) or 1.0
    ref_sum = sum(reference.get(k, 0.0) for k in keys)

    out_raw: dict[str, float] = {}
    for k in keys:
        ai_n = ai_pct[k] / ai_sum * 100.0
        # No reference signal at all -> fall back to the AI distribution.
        ref_n = (reference.get(k, 0.0) / ref_sum * 100.0) if ref_sum > 0 else ai_n
        out_raw[k] = (1.0 - w) * ai_n + w * ref_n
    return _round_to_total(out_raw, 100.0)


def _scaled(m: dict, k: float) -> dict:
    """A copy of zone metrics with the additive fields scaled by k (means unchanged)."""
    out = dict(m)
    for key in ("quality", "totalDuration", "detections", "segments"):
        out[key] = m[key] * k
    return out


def compute_location_detail(
    facts: list[dict], enabled: list[str], brand_by_location: dict[str, str | None],
    anchor_by_location: dict[str, str],
) -> dict[str, dict]:
    """location id -> metrics (quality, detections, on-screen seconds, factor means)
    of the detections that belong to it.

    A location owns the detections of its brand (keys normalised through
    `normalize_class`, so "romatica" / "acs_group" match the model's classes),
    wherever pose placed them. A brand mapped to several locations keeps ONE
    total (its metrics computed once over all its detections), shared between
    those locations by weight: the frame-weighted seconds of the brand's
    detections on each location's anchor (shared evenly between locations on
    the same anchor), evenly when none matched. Computing each subset separately would re-segment
    interleaved frames and count the same seconds more than once.
    Locations without a brand are left out.
    """
    enabled_set = {e for e in enabled if e in CRITERIA_KEYS}
    brand = {loc: normalize_class(b) for loc, b in brand_by_location.items() if b}
    locs_of: dict[str, list[str]] = defaultdict(list)
    for loc, key in brand.items():
        locs_of[key].append(loc)
    by_brand: dict[str, list[dict]] = defaultdict(list)
    for f in facts:
        by_brand[normalize_class(f.get("brandKey") or "")].append(f)

    detail: dict[str, dict] = {}
    for key, locs in locs_of.items():
        mine = by_brand.get(key, [])
        if len(locs) == 1:
            detail[locs[0]] = _zone_metrics(mine, enabled_set)
            continue
        whole = _zone_metrics(mine, enabled_set)
        sharing = Counter(anchor_by_location.get(loc) for loc in locs)
        # weight = frame-weighted seconds on each anchor, NOT segment quality
        # (segmenting a subset of interleaved frames is what over-counts)
        matched = {a: sum(_frame_weight(f, enabled_set) * (f.get("durSec") or 0.5)
                          for f in mine if f.get("zone") == a) for a in sharing}
        weight = {loc: matched[anchor_by_location.get(loc)] / sharing[anchor_by_location.get(loc)]
                  for loc in locs}
        total = sum(weight.values())
        for loc in locs:
            detail[loc] = _scaled(whole, weight[loc] / total if total > 0 else 1 / len(locs))
    return detail


def compute_location_ai_percentages(detail: dict[str, dict]) -> dict[str, float]:
    """location id -> AI %: share of quality exposure, rounded to sum EXACTLY 100.00."""
    return _round_to_total({loc: m["quality"] for loc, m in detail.items()}, 100.0)
