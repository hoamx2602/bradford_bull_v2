"""Commercial view of one analysis (design/17): what each kit asset delivered,
next to the market benchmarks.

Runs on stored results (brand totals + exposure facts) when the dashboard asks,
so it works for every past and future analysis and follows edits to the benchmark
file or the club's fees without re-running detection.

An *asset* is a sellable place on the kit (`ASSETS`), as the industry reports name
them. Brand -> slot comes from the club's registry pack, slot -> asset from here.
Pose only splits a brand printed on two assets (design/05: exact slots from pose
are right 50-60 % of the time, so it never decides where a single-asset brand is).

Value is the brand's EMV (design/08) moved to assets, never recomputed: assets +
unplaced brands = the analysis total. Shares use quality seconds, so they exist
even when no audience was entered.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence

from app.config import display_name, normalize_class
from app.pipeline.benchmarks import Benchmarks
from app.pipeline.location_breakdown import _frame_weight

# (id, label, registry slots). The club crest and league badge slots are not for sale.
ASSETS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("shirt_front", "Front of shirt", ("chest_main",)),
    ("chest", "Chest", ("chest_upper_r",)),
    ("manufacturer", "Chest centre (kit maker)", ("chest_upper_centre",)),
    ("collar_front", "Front collar", ("collar_front_r", "collar_front_l")),
    ("collar_back", "Back collar / nape", ("collar_back",)),
    ("sleeve_upper", "Upper sleeve", ("shoulder_r", "shoulder_l")),
    ("sleeve_lower", "Lower sleeve", ("sleeve_l",)),
    ("back_upper", "Upper back", ("back_upper",)),
    ("back_lower", "Lower back", ("back_lower",)),
    ("shorts_front", "Front of shorts", ("shorts_front_l",)),
    ("shorts_back", "Back of shorts (large)", ("shorts_back_upper",)),
    ("shorts_back_leg", "Back of shorts (leg)", ("shorts_back_l", "shorts_back_r")),
    ("socks", "Socks", ("sock_back", "sock_upper", "sock_lower")),
)
ASSET_IDS = {a for a, _, _ in ASSETS}
_FACTORS = {"size", "position", "clarity", "obb"}

# A share index this far from the league is worth a sentence (editorial, not a test).
INDEX_HIGH, INDEX_LOW, CLUTTER_BRANDS = 120, 80, 2


def _seconds(fact: dict) -> float:
    return fact.get("durSec") or 0.5


def _brand_weights(assets: list[str], facts: list[dict],
                   zones: Mapping[str, set[str]]) -> tuple[dict[str, float], bool]:
    """How a brand's value splits over its assets, and whether that is a guess.
    One asset: all of it. Several: weighted seconds pose placed on each; evenly
    when pose placed none."""
    if len(assets) == 1:
        return {assets[0]: 1.0}, False
    w = {a: sum(_frame_weight(f, _FACTORS) * _seconds(f) for f in facts if f.get("zone") in zones[a])
         for a in assets}
    total = sum(w.values())
    if total <= 0:
        return {a: 1 / len(assets) for a in assets}, True
    return {a: v / total for a, v in w.items()}, False


def _execution(own: list[dict], brands_at: Mapping[float, set[str]]) -> dict:
    """Brand execution on screen: seconds, logo size, and how often it is alone."""
    dt = {f["t"]: _seconds(f) for f in own}
    secs = sum(dt.values())
    if not secs:
        return {"screenSeconds": 0.0, "logoSizePct": None, "soloPct": None, "otherBrands": None}
    return {
        "screenSeconds": round(secs, 1),
        # size factor = sqrt(box area / frame area)
        "logoSizePct": round(100 * sum(f.get("size", 0.0) ** 2 for f in own) / len(own), 3),
        "soloPct": round(100 * sum(d for t, d in dt.items() if len(brands_at[t]) == 1) / secs, 1),
        "otherBrands": round(sum(d * (len(brands_at[t]) - 1) for t, d in dt.items()) / secs, 2),
    }


def asset_rows(result: dict, facts: Sequence[dict], placements: Mapping[str, Sequence[str]],
               slot_zones: Mapping[str, Sequence[str]],
               assets: Sequence[tuple[str, str, tuple[str, ...]]] = ASSETS) -> tuple[list[dict], list[dict]]:
    """(one row per asset of the kit, brands measured but not on the kit plan).

    `placements`: brand -> registry slots on the kit worn; `slot_zones`: slot ->
    pose zones it can be seen on; `assets`: how slots are grouped (design/19 groups
    them by the sections drawn on the kit picture).
    """
    priced = bool((result.get("metadata") or {}).get("audienceSize"))
    logos = {normalize_class(x["class"]): x for x in result.get("logos", [])}
    by_brand: dict[str, list[dict]] = defaultdict(list)
    brands_at: dict[float, set[str]] = defaultdict(set)
    for f in facts:
        key = normalize_class(f.get("brandKey") or "")
        by_brand[key].append(f)
        brands_at[f["t"]].add(key)

    slot_asset = {slot: a for a, _, slots in assets for slot in slots}
    assets_of = {b: sorted({slot_asset[s] for s in slots if s in slot_asset})
                 for b, slots in placements.items()}
    assets_of = {b: a for b, a in assets_of.items() if a}
    zones = {a: {z for s in slots for z in slot_zones.get(s, ())} for a, _, slots in assets}

    rows = []
    for aid, label, slots in assets:
        brands = sorted(b for b, a in assets_of.items() if aid in a)
        if not brands:
            continue
        cells, own, estimated = [], [], False
        for b in brands:
            mine, logo = by_brand.get(b, []), logos.get(b) or {}
            weights, guess = _brand_weights(assets_of[b], mine, zones)
            own += mine if len(assets_of[b]) == 1 else [f for f in mine if f.get("zone") in zones[aid]]
            estimated = estimated or (guess and bool(logo))
            cells.append({
                "key": b, "name": display_name(b),
                # a brand printed twice counts as seen only where pose put it
                "seen": bool(logo or mine) and weights[aid] > 0,
                "qualitySeconds": round(logo.get("qualityExposureSeconds", 0.0) * weights[aid], 3),
                "value": round(logo.get("emvUsd", 0.0) * weights[aid], 2) if priced else None,
            })
        seen = any(c["seen"] for c in cells)
        row = {
            "id": aid, "label": label, "brands": cells, "seen": seen, "splitEstimated": estimated,
            "spaces": sum(s in slots for b in brands for s in placements[b]),
            "qualitySeconds": round(sum(c["qualitySeconds"] for c in cells), 3),
            "value": round(sum(c["value"] for c in cells), 2) if priced and seen else None,
            **_execution(own, brands_at),
        }
        if not facts:  # analyses from before exposure facts: only a sole brand's time is known
            only = logos.get(brands[0]) if len(brands) == 1 and len(assets_of[brands[0]]) == 1 else None
            row["screenSeconds"] = (only.get("screenSeconds") or only["totalExposureSeconds"]) if only else None
        rows.append(row)

    unplaced = [{"key": b, "name": x["name"], "qualitySeconds": x["qualityExposureSeconds"],
                 "value": x.get("emvUsd") if priced else None}
                for b, x in logos.items() if b not in assets_of]
    add_shares(rows)
    return rows, unplaced


def add_shares(rows: list[dict]) -> None:
    total = sum(r["qualitySeconds"] for r in rows)
    for r in rows:
        r["sharePct"] = round(100 * r["qualitySeconds"] / total, 1) if total else None


def versus(value: float, base: float) -> str:
    """"12% above" / "12% below" / "level with"."""
    pct = round(100 * (value / base - 1))
    return f"{abs(pct)}% {'above' if pct > 0 else 'below'}" if pct else "level with"


def fee_range(value: float | None, bench: Benchmarks | None) -> dict | None:
    """Season fee a SEASON media value supports, at the market's value-to-fee ratios.
    Never call it with one match's value: fees are sold per season."""
    if value is None or bench is None or bench.fee_ratio is None:
        return None
    return {"min": round(value / bench.fee_ratio.low_fee), "max": round(value / bench.fee_ratio.high_fee)}


def add_benchmarks(rows: list[dict], bench: Benchmarks | None, fees: Mapping[str, float],
                   currency: str) -> None:
    """Market columns of each row, in place.

    `shareIndex` compares how value is spread over the kit, not how much there is:
    the asset's share of the benchmarked assets here / its share in the league
    (100 = same). It needs no audience, CPM or season length. Money is compared
    only in the benchmark's own currency.
    """
    media = bench.media_values.assets if bench and bench.media_values else {}
    common = [r for r in rows if r["id"] in media]
    ours = sum(r["qualitySeconds"] for r in common)
    league = sum(media[r["id"]].average for r in common)
    same_currency = bench is not None and bench.currency == currency
    for r in rows:
        m = media.get(r["id"])
        expected = 100 * m.average / league if m else None
        r["league"] = {"average": m.average, "max": m.max, "changePct": m.change_pct,
                       "sharePct": round(expected, 1)} if m else None
        r["shareIndex"] = round(100 * (100 * r["qualitySeconds"] / ours) / expected) if m and ours else None
        pos = bench.fees.positions.get(r["id"]) if bench and bench.fees else None
        r["feeMarket"] = pos.stats() if pos else None
        fee = fees.get(r["id"])
        r["clubFee"] = fee
        r["feeVsMedianPct"] = r["feeRank"] = None
        if pos and fee and same_currency:
            r["feeVsMedianPct"] = round(100 * (fee / r["feeMarket"]["median"] - 1))
            r["feeRank"] = 1 + sum(v > fee for v in pos.values)


def content_kind(result: dict, full_match_min_seconds: float) -> str:
    """"full_match" or "clip" (highlights and cut-outs), from the video's length."""
    long_enough = (result.get("videoDurationSeconds") or 0) >= full_match_min_seconds
    return "full_match" if long_enough else "clip"


def audience_usable(result: dict) -> bool:
    """An audience counts only with a source: figures without one were a made-up
    default in old analyses (design/08 W2)."""
    md = result.get("metadata") or {}
    return bool(md.get("audienceSize")) and bool((md.get("audienceSource") or "").strip())


def asset_insights(rows: list[dict], full_match: bool) -> list[str]:
    """Sentences about the spread of exposure over the kit, in percent. Assets never
    detected are left out: that is a detection gap, not a weak position. Clips get
    the figures but no advice on price: a few shots decide their spread."""
    out = []
    ranked = sorted((r for r in rows if r["sharePct"]), key=lambda r: -r["sharePct"])
    if ranked:
        top = ranked[0]
        names = " / ".join(c["name"] for c in top["brands"] if c["seen"])
        out.append(f"{top['label']} ({names}) delivered {top['sharePct']:.0f}% of the measured kit exposure.")
    indexed = [r for r in rows if r["shareIndex"] is not None and r["seen"]]
    best = max(indexed, key=lambda r: r["shareIndex"], default=None)
    worst = min(indexed, key=lambda r: r["shareIndex"], default=None)
    if best and best["shareIndex"] >= INDEX_HIGH:
        advice = ": evidence to support its price at renewal" if full_match else " in this footage"
        out.append(f"{best['label']} takes {best['shareIndex'] / 100:.1f}x the share of kit exposure it has across "
                   f"the league{advice}.")
    if worst and worst["shareIndex"] <= INDEX_LOW:
        out.append(f"{worst['label']} takes only {worst['shareIndex']}% of its usual league share"
                   + (": check logo size, contrast and detection before renewal." if full_match
                      else " in this footage."))
    crowded = max((r for r in rows if r["otherBrands"] is not None), key=lambda r: r["otherBrands"], default=None)
    if crowded and crowded["otherBrands"] >= CLUTTER_BRANDS:
        out.append(f"{crowded['label']} shares the screen with {crowded['otherBrands']:.1f} other kit brands on "
                   f"average, the most cluttered position.")
    return out


def match_gaps(result: dict, kind: str, rows: list[dict]) -> list[str]:
    """What is missing or limits the reading of this analysis, in plain words."""
    gaps = []
    if kind != "full_match":
        gaps.append("This is a clip, not a full match: the spread over the kit is indicative only, and it is "
                    "left out of season averages and projections.")
    if not audience_usable(result):
        gaps.append("No audience with a source was entered: the match is left out of the season's audience figures.")
    info = result.get("matchInfo") or {}
    missing = [n for n, k in (("competition", "competition"), ("match date", "matchDate"), ("round", "round"),
                              ("opponent", "opponent"), ("channel", "channel"), ("result", "result"))
               if not info.get(k)]
    if missing:
        gaps.append(f"Match details missing: {', '.join(missing)}.")
    if not (result.get("teamFilter") or {}).get("enabled"):
        gaps.append("The target-team filter did not run: logos of opponents and boards may be included.")
    unseen = [r["label"] for r in rows if not r["seen"]]
    if unseen:
        gaps.append(f"Never detected in this video: {', '.join(unseen)}.")
    return gaps


def audience_insight(result: dict, bench: Benchmarks | None) -> tuple[dict | None, str | None]:
    """(league reference, sentence) for the audience of one match."""
    info = result.get("matchInfo") or {}
    if bench is None or not info.get("competition"):
        return None, None
    ref = bench.audience_for(info["competition"], info.get("season") or "", info.get("channel") or "")
    if ref is None:
        return None, None
    where = f"{ref.competition} {ref.season}" + (f" on {ref.channel}" if ref.channel else "")
    out = {"average": ref.average, "label": where}
    if not audience_usable(result):
        return out, None
    size = result["metadata"]["audienceSize"]
    return out, (f"Audience {size:,} is {versus(size, ref.average)} the {where} "
                 f"average of {ref.average:,.0f}.")
