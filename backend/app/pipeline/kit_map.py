"""Kit map (design/19): exposure per section of the kit picture, in percent.

A section is a box somebody drew on the kit picture, with a name and the registry
slots printed inside it. Its numbers come from the brands on those slots, through
`commercial.asset_rows`, so the map and the asset figures can never disagree.

Sections are matched by name between matches, not by position in the list: each
season's kit has its own picture and boxes, "Jersey Front" stays the same thing.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from statistics import mean

from app.pipeline.benchmarks import Benchmarks
from app.pipeline.commercial import ASSETS, add_benchmarks, asset_rows

# Below this average share a relative change is mostly noise ("+900 %" of nothing).
MIN_BASE_PCT = 1.0


def name_key(name: str) -> str:
    return " ".join(name.split()).casefold()


def section_shares(result: dict, facts: Sequence[dict], sections: Sequence[Mapping],
                   placements: Mapping[str, Sequence[str]], slot_zones: Mapping[str, Sequence[str]]) -> dict[str, dict]:
    """Section name key -> its figures in one analysis.

    The whole is every sponsor on the kit, drawn or not, so a share does not move
    when another box is added or removed.
    """
    drawn = {s for sec in sections for s in sec["slots"]}
    groups = [(name_key(sec["name"]), sec["name"], tuple(sec["slots"])) for sec in sections]
    rest = [(f"slot:{s}", s, (s,)) for _, _, slots in ASSETS for s in slots if s not in drawn]
    rows, _ = asset_rows(result, facts, placements, slot_zones, groups + rest)
    duration = result.get("videoDurationSeconds") or 0.0
    names = {key for key, _, _ in groups}
    return {r["id"]: {
        "brands": [{"key": b["key"], "name": b["name"], "seen": b["seen"]} for b in r["brands"]],
        "seen": r["seen"], "sharePct": r["sharePct"], "soloPct": r["soloPct"],
        "onScreenPct": round(100 * r["screenSeconds"] / duration, 1)
        if duration and r["screenSeconds"] is not None else None,
    } for r in rows if r["id"] in names}


def _change(value: float | None, base: float | None) -> int | None:
    return round(100 * (value / base - 1)) if value is not None and base and base >= MIN_BASE_PCT else None


def _shares(matches: Iterable[Mapping[str, dict]], key: str, field: str = "sharePct") -> list[float]:
    return [m[key][field] for m in matches if key in m and m[key][field] is not None]


def league_change(sections: Sequence[Mapping], asset_matches: Sequence[Sequence[dict]],
                  placements: Mapping[str, Sequence[str]], bench: Benchmarks | None) -> dict[str, int]:
    """Section name key -> % above / below the share that position has in the league.
    Only for a section holding everything printed on one benchmarked position:
    half a position cannot be compared with a whole one."""
    total: dict[str, float] = {}
    for rows in asset_matches:
        for r in rows:
            total[r["id"]] = total.get(r["id"], 0.0) + r["qualitySeconds"]
    pooled = [{"id": k, "qualitySeconds": v} for k, v in total.items()]
    add_benchmarks(pooled, bench, {}, "")
    index = {r["id"]: r["shareIndex"] for r in pooled if r["shareIndex"]}   # 0 = never seen
    printed = {s for slots in placements.values() for s in slots}
    whole = {frozenset(printed & set(slots)): aid for aid, _, slots in ASSETS}
    out = {}
    for sec in sections:
        aid = whole.get(frozenset(printed & set(sec["slots"])))
        if sec["slots"] and aid in index:
            out[name_key(sec["name"])] = index[aid] - 100
    return out


def build(sections: Sequence[Mapping], matches: Sequence[Mapping[str, dict]], *,
          reference: Sequence[Mapping[str, dict]], league: Mapping[str, int], single: bool,
          names: Mapping[str, str] = {}) -> list[dict]:
    """One row per drawn section.

    `single`: `matches` is one analysis; average and best are those of `reference`
    (the other matches). Otherwise they are those of `matches`, and `reference` is
    the season before. `changePct` is always against the reference average.
    `names`: brand names as the club writes them.
    """
    out = []
    for sec in sections:
        key = name_key(sec["name"])
        have = [m[key] for m in matches if key in m]
        own, ref = _shares(matches, key), _shares(reference, key)
        spread = ref if single else own
        share = mean(own) if own else None
        brands: dict[str, dict] = {}
        for h in have:
            for b in h["brands"]:
                kept = brands.setdefault(b["key"], {**b, "name": names.get(b["key"], b["name"])})
                kept["seen"] = kept["seen"] or b["seen"]
        seen = any(h["seen"] for h in have)
        pick = {f: (round(mean(v), 1) if (v := _shares(matches, key, f)) else None) for f in ("onScreenPct", "soloPct")}
        out.append({
            "name": sec["name"], "box": list(sec["box"]), "slots": list(sec["slots"]),
            "brands": list(brands.values()), "seen": seen,
            "sharePct": round(share, 1) if share is not None and seen else None, **pick,
            "averagePct": round(mean(spread), 1) if spread else None,
            "maxPct": round(max(spread), 1) if spread else None,
            "changePct": _change(share, mean(ref) if ref else None) if seen else None,
            "leagueChangePct": league.get(key) if seen else None,
        })
    return out
