"""Season view over many analyses (design/17): audience by round, year on year,
by channel and result; average / best match per kit asset; projection to a season.

Input is one entry per analysis (see `routes_commercial._entry`). Rules:
- One entry per match: re-runs and several cuts of one match are not added up.
- Audience and money use only matches whose audience has a source.
- Averages, projections and year-on-year use full matches only. A 26 s clip is not
  a match, so it can never be scaled to a season; with no full match the spread
  over the kit falls back to the clips and says so (`basis`).
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping

from app.pipeline.benchmarks import Benchmarks
from app.pipeline.commercial import ASSETS, add_benchmarks, add_shares, asset_insights, fee_range, versus


def _avg(values: Iterable[float]) -> float | None:
    vals = list(values)
    return sum(vals) / len(vals) if vals else None


def _pct(new: float | None, old: float | None) -> int | None:
    return round(100 * (new / old - 1)) if new is not None and old else None


def match_key(e: dict) -> tuple:
    """A match is its date + opponent + kind of broadcast; without those, the video file + kit."""
    i = e["info"]
    if i.get("matchDate") and i.get("opponent"):
        return "match", i["matchDate"], i["opponent"].strip().lower(), e["placement"]
    return "video", e["videoName"], e["kit"]


def one_per_match(entries: list[dict]) -> list[dict]:
    """Keep one analysis per match: the longest video, then the latest run."""
    best: dict[tuple, dict] = {}
    for e in entries:
        key = match_key(e)
        kept = best.get(key)
        if kept is None or (round(e["duration"]), e["analyzedAt"]) > (round(kept["duration"]), kept["analyzedAt"]):
            best[key] = e
    return list(best.values())


def season_of(info: Mapping) -> str:
    return (info.get("season") or "").strip() or (info.get("matchDate") or "")[:4]


def _in_order(entries: list[dict]) -> list[dict]:
    def key(e: dict) -> tuple:
        r = str(e["info"].get("round") or "")
        return (int(r) if r.isdigit() else 999, e["info"].get("matchDate") or "9999", e["analyzedAt"])

    return sorted(entries, key=key)


def _group(matches: list[dict], key: str, empty: str = "Not recorded") -> list[dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for e in matches:
        groups[e["info"].get(key) or empty].append(e)
    out = []
    for name, es in groups.items():
        aud = [e["audience"] for e in es if e["audienceUsable"]]
        val = [e["value"] for e in es if e["audienceUsable"] and e["kind"] == "full_match"]
        out.append({"name": name, "matches": len(es), "averageAudience": _avg(aud),
                    "cumulativeAudience": sum(aud) if aud else None, "averageValue": _avg(val)})
    return sorted(out, key=lambda g: -(g["averageAudience"] or 0))


def _asset_totals(matches: list[dict]) -> dict[str, dict]:
    """asset -> summed quality and seconds, and its value in every match with a usable audience."""
    out: dict[str, dict] = {}
    for e in matches:
        for r in e["assets"]:
            a = out.setdefault(r["id"], {"quality": 0.0, "screen": 0.0, "values": [], "brands": {},
                                         "others": 0.0, "others_s": 0.0, "spaces": 0})
            secs = r["screenSeconds"] or 0.0
            a["quality"] += r["qualitySeconds"]
            a["screen"] += secs
            a["spaces"] = max(a["spaces"], r["spaces"])
            if r["otherBrands"] is not None:
                a["others"] += r["otherBrands"] * secs
                a["others_s"] += secs
            if e["audienceUsable"]:  # an asset never seen in a match was worth nothing in it
                a["values"].append(r["value"] or 0.0)
            for c in r["brands"]:
                b = a["brands"].setdefault(c["key"], {"key": c["key"], "name": c["name"], "seen": False})
                b["seen"] = b["seen"] or c["seen"]
    return out


def _season_rows(current: list[dict], previous: list[dict], bench: Benchmarks | None,
                 commercial: Mapping, currency: str) -> tuple[list[dict], str]:
    full = [e for e in current if e["kind"] == "full_match"]
    now = _asset_totals(full or current)
    before = _asset_totals([e for e in previous if e["kind"] == "full_match"])
    n_season = commercial.get("seasonMatches")
    rows = []
    for aid, label, _ in ASSETS:
        a = now.get(aid)
        if a is None:
            continue
        values = a["values"] if full else []
        avg = _avg(values)
        rows.append({
            "id": aid, "label": label, "spaces": a["spaces"],
            "brands": sorted(a["brands"].values(), key=lambda b: b["name"]),
            "seen": any(b["seen"] for b in a["brands"].values()),
            "qualitySeconds": round(a["quality"], 3), "screenSeconds": round(a["screen"], 1),
            "otherBrands": round(a["others"] / a["others_s"], 2) if a["others_s"] else None,
            "value": avg, "bestMatchValue": max(values, default=None),
            "changePct": _pct(avg, _avg(before[aid]["values"])) if aid in before else None,
            "seasonValue": avg * n_season if avg is not None and n_season else None,
        })
    add_shares(rows)
    add_benchmarks(rows, bench, commercial.get("fees") or {}, currency)
    same_currency = bench is not None and bench.currency == currency
    for r in rows:
        r["seasonFeeRange"] = fee_range(r["seasonValue"], bench) if same_currency else None
    return rows, "full_matches" if full else "clips"


def select(entries: list[dict], season: str = "", competition: str = "") -> tuple[list[dict], list[dict], str]:
    """(matches of the season, matches of the season before, its name), one per match."""
    unique = one_per_match(entries)
    pool = [e for e in unique if not competition or e["info"].get("competition") == competition]
    names = sorted({season_of(e["info"]) for e in unique} - {""}, reverse=True)
    prev_name = next((s for s in names if season and s < season), "")
    return (_in_order([e for e in pool if not season or season_of(e["info"]) == season]),
            _in_order([e for e in pool if prev_name and season_of(e["info"]) == prev_name]), prev_name)


def season_summary(entries: list[dict], bench: Benchmarks | None, commercial: Mapping, currency: str,
                   season: str = "", competition: str = "") -> dict:
    """The `/api/commercial/season` document. `commercial` = {"seasonMatches", "fees"}."""
    in_currency = [e for e in entries if e["currency"] == currency]
    unique = one_per_match(in_currency)
    seasons = sorted({season_of(e["info"]) for e in unique} - {""}, reverse=True)
    current, previous, prev_name = select(in_currency, season, competition)

    rows, basis = _season_rows(current, previous, bench, commercial, currency)
    aud = [e["audience"] for e in current if e["audienceUsable"]]
    prev_aud = [e["audience"] for e in previous if e["audienceUsable"]]
    ref = bench.audience_for(competition, season) if bench and competition else None
    n_full = sum(e["kind"] == "full_match" for e in current)
    out = {
        "season": season, "competition": competition, "seasons": seasons,
        "competitions": sorted({e["info"].get("competition") or "" for e in unique} - {""}),
        "currency": currency, "basis": basis,
        "coverage": {
            "matches": len(current), "fullMatches": n_full, "clips": len(current) - n_full,
            "duplicates": len(in_currency) - len(unique), "otherCurrency": len(entries) - len(in_currency),
            "noAudienceSource": sum(not e["audienceUsable"] for e in current),
            "noSeason": sum(not season_of(e["info"]) for e in unique),
        },
        "audience": {
            "average": _avg(aud), "cumulative": sum(aud) if aud else None, "matches": len(aud),
            "previousSeason": prev_name or None, "previousAverage": _avg(prev_aud),
            "previousCumulative": sum(prev_aud) if prev_aud else None,
            "changePct": _pct(_avg(aud), _avg(prev_aud)),
            "leagueAverage": ref.average if ref else None, "leagueSeason": ref.season if ref else None,
            "byRound": [_match_row(e) for e in current],
            "previousByRound": [_match_row(e) for e in previous],
        },
        "assets": rows,
        "byChannel": _group(current, "channel"),
        "byCompetition": _group(current, "competition"),
        "byResult": _group([e for e in current if e["info"].get("result")], "result"),
        "seasonMatches": commercial.get("seasonMatches"),
    }
    out["insights"] = _insights(out)
    out["gaps"] = _gaps(out)
    return out


def _match_row(e: dict) -> dict:
    i = e["info"]
    return {"analysisId": e["id"], "label": e["eventName"], "round": i.get("round") or "",
            "opponent": i.get("opponent") or "", "date": i.get("matchDate") or "",
            "channel": i.get("channel") or "", "result": i.get("result") or "", "kind": e["kind"],
            "audience": e["audience"] if e["audienceUsable"] else None,
            "value": e["value"] if e["audienceUsable"] else None}


def _insights(s: dict) -> list[str]:
    a, out = s["audience"], []
    if a["changePct"] is not None:
        out.append(f"Average match audience {a['average']:,.0f}, {a['changePct']:+d}% on {a['previousSeason']} "
                   f"({a['matches']} matches with a sourced audience).")
    if a["average"] is not None and a["leagueAverage"]:
        out.append(f"Average audience is {versus(a['average'], a['leagueAverage'])} the "
                   f"{a['leagueSeason']} league average of {a['leagueAverage']:,.0f}.")
    by_result = {g["name"]: g for g in s["byResult"]}
    wins, losses = by_result.get("W"), by_result.get("L")
    if wins and losses and wins["averageAudience"] and losses["averageAudience"]:
        out.append(f"Audience for wins was {versus(wins['averageAudience'], losses['averageAudience'])} "
                   f"losses ({wins['matches']} wins, {losses['matches']} losses).")
    out += asset_insights(s["assets"], s["basis"] == "full_matches")
    return out


def _gaps(s: dict) -> list[str]:
    c, out = s["coverage"], []
    if not c["fullMatches"]:
        out.append("No full match in this selection: the spread over the kit comes from clips (indicative).")
    if c["noAudienceSource"]:
        out.append(f"{c['noAudienceSource']} of {c['matches']} matches have no sourced audience and are left out "
                   f"of the audience figures.")
    if c["noSeason"]:
        out.append(f"{c['noSeason']} matches have no season or date: add match details to place them in a season.")
    if c["otherCurrency"]:
        out.append(f"{c['otherCurrency']} analyses are priced in another currency and are left out.")
    if c["duplicates"]:
        out.append(f"{c['duplicates']} repeat analyses of the same match are ignored.")
    return out
