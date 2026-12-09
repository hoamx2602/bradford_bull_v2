"""Mutation test of the validator on the REAL Bradford pack (review-01 criterion 4).

Every realistic single data-entry mistake is applied to the shipped pack, one at
a time, and the validator must flag it with the expected code. The catch rate
per mistake type is the measurable claim of design/13 §7. A mutation that is
legal by construction (e.g. a slot typo that happens to be another real slot)
is not generated.
"""
from __future__ import annotations

import copy

import pytest
import yaml

from app.config import REGISTRY_DIR
from app.generic.registry.loader import Registry, parse_pack
from app.generic.registry.schema import ClubPack, LeaguePack
from app.generic.registry.validator import validate_club, validate_league

LEAGUE_YAML = REGISTRY_DIR / "super_league" / "league.yaml"
CLUB_YAML = REGISTRY_DIR / "super_league" / "clubs" / "bradford_bulls" / "club.yaml"
BASE = yaml.safe_load(CLUB_YAML.read_text())
LEAGUE = yaml.safe_load(LEAGUE_YAML.read_text())


def _placements(club: dict) -> list[tuple[str, str, int]]:
    return [(b, k, i) for b, br in club["brands"].items()
            for k, ss in br.get("slots", {}).items() for i in range(len(ss))]


def _mutations() -> dict[str, list[tuple[dict, dict]]]:
    """type -> [(club_dict, league_dict)] each holding exactly one mistake."""
    out: dict[str, list] = {t: [] for t in (
        "slot_typo", "kit_typo", "two_brands_one_slot", "back_view_missing",
        "sponsor_under_two_keys", "brand_on_league_slot", "anchor_side_flip")}
    valid_slots = set(LEAGUE["slots"]) | set(BASE.get("extra_slots", {}))
    for b, k, i in _placements(BASE):
        c = copy.deepcopy(BASE)
        typo = c["brands"][b]["slots"][k][i] + "x"
        if typo not in valid_slots:
            c["brands"][b]["slots"][k][i] = typo
            out["slot_typo"].append((c, LEAGUE))
        c = copy.deepcopy(BASE)
        c["brands"][b]["slots"][k + "s"] = c["brands"][b]["slots"].pop(k)
        out["kit_typo"].append((c, LEAGUE))
        c = copy.deepcopy(BASE)
        c["brands"][b]["slots"][k].append("sleeve_r")
        out["brand_on_league_slot"].append((c, LEAGUE))
    occupied = {(k, s): b for b, k, i in _placements(BASE)
                for s in [BASE["brands"][b]["slots"][k][i]]}
    for (k, s), b in occupied.items():
        others = [o for o in BASE["brands"] if o != b and s not in BASE["brands"][o]
                  .get("slots", {}).get(k, [])][:3]
        for other in others:
            c = copy.deepcopy(BASE)
            c["brands"][other]["slots"].setdefault(k, []).append(s)
            out["two_brands_one_slot"].append((c, LEAGUE))
    for kid in BASE["kits"]:
        c = copy.deepcopy(BASE)
        c["kits"][kid]["images"] = [{**img, "views": ["front"]} for img in c["kits"][kid]["images"]]
        out["back_view_missing"].append((c, LEAGUE))
    for b, br in BASE["brands"].items():
        if br.get("logos") and br.get("slots"):
            c = copy.deepcopy(BASE)
            c["brands"][b + "_2"] = {"name": br["name"] + " Ltd", "logos": list(br["logos"])}
            out["sponsor_under_two_keys"].append((c, LEAGUE))
    for sid, slot in LEAGUE["slots"].items():
        lateral = [(v, z) for v, z in slot["anchors"].items()
                   if any(x.endswith(("-l", "-r")) for x in z)]
        if sid.endswith(("_l", "_r")) and lateral:      # front_hem_r sits on a centre zone
            lg = copy.deepcopy(LEAGUE)
            view, zones = lateral[0]
            lg["slots"][sid]["anchors"][view] = [
                z[:-1] + {"l": "r", "r": "l"}[z[-1]] if z.endswith(("-l", "-r")) else z for z in zones]
            out["anchor_side_flip"].append((BASE, lg))
    return out


EXPECTED = {"slot_typo": "slot_unknown", "kit_typo": "kit_unknown",
            "two_brands_one_slot": "slot_conflict", "back_view_missing": "kit_view_missing",
            "sponsor_under_two_keys": "brand_duplicate", "brand_on_league_slot": "mandatory_slot_taken",
            "anchor_side_flip": "anchor_side_mismatch"}


def _codes(club: dict, league: dict) -> set[str]:
    lp = parse_pack(yaml.safe_dump(league), LeaguePack)
    cp = parse_pack(yaml.safe_dump(club), ClubPack)
    reg = Registry()
    reg.add(lp, LEAGUE_YAML)
    reg.add(cp, CLUB_YAML)
    entry = reg.club_entry(cp.club)
    return {i.code for i in validate_league(lp) + validate_club(entry, reg)}


MUTATIONS = _mutations()


def test_enough_mutations_were_generated():
    assert sum(len(v) for v in MUTATIONS.values()) >= 200
    assert all(MUTATIONS[t] for t in EXPECTED)


@pytest.mark.parametrize("kind", sorted(EXPECTED))
def test_every_mutation_is_caught(kind):
    missed = [i for i, (c, lg) in enumerate(MUTATIONS[kind]) if EXPECTED[kind] not in _codes(c, lg)]
    assert not missed, f"{kind}: {len(missed)}/{len(MUTATIONS[kind])} not caught"


def test_unmutated_pack_has_none_of_these_codes():
    assert not _codes(BASE, LEAGUE) & set(EXPECTED.values())
