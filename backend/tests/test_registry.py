"""Registry packs: loading, lookups and the onboarding validator (design/11 Phase 3a).

Each validator test builds a tiny registry tree in tmp_path holding exactly one
data-entry mistake, and checks the rule that catches it fires (and only that one).
"""
from __future__ import annotations

import hashlib
from datetime import date
from pathlib import Path

import pytest
import yaml
from PIL import Image

from app.config import REGISTRY_DIR
from app.generic.registry import load_registry, validate_registry
from app.generic.registry.loader import dump_pack, parse_pack
from app.generic.registry.schema import ClubPack

LEAGUE = {
    "league": "test_league", "season": "2026", "sport": "rugby_league",
    "valid_from": "2026-01-01", "source": "synthetic", "max_kits": 2,
    "group_limits": {"collar": 1},
    "slots": {
        "chest_main": {"garment": "shirt", "side": "front", "anchors": {"front": ["chest-center"]},
                       "max_area_cm2": 300},
        "back_upper": {"garment": "shirt", "side": "back", "anchors": {"back": ["back-top"]},
                       "max_area_cm2": 160},
        "collar_back": {"garment": "shirt", "side": "back", "anchors": {"back": ["back-top"]},
                        "group": "collar", "max_area_cm2": 48},
        "collar_front_l": {"garment": "shirt", "side": "front", "anchors": {"front": ["chest-r"]},
                           "group": "collar", "max_area_cm2": 48},
        "sleeve_r": {"garment": "shirt", "side": "both",
                     "anchors": {"front": ["sleeve-l"], "back": ["sleeve-r"]},
                     "kind": "league_badge", "max_area_cm2": 106},
    },
    "mandatory": [{"slot": "sleeve_r", "brand": "league_badge_x"}],
}


def _club(**over) -> dict:
    club = {
        "club": "alpha", "name": "Alpha RLFC", "league": "test_league", "season": "2026",
        "valid_from": "2026-01-01", "placements_source": "club_confirmed",
        "kits": {
            "home": {"images": [{"file": "kits/home.png", "views": ["front", "back"]}]},
            "away": {"images": [{"file": "kits/away_front.png", "views": ["front"]},
                                {"file": "kits/away_back.png", "views": ["back"]}]},
        },
        "brands": {
            "acme": {"name": "Acme", "logos": ["logos/acme.png"],
                     "slots": {"home": ["chest_main"]}},
            "zeta": {"name": "Zeta", "logos": ["logos/zeta.png"],
                     "slots": {"away": ["chest_main"], "home": ["back_upper"]}},
        },
    }
    club.update(over)
    return club


def _png(path: Path) -> None:
    """A tiny valid image, distinct per file name (identical files = one sponsor)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha1(str(path).encode()).digest()
    Image.new("RGB", (8, 8), (h[0], h[1], h[2])).save(path)


def _tree(root: Path, club: dict | None = None, league: dict | None = None,
          fixtures: dict | None = None) -> Path:
    lg = root / "test_league"
    lg.mkdir(parents=True, exist_ok=True)
    (lg / "league.yaml").write_text(yaml.safe_dump(league or LEAGUE))
    cdir = lg / "clubs" / "alpha"
    for f in ("kits/home.png", "kits/away_front.png", "kits/away_back.png",
              "logos/acme.png", "logos/zeta.png"):
        _png(cdir / f)
    (cdir / "club.yaml").write_text(yaml.safe_dump(club or _club()))
    if fixtures:
        (lg / "fixtures").mkdir(exist_ok=True)
        (lg / "fixtures" / "2026.yaml").write_text(yaml.safe_dump(fixtures))
    return root


def _codes(root: Path) -> set[tuple[str, str]]:
    return {(i.level, i.code) for i in validate_registry(load_registry(root))}


def test_clean_pack_has_no_issue(tmp_path):
    assert _codes(_tree(tmp_path)) == set()


def test_misspelt_slot_is_an_error(tmp_path):
    club = _club()
    club["brands"]["acme"]["slots"] = {"home": ["chest_mian"]}
    assert ("error", "slot_unknown") in _codes(_tree(tmp_path, club))


def test_misspelt_slot_in_a_kit_section_is_an_error(tmp_path):
    club = _club()
    club["kits"]["home"]["layout"] = {"sections": [{"name": "Front", "box": [0, 0, 1, 1], "slots": ["chest_mian"]}]}
    assert ("error", "slot_unknown") in _codes(_tree(tmp_path, club))


def test_two_brands_in_one_slot_of_one_kit(tmp_path):
    club = _club()
    club["brands"]["zeta"]["slots"] = {"home": ["chest_main"]}   # acme is there already
    assert ("error", "slot_conflict") in _codes(_tree(tmp_path, club))


def test_same_slot_on_different_kits_is_fine(tmp_path):
    # acme home chest, zeta away chest: the Top Notch / Floor Tonic case
    issues = validate_registry(load_registry(_tree(tmp_path)))
    assert not [i for i in issues if i.code == "slot_conflict"]


def test_kit_without_back_picture(tmp_path):
    club = _club()
    club["kits"]["away"]["images"] = [{"file": "kits/away_front.png", "views": ["front"]}]
    assert ("error", "kit_view_missing") in _codes(_tree(tmp_path, club))


@pytest.mark.parametrize("content", [b"", b"not an image at all"])
def test_broken_logo_file(tmp_path, content):
    root = _tree(tmp_path)
    (root / "test_league/clubs/alpha/logos/acme.png").write_bytes(content)
    assert ("error", "logo_bad") in _codes(root)


def test_sponsor_without_logo_is_error_badge_without_logo_is_warning(tmp_path):
    club = _club()
    club["brands"]["acme"]["logos"] = []
    club["brands"]["crest"] = {"name": "Crest", "kind": "club_badge",
                               "slots": {"home": ["back_upper"], "away": ["back_upper"]}}
    issues = validate_registry(load_registry(_tree(tmp_path, club)))
    missing = {(i.where.rsplit(".", 1)[-1], i.level) for i in issues if i.code == "logo_missing"}
    assert missing == {("acme", "error"), ("crest", "warning")}


def test_alias_brand_key_is_an_error(tmp_path):
    # one sponsor under two keys would split its exposure in two
    club = _club()
    club["brands"]["acs_group"] = club["brands"].pop("acme")
    assert ("error", "brand_key_alias") in _codes(_tree(tmp_path, club))


def test_club_brand_on_league_mandatory_slot(tmp_path):
    club = _club()
    club["brands"]["acme"]["slots"] = {"home": ["chest_main", "sleeve_r"]}
    assert ("error", "mandatory_slot_taken") in _codes(_tree(tmp_path, club))


def test_group_limit(tmp_path):
    club = _club()
    club["brands"]["acme"]["slots"] = {"home": ["chest_main", "collar_back"]}
    club["brands"]["zeta"]["slots"] = {"home": ["collar_front_l"]}
    assert ("error", "group_over") in _codes(_tree(tmp_path, club))


def test_extra_slot_declared_is_a_warning_shadowing_is_an_error(tmp_path):
    club = _club(extra_slots={
        "sock_front": {"garment": "socks", "side": "front", "anchors": {"front": ["sock-l"]}},
        "chest_main": {"garment": "shirt", "side": "front", "anchors": {"front": ["chest-center"]}},
    })
    club["brands"]["zeta"]["slots"]["home"].append("sock_front")
    codes = _codes(_tree(tmp_path, club))
    assert ("warning", "extra_slot_used") in codes
    assert ("error", "extra_slot_shadows") in codes


def test_unknown_anchor_in_league(tmp_path):
    league = yaml.safe_load(yaml.safe_dump(LEAGUE))
    league["slots"]["chest_main"]["anchors"] = {"front": ["belly-button"]}
    assert ("error", "anchor_unknown") in _codes(_tree(tmp_path, league=league))


def test_unknown_field_is_a_parse_error_with_the_file(tmp_path):
    club = _club(sponsor={"x": 1})                 # "sponsor" instead of "brands"
    reg = load_registry(_tree(tmp_path, club))
    assert reg.load_errors and reg.load_errors[0].path.endswith("club.yaml")
    assert "sponsor" in reg.load_errors[0].message


def test_unused_logo_and_unconfirmed_placements_warn(tmp_path):
    club = _club(placements_source="kit_image")
    root = _tree(tmp_path, club)
    _png(root / "test_league/clubs/alpha/logos/stray.png")
    codes = _codes(root)
    assert ("warning", "logo_unused") in codes
    assert ("warning", "placements_unconfirmed") in codes


def test_candidates_include_mandatory_and_filter_by_slot(tmp_path):
    reg = load_registry(_tree(tmp_path))
    assert reg.candidates("alpha", "home") == {
        "acme": ["chest_main"], "zeta": ["back_upper"], "league_badge_x": ["sleeve_r"]}
    assert reg.candidates("alpha", "away", slot="chest_main") == {"zeta": ["chest_main"]}
    assert reg.candidates("alpha", "third") == {}
    assert reg.candidates("nobody", "home") == {}


def test_versions_follow_valid_from(tmp_path):
    root = _tree(tmp_path)
    v2 = _club(valid_from="2026-06-01")
    v2["brands"]["acme"]["slots"] = {"home": ["back_upper"]}
    v2["brands"]["zeta"]["slots"] = {"away": ["chest_main"], "home": ["chest_main"]}
    (root / "test_league/clubs/alpha/club-2026-06.yaml").write_text(yaml.safe_dump(v2))
    reg = load_registry(root)
    assert reg.candidates("alpha", "home", on=date(2026, 3, 1))["acme"] == ["chest_main"]
    assert reg.candidates("alpha", "home", on=date(2026, 7, 1))["acme"] == ["back_upper"]
    assert reg.club("alpha", on=date(2025, 12, 31)) is None       # before the first version
    assert reg.club("alpha").valid_from == date(2026, 6, 1)        # latest


def test_duplicate_version_is_an_error(tmp_path):
    root = _tree(tmp_path)
    (root / "test_league/clubs/alpha/club-copy.yaml").write_text(yaml.safe_dump(_club()))
    assert ("error", "duplicate_version") in _codes(root)


def test_fixtures_checked_against_clubs_and_kits(tmp_path):
    fx = {"league": "test_league", "season": "2026", "fixtures": [
        {"id": "r1", "date": "2026-02-01", "league": "test_league",
         "home": {"club": "alpha", "kit": "home"}, "away": {"club": "alpha", "kit": "away"}},
        {"id": "r2", "date": "2026-02-08", "league": "test_league",
         "home": {"club": "alpha", "kit": "third"}, "away": {"club": "beta", "kit": "home"}},
        {"id": "r2", "date": "2025-12-01", "league": "test_league",
         "home": {"club": "alpha", "kit": "home"}, "away": {"club": "beta", "kit": "home"}},
    ]}
    issues = validate_registry(load_registry(_tree(tmp_path, fixtures=fx)))
    got = {(i.where.split(": ")[-1], i.code) for i in issues}
    assert ("r1", "same_club") in got
    assert ("r2", "kit_unknown") in got
    assert ("r2", "club_unknown") in got            # beta has no pack; alpha none yet in 2025
    assert any(i.code == "fixture_duplicate" for i in issues)


def test_match_candidates_per_side(tmp_path):
    root = _tree(tmp_path)
    beta = _club(club="beta", name="Beta")
    bdir = root / "test_league/clubs/beta"
    for f in ("kits/home.png", "kits/away_front.png", "kits/away_back.png",
              "logos/acme.png", "logos/zeta.png"):
        _png(bdir / f)
    (bdir / "club.yaml").write_text(yaml.safe_dump(beta))
    reg = load_registry(root)
    from app.generic.registry.schema import Fixture
    fx = Fixture.model_validate({"id": "m", "date": "2026-03-01", "league": "test_league",
                                 "home": {"club": "alpha", "kit": "home"},
                                 "away": {"club": "beta", "kit": "away"}})
    got = reg.match_candidates(fx)
    assert set(got) == {"home", "away"}
    assert got["away"]["zeta"] == ["chest_main"]


def test_yaml_round_trip():
    pack = ClubPack.model_validate(_club())
    assert parse_pack(dump_pack(pack), ClubPack) == pack


# Structural rules that the packs shipped in the repo must always pass. Missing
# artwork (logo_missing, logo_bad) is a data gap reported to the user, not a
# reason to fail the test suite.
STRUCTURAL = {"parse", "slot_unknown", "slot_conflict", "kit_unknown", "brand_key_alias",
              "anchor_unknown", "group_unknown", "group_over", "mandatory_slot_taken",
              "league_missing", "kit_view_missing", "duplicate_version", "extra_slot_shadows"}


def test_shipped_registry_is_structurally_valid():
    reg = load_registry(REGISTRY_DIR)
    assert reg.club("bradford_bulls") is not None
    bad = [i for i in validate_registry(reg) if i.code in STRUCTURAL]
    assert bad == []
    # every brand the production detector knows is placed on the Bradford kits
    from app.config import RFDETR_CLASS_NAMES, normalize_class
    placed = set(reg.candidates("bradford_bulls", "home")) | set(
        reg.candidates("bradford_bulls", "away"))
    assert {normalize_class(c) for c in RFDETR_CLASS_NAMES} <= placed


# ── review-01 fixes (bradford_bulls_research/notes/2026-12-09_review-01-registry-3a.md) ──
def test_anchor_written_on_the_wearer_side_is_caught(tmp_path):
    # wearer-right slot seen from the front is the VIEWER's left zone
    league = yaml.safe_load(yaml.safe_dump(LEAGUE))
    league["slots"]["sleeve_r"]["anchors"] = {"front": ["sleeve-r"], "back": ["sleeve-r"]}
    assert ("error", "anchor_side_mismatch") in _codes(_tree(tmp_path, league=league))


def test_anchor_view_must_match_slot_side():
    from app.generic.registry.schema import Slot

    with pytest.raises(ValueError):
        Slot.model_validate({"garment": "shirt", "side": "front", "anchors": {"back": ["back-top"]}})


@pytest.mark.parametrize("field,value", [("club", "../../escaped"), ("club", "Alpha FC"),
                                         ("league", "a/b")])
def test_ids_that_could_escape_a_path_are_parse_errors(tmp_path, field, value):
    reg = load_registry(_tree(tmp_path, _club(**{field: value})))
    assert reg.load_errors


@pytest.mark.parametrize("path", ["../shared/acme.png", "/etc/acme.png", "C:\\\\logos\\\\a.png"])
def test_files_outside_the_pack_are_parse_errors(tmp_path, path):
    club = _club()
    club["brands"]["acme"]["logos"] = [path]
    assert load_registry(_tree(tmp_path, club)).load_errors


def test_club_checked_against_a_regulation_that_starts_mid_season(tmp_path):
    root = _tree(tmp_path)
    later = yaml.safe_load(yaml.safe_dump(LEAGUE))
    later["valid_from"] = "2026-06-01"
    later["mandatory"].append({"slot": "back_upper", "brand": "league_partner"})
    (root / "test_league" / "league-2026-06.yaml").write_text(yaml.safe_dump(later))
    issues = validate_registry(load_registry(root))
    hit = [i for i in issues if i.code == "mandatory_slot_taken"]
    assert hit and "@2026-06-01" in hit[0].where       # zeta's back_upper became illegal


def test_same_sponsor_under_two_keys_is_caught(tmp_path):
    club = _club()
    club["brands"]["acme_two"] = {"name": "Acme", "logos": ["logos/acme.png"],
                                  "slots": {"away": ["back_upper"]}}
    codes = _codes(_tree(tmp_path, club))
    assert ("error", "brand_duplicate") in codes and ("warning", "brand_same_name") in codes


def test_fixture_id_duplicated_across_packs(tmp_path):
    fx = {"league": "test_league", "season": "2026", "fixtures": [
        {"id": "r1", "date": "2026-02-01", "league": "test_league",
         "home": {"club": "alpha", "kit": "home"}, "away": {"club": "alpha", "kit": "away"}}]}
    root = _tree(tmp_path, fixtures=fx)
    (root / "test_league/fixtures/2026-cup.yaml").write_text(yaml.safe_dump(fx))
    issues = validate_registry(load_registry(root))
    assert any(i.code == "fixture_duplicate" and i.where == "fixtures" for i in issues)


def test_yml_extension_is_read(tmp_path):
    root = _tree(tmp_path)
    cdir = root / "test_league/clubs/alpha"
    (cdir / "club.yaml").rename(cdir / "club.yml")
    assert load_registry(root).club("alpha") is not None


def test_remaining_codes(tmp_path):
    club = _club()
    club["brands"]["lonely"] = {"name": "Lonely", "logos": ["logos/zeta.png"], "slots": {}}
    club["brands"]["acme"]["kind"] = "manufacturer"                       # on a sponsor slot
    club["kits"]["third"] = {"images": [{"file": "kits/missing.png", "views": ["front", "back"]}]}
    fx = {"league": "test_league", "season": "2026", "fixtures": [
        {"id": "r9", "date": "2026-02-01", "league": "other_league",
         "home": {"club": "alpha", "kit": "home"}, "away": {"club": "alpha", "kit": "away"}}]}
    codes = _codes(_tree(tmp_path, club, fixtures=fx))
    for code in ("brand_unplaced", "kind_mismatch", "too_many_kits", "league_mismatch"):
        assert ("warning", code) in codes, code
    assert ("error", "kit_image_bad") in codes


def test_every_validator_code_has_a_test():
    import re

    src = Path(__file__).parents[1] / "app" / "generic" / "registry" / "validator.py"
    codes = set(re.findall(r'"([a-z_]+)"', src.read_text())) & set(
        re.findall(r'(?:_err|_warn|level)\("([a-z_]+)"', src.read_text())
        + re.findall(r'"(kit_image_bad|logo_bad)"', src.read_text()))
    tests = "".join(p.read_text() for p in Path(__file__).parent.glob("test_registry*.py"))
    assert codes and not {c for c in codes if f'"{c}"' not in tests}
