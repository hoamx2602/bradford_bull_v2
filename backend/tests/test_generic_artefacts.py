"""Club Pack artefacts (design/11 Phase 3a.4): kit colour signature, reference
gallery and review sheet, built from a synthetic pack on disk."""
from __future__ import annotations

import json

import pytest
from PIL import Image, ImageDraw

from app.config import get_settings
from app.generic.artefacts import build_artefacts, srgb_to_lab
from app.generic.registry.loader import Entry
from app.generic.registry.schema import ClubPack


@pytest.mark.parametrize("rgb,lab", [((255, 255, 255), (100.0, 0.0, 0.0)),
                                     ((0, 0, 0), (0.0, 0.0, 0.0)),
                                     ((255, 0, 0), (53.24, 80.09, 67.2))])
def test_srgb_to_lab_reference_values(rgb, lab):
    assert srgb_to_lab(rgb) == pytest.approx(lab, abs=0.05)


def _pack(tmp_path) -> Entry:
    (tmp_path / "kits").mkdir(parents=True)
    (tmp_path / "logos").mkdir()
    kit = Image.new("RGB", (200, 200), (30, 30, 30))
    ImageDraw.Draw(kit).rectangle([60, 40, 140, 180], fill=(250, 250, 250))
    ImageDraw.Draw(kit).rectangle([60, 40, 140, 60], fill=(200, 20, 20))
    kit.save(tmp_path / "kits/home.png")
    logo = Image.new("RGBA", (120, 40), (0, 0, 0, 0))
    ImageDraw.Draw(logo).rectangle([10, 10, 110, 30], fill=(0, 60, 200, 255))
    logo.save(tmp_path / "logos/acme.png")
    (tmp_path / "logos/broken.png").write_bytes(b"")
    pack = ClubPack.model_validate({
        "club": "tiny", "name": "Tiny", "league": "super_league", "season": "2026",
        "valid_from": "2026-01-01", "placements_source": "club_confirmed",
        "kits": {"home": {"images": [{"file": "kits/home.png", "views": ["front", "back"]}]}},
        "brands": {"acme": {"name": "Acme", "logos": ["logos/acme.png"], "slots": {"home": ["chest_main"]}},
                   "ghost": {"name": "Ghost", "logos": ["logos/broken.png"], "slots": {"home": ["back_upper"]}}},
    })
    return Entry(pack, tmp_path / "club.yaml")


def test_build_artefacts_writes_gallery_colours_and_sheet(tmp_path):
    s = get_settings()
    summary = build_artefacts(_pack(tmp_path / "pack"), tmp_path / "out", s)
    out = tmp_path / "out"
    assert summary["noArtwork"] == ["ghost"] and summary["skippedFiles"] == ["logos/broken.png"]
    n = summary["renders"]["acme"]
    assert n >= len(s.generic_gallery_sizes_px) * s.generic_gallery_per_size
    assert len(list((out / "gallery/acme").glob("*.jpg"))) == n
    kits = json.loads((out / "kit_colours.json").read_text())
    reds = [c for c in kits["home"] if c["rgb"][0] > 150 and c["rgb"][1] < 80]
    assert reds and reds[0]["lab"][1] > 40                 # red trim found, a* strongly positive
    assert Image.open(out / "review.jpg").size[1] > 0
    assert json.loads((out / "summary.json").read_text())["club"] == "tiny"
