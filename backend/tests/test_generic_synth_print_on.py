"""Per-brand print surfaces (design/15): colour fabric under a print, its keyline,
and the softness of the samples."""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageDraw
from pydantic import ValidationError

from app.config import get_settings
from app.generic import gallery as G
from app.generic.registry.loader import Entry
from app.generic.registry.schema import ClubPack, PrintSurface
from app.generic.synth import kit_paste as K
from app.generic.synth import print_on as P

RED = (200, 20, 30)


def _pack(print_on: dict) -> ClubPack:
    return ClubPack.model_validate({
        "club": "tiny", "name": "Tiny", "league": "super_league", "season": "2026",
        "valid_from": "2026-01-01", "placements_source": "club_confirmed",
        "kits": {"home": {"images": [{"file": "kits/home.png", "views": ["front", "back"]}],
                          "print_on": print_on}},
        "brands": {k: {"name": k, "logos": ["logos/a.png"], "slots": {"home": ["chest_main"]}}
                   for k in ("striped", "plain")}})


def _files(tmp_path):
    (tmp_path / "kits").mkdir()
    (tmp_path / "logos").mkdir()
    sheet = Image.new("RGB", (600, 600), (20, 20, 20))
    ImageDraw.Draw(sheet).rectangle((100, 100, 499, 499), fill=(240, 240, 240))
    sheet.save(tmp_path / "kits/home.png")
    Image.new("RGB", (200, 200), RED).save(tmp_path / "kits/photo.png")
    Image.new("RGBA", (120, 40), (10, 10, 10, 255)).save(tmp_path / "logos/a.png")


def test_a_brand_with_a_print_surface_is_printed_on_it(tmp_path):
    # a print that lies on a coloured hoop was only ever drawn on plain white
    _files(tmp_path)
    pack = _pack({"striped": {"windows": [{"file": "kits/photo.png", "box": [0, 0, 1, 1]}]}})
    s = get_settings().model_copy(update={"generic_synth_sizes_px": [64],
                                          "generic_synth_views_per_size": 4})
    out, _ = K.club_kit_views(Entry(pack, tmp_path / "club.yaml"), ["plain", "striped"], s)

    def redness(ims):
        a = np.concatenate([np.asarray(v, float).reshape(-1, 3) for v in ims])
        return float(np.median(a[:, 0] - a[:, 1]))

    assert redness(out["striped"]) > 80 and redness(out["plain"]) < 40


def test_print_on_must_name_a_brand_of_the_pack():
    with pytest.raises(ValidationError, match="unknown brands"):
        _pack({"typo": {"windows": [{"file": "kits/photo.png", "box": [0, 0, 1, 1]}]}})


def test_windows_are_sub_crops_of_the_declared_box(tmp_path):
    im = Image.new("RGB", (200, 100), (255, 255, 255))
    ImageDraw.Draw(im).rectangle((100, 0, 199, 99), fill=RED)
    im.save(tmp_path / "photo.png")
    surf = PrintSurface.model_validate({"windows": [{"file": "photo.png", "box": [0.5, 0, 0.5, 1]}]})
    (group,) = P.windows(tmp_path, surf, np.random.default_rng(0), n=5)
    assert len(group) == 5
    for patch in group:
        assert 80 <= patch.width <= 100 and 80 <= patch.height <= 100
        assert np.abs(np.asarray(patch, int) - RED).max() == 0


def test_keyline_rings_the_mark_and_keeps_its_pixels():
    logo = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
    ImageDraw.Draw(logo).rectangle((25, 25, 74, 74), fill=(0, 0, 90, 255))
    out = np.asarray(P.keyline(logo, "#ffffff"))
    k = (out.shape[0] - 100) // 2
    assert k >= 1
    assert tuple(out[50 + k, 50 + k]) == (0, 0, 90, 255)
    assert tuple(out[50 + k, 25 + k - 1]) == (255, 255, 255, 255)
    assert out[5 + k, 5 + k, 3] == 0


def test_softened_crops_lose_fine_detail_and_one_changes_nothing():
    checks = np.indices((256, 256)).sum(axis=0) // 8 % 2 * 255
    im = Image.fromarray(checks.astype(np.uint8)).convert("RGB")

    def shot(soften):
        rng = np.random.default_rng(3)
        return np.asarray(G.camera(im, 0.25, rng, perspective=0.0, soften=soften), float)

    assert shot(0.5).std() < 0.6 * shot(1.0).std()
    same = G.camera(im, 0.25, np.random.default_rng(3), perspective=0.0)
    assert np.array_equal(shot(1.0), np.asarray(same, float))
