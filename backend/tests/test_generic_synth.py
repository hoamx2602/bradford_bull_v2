"""Synthetic kit logos (design/15 step 1): cloth surface, printing on fabric,
fabric windows of a kit picture. Synthetic pictures only."""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageDraw

from app.config import get_settings
from app.generic.synth import kit_paste as K


def _logo(fill=(20, 20, 20, 255), size=(120, 40)) -> Image.Image:
    im = Image.new("RGBA", size, (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    for x in range(4, size[0] - 10, 20):                     # "letters"
        d.rectangle([x, 6, x + 10, size[1] - 6], fill=fill)
    return im


def _paste(logo, patch, seed=0, **kw):
    args = dict(bend_max=0.9, fold_amp=0.06, fold_shade=0.15, print_visible=0.6, max_solidity=0.7)
    args.update(kw)
    return K.paste(logo, patch, np.random.default_rng(seed), **args)


def test_flat_surface_is_the_identity():
    s = K.surface(50, 80, np.random.default_rng(0), bend_max=0.0, fold_amp_px=0.0,
                  fold_len_px=40, fold_shade=0.3)
    yy, xx = np.mgrid[0:50, 0:80]
    assert np.allclose(s.flat_x, xx) and np.allclose(s.flat_y, yy) and np.allclose(s.shade, 1)
    assert s.flat_width == 80


def test_cylinder_compresses_the_print_towards_the_sides():
    s = K.surface(10, 200, np.random.default_rng(1), bend_max=1.2, fold_amp_px=0.0,
                  fold_len_px=50, fold_shade=0.0)
    step = np.diff(s.flat_x[5])                              # print units per screen pixel
    assert (step > 0).all()                                  # no fold-over
    assert step.max() / step.min() > 1.2                     # sides show more print per pixel
    assert s.flat_width > 200                                # the arc is longer than its chord


@pytest.mark.parametrize("seed", range(5))
def test_fold_shading_is_bounded_and_centred(seed):
    s = K.surface(120, 120, np.random.default_rng(seed), bend_max=0.0, fold_amp_px=6,
                  fold_len_px=60, fold_shade=0.2)
    assert s.shade.min() >= 0.8 - 1e-5 and s.shade.max() <= 1.2 + 1e-5
    assert abs(float(s.shade.mean()) - 1.0) < 0.05
    assert np.ptp(s.shade) > 0.05                            # full-depth folds do shade
    assert np.abs(s.flat_y - np.mgrid[0:120, 0:120][0]).max() <= 6 * 3 + 1e-4   # 3 folds


def test_dark_logo_is_printed_as_is_on_a_white_kit():
    smp = _paste(_logo(), Image.new("RGB", (300, 300), (235, 235, 235)), min_patch_px=300)
    assert smp is not None and smp.ink == "file"
    x0, y0, x1, y1 = smp.box
    region = np.asarray(smp.image)[y0:y1, x0:x1]
    assert region.min() < 80                                 # the ink is there and dark


def test_a_white_mark_on_a_white_kit_is_printed_in_a_contrasting_ink():
    smp = _paste(_logo(fill=(250, 250, 250, 255)), Image.new("RGB", (300, 300), (240, 240, 240)),
                 min_patch_px=300)
    assert smp is not None and smp.ink == "mono"
    x0, y0, x1, y1 = smp.box
    assert np.asarray(smp.image)[y0:y1, x0:x1].min() < 60


def test_the_print_takes_the_fabric_lighting():
    # left half of the fabric in shadow: the same ink must come out darker there
    pa = np.full((300, 300, 3), 220, np.uint8)
    pa[:, :150] = 110
    logo = Image.new("RGBA", (200, 60), (200, 30, 30, 255))
    smp = _paste(logo, Image.fromarray(pa), bend_max=0.0, fold_amp=0.0, fold_shade=0.0,
                 width_frac=(0.9, 0.9), min_patch_px=300)
    a = np.asarray(smp.image).astype(int)
    y = (smp.box[1] + smp.box[3]) // 2
    inside = [x for x in range(smp.box[0] + 5, smp.box[2] - 5) if a[y, x, 0] - a[y, x, 2] > 20]
    left = [a[y, x, 0] for x in inside if x < 140]
    right = [a[y, x, 0] for x in inside if x > 160]
    assert left and right and np.mean(left) < 0.7 * np.mean(right)


def _kit_picture(shirt=(240, 240, 240), backdrop=(30, 30, 30)) -> Image.Image:
    im = Image.new("RGB", (1200, 800), backdrop)
    d = ImageDraw.Draw(im)
    d.rectangle([200, 100, 900, 750], fill=shirt)            # the kit
    d.rectangle([200, 300, 900, 330], fill=(200, 20, 20))    # a stripe
    d.rectangle([450, 450, 650, 520], fill=(10, 10, 120))    # a printed logo
    return im


def test_fabric_windows_avoid_backdrop_stripes_and_logos(tmp_path):
    p = tmp_path / "kit.png"
    _kit_picture().save(p)
    patches, src = K.fabric_patches(p, 20, np.random.default_rng(0), size_frac=0.08)
    assert src == "kit" and patches
    for q in patches:
        a = np.asarray(q).reshape(-1, 3).astype(int)
        assert (np.abs(a - [240, 240, 240]).max(axis=1) < 30).mean() > 0.99


def test_kit_of_the_backdrop_colour_falls_back_to_windows_of_that_colour(tmp_path):
    p = tmp_path / "kit.png"
    _kit_picture(shirt=(32, 32, 32)).save(p)
    patches, src = K.fabric_patches(p, 10, np.random.default_rng(0), size_frac=0.08)
    assert src == "backdrop-coloured kit" and patches
    for q in patches:                                        # the shared colour, no stripe/logo
        a = np.asarray(q).reshape(-1, 3).astype(int)
        assert (np.abs(a - [31, 31, 31]).max(axis=1) < 20).mean() > 0.99


def test_a_busy_kit_gives_no_fabric_rather_than_backdrop(tmp_path):
    im = _kit_picture()
    d = ImageDraw.Draw(im)
    for y in range(100, 750, 24):                            # hoops all over the shirt
        d.rectangle([200, y, 900, y + 8], fill=(200, 20, 20))
    p = tmp_path / "kit.png"
    im.save(p)
    patches, src = K.fabric_patches(p, 10, np.random.default_rng(0), size_frac=0.08)
    assert (patches, src) == ([], "none")


def test_a_large_bend_never_folds_the_print_over():
    for seed in range(20):
        s = K.surface(10, 300, np.random.default_rng(seed), bend_max=5.0, fold_amp_px=0.0,
                      fold_len_px=50, fold_shade=0.0)
        assert np.isfinite(s.flat_x).all() and (np.diff(s.flat_x[5]) > 0).all()


def test_fold_shading_follows_fold_depth():
    rng = lambda: np.random.default_rng(3)  # noqa: E731
    deep = K.surface(100, 100, rng(), bend_max=0.0, fold_amp_px=6, fold_len_px=60, fold_shade=0.2)
    shallow = K.surface(100, 100, rng(), bend_max=0.0, fold_amp_px=0.6, fold_len_px=60, fold_shade=0.2)
    assert np.ptp(shallow.shade) < 0.2 * np.ptp(deep.shade)


def test_views_are_small_camera_crops():
    s = get_settings()
    patch = Image.new("RGB", (320, 320), (235, 235, 235))
    out = K.views(_logo(), [[patch]], [16, 32], per_size=2, seed=0, settings=s)
    assert len(out) == 4
    assert all(min(v.size) < 70 for v in out)


def test_views_are_balanced_across_kits_not_patches():
    # one kit offers 1 plain window, the other 9: each kit still gets about half
    s = get_settings()
    white = [Image.new("RGB", (320, 320), (235, 235, 235))]
    black = [Image.new("RGB", (320, 320), (15, 15, 15))] * 9
    out = K.views(_logo(fill=(200, 30, 30, 255)), [white, black], [24], per_size=40, seed=1, settings=s)
    light = sum(np.median(np.asarray(v.convert("L"))) > 100 for v in out)
    assert 0.3 < light / len(out) < 0.7


def test_club_views_use_the_synthetic_size_list_not_the_gallery_one(tmp_path, monkeypatch):
    # the synthetic views have their own sizes (no 16 px, a close-up size);
    # the matcher gallery keeps generic_gallery_sizes_px
    from app.generic.registry.loader import Entry
    from app.generic.registry.schema import ClubPack

    (tmp_path / "kits").mkdir()
    (tmp_path / "logos").mkdir()
    _kit_picture().save(tmp_path / "kits/home.png")
    _logo().save(tmp_path / "logos/acme.png")
    pack = ClubPack.model_validate({
        "club": "tiny", "name": "Tiny", "league": "super_league", "season": "2026",
        "valid_from": "2026-01-01", "placements_source": "club_confirmed",
        "kits": {"home": {"images": [{"file": "kits/home.png", "views": ["front", "back"]}]}},
        "brands": {"acme": {"name": "Acme", "logos": ["logos/acme.png"], "slots": {"home": ["chest_main"]}}}})
    s = get_settings().model_copy(update={"generic_synth_sizes_px": [40, 128],
                                          "generic_gallery_sizes_px": [16], "generic_synth_views_per_size": 1})
    seen = []
    real_view = K.crop_view
    monkeypatch.setattr(K, "crop_view", lambda smp, size, *a: seen.append(size) or real_view(smp, size, *a))
    out, _ = K.club_kit_views(Entry(pack, tmp_path / "club.yaml"), ["acme"], s)
    assert seen == [40, 128] and len(out["acme"]) == 2
