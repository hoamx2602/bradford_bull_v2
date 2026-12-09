"""Prints drawn on players of a frame (design/16), on small synthetic frames:
torso and facing from keypoints, real prints removed by the repaint, prints
kept on the player's own pixels, occlusion and the label convention."""
from __future__ import annotations

import shutil

import numpy as np
import pytest
from PIL import Image, ImageDraw

from app.config import get_settings
from app.generic.registry.schema import ClubPack, Slot
from app.generic.synth import degrade as D
from app.generic.synth import frame_render as F
from app.generic.synth.people import Person, torso

SHIRT = (235, 235, 235)
GRASS = (40, 120, 40)


def _kpts(front: bool = True, arm_across: bool = False) -> np.ndarray:
    k = np.zeros((17, 3), np.float32)
    left, right = (260, 140) if front else (140, 260)          # wearer's left / right shoulder x
    k[5], k[6] = (left, 100, 1), (right, 100, 1)
    k[11], k[12] = (left - 10, 260, 1), (right + 10, 260, 1)
    if arm_across:                                              # wearer's right arm across the chest
        k[8], k[10] = (right + 40, 190, 1), (left - 20, 170, 1)
    return k


def _frame_and_person(front: bool = True, arm_across: bool = False):
    f = np.zeros((400, 400, 3), np.uint8)
    f[:] = GRASS
    mask = np.zeros((400, 400), bool)
    mask[80:380, 110:290] = True
    f[mask] = SHIRT
    return f, Person(np.array([110, 80, 290, 380], np.float32), _kpts(front, arm_across), mask)


def _pack() -> tuple[ClubPack, dict[str, Slot]]:
    pack = ClubPack.model_validate({
        "club": "tiny", "name": "Tiny", "league": "super_league", "season": "2026",
        "valid_from": "2026-01-01", "placements_source": "club_confirmed",
        "kits": {"home": {"images": [{"file": "kits/home.png", "views": ["front", "back"]}]}},
        "brands": {"acme": {"name": "Acme", "slots": {"home": ["chest_main", "back_upper"]}},
                   "collar": {"name": "Collar", "slots": {"home": ["collar_back"]}}}})
    slots = {"chest_main": Slot(garment="shirt", side="front", anchors={"front": ["chest-center"]},
                                max_area_cm2=300),
             "back_upper": Slot(garment="shirt", side="back", anchors={"back": ["back-top"]},
                                max_area_cm2=160),
             "collar_back": Slot(garment="shirt", side="back", anchors={"back": ["back-top"]},
                                 group="collar", max_area_cm2=48)}
    return pack, slots


def _logo() -> Image.Image:
    im = Image.new("RGBA", (120, 40), (0, 0, 0, 0))
    ImageDraw.Draw(im).rectangle([4, 4, 116, 36], fill=(200, 20, 20, 255))
    return im


def _settings(**kw):
    base = {"generic_synth_blank_share": 0.0, "generic_synth_band_share": 0.0,
            "generic_synth_number_share": 0.0, "generic_synth_fold_shade": 0.0}
    return get_settings().model_copy(update={**base, **kw})


def _render(people, frame, **kw):
    pack, slots = _pack()
    return F.render_frame(frame, people, pack, slots, "home", {"acme": [_logo()], "collar": [_logo()]},
                          [], np.random.default_rng(0), _settings(**kw))


def test_torso_facing_and_viewer_sided_quad():
    _, p = _frame_and_person(front=True)
    t = torso(p)
    assert t.facing == "front" and t.quad[0][0] < t.quad[1][0] and abs(t.shoulder_px - 120) < 1
    _, q = _frame_and_person(front=False)
    assert torso(q).facing == "back"


def test_layout_uses_the_facing_and_puts_collar_patches_at_the_neckline():
    pack, slots = _pack()
    logos = {"acme": [_logo()], "collar": [_logo()]}
    rng = np.random.default_rng(0)
    front = F.layout(pack, slots, "home", "front", logos, rng, _settings())
    back = F.layout(pack, slots, "home", "back", logos, rng, _settings())
    assert [(s.brand, s.slot) for s in front] == [("acme", "chest_main")]
    assert {s.slot: s.uv[1] for s in back} == {"back_upper": 0.18, "collar_back": F.COLLAR_V}
    assert F.layout(pack, slots, "home", "front", {}, rng, _settings()) == []   # no artwork, no print


def test_the_repaint_removes_a_real_print_from_the_shirt():
    f, p = _frame_and_person()
    f[150:190, 170:230] = (20, 20, 160)                         # a real logo on the chest
    out, labels = _render([p], f, generic_synth_blank_share=1.0)
    assert (np.abs(out[150:190, 170:230].astype(int) - SHIRT).max(axis=2) < 20).all()
    assert not [lb for lb in labels if lb.kind == "logo"]


def test_print_lands_on_the_chest_and_only_on_the_player():
    f, p = _frame_and_person()
    out, labels = _render([p], f)
    logo = [lb for lb in labels if lb.kind == "logo"]
    assert len(logo) == 1 and logo[0].visible > 0.95
    x0, y0, x1, y1 = logo[0].box
    assert 110 <= x0 < x1 <= 290 and 100 <= y0 < y1 <= 260      # inside the torso
    red = (out[..., 0] > 150) & (out[..., 1] < 80)
    assert red.any() and not (red & ~p.mask).any()


def test_a_player_in_front_hides_the_print_and_sets_the_label():
    f, p = _frame_and_person()
    for cover, kind in ((slice(110, 200), "logo"), (slice(110, 235), "ignore")):
        front_mask = np.zeros((400, 400), bool)
        front_mask[120:300, cover] = True                       # stands in front of the chest
        back = Person(p.box, p.kpts, p.mask & ~front_mask)
        other = Person(np.array([110, 120, 235, 300], np.float32), np.zeros((17, 3), np.float32), front_mask)
        out, labels = _render([back, other], f.copy())
        lab = [lb for lb in labels if lb.slot == "chest_main"][0]
        assert lab.kind == kind and lab.visible < 0.9
        red = (out[..., 0] > 150) & (out[..., 1] < 80)
        assert not (red & front_mask).any()


def test_the_print_never_covers_the_players_own_arm():
    f, p = _frame_and_person(arm_across=True)
    from app.generic.synth.people import arm_mask
    arms = arm_mask(p, (400, 400), 0.2 * 120)
    out, labels = _render([p], f)
    assert np.array_equal(out[arms & p.mask], f[arms & p.mask])
    assert any(lb.kind == "ignore" for lb in labels)            # the arm may carry a real logo


def test_small_players_and_lower_bodies_are_ignore_regions_not_negatives():
    f, p = _frame_and_person()
    tiny = np.zeros((400, 400), bool)
    tiny[20:40, 20:30] = True
    k = np.zeros((17, 3), np.float32)
    k[5], k[6], k[11], k[12] = (24, 22, 1), (27, 22, 1), (24, 36, 1), (27, 36, 1)
    small = Person(np.array([20, 20, 30, 40], np.float32), k, tiny)
    _, labels = _render([p, small], f)
    ign = [lb.box for lb in labels if lb.kind == "ignore"]
    assert (20.0, 20.0, 30.0, 40.0) in ign
    lower = [b for b in ign if b[1] >= 255]
    assert lower and all(b[3] <= 380 for b in lower)            # shorts box starts at the hips


def test_shirt_light_keeps_shading_and_drops_prints():
    f, p = _frame_and_person()
    f[130:200, 150:250] = (20, 20, 160)                         # a print larger than the window
    f[:, 200:290] = (f[:, 200:290] * 0.7).astype(np.uint8)       # the right side in shadow
    light = F.shirt_light(f, p.mask, SHIRT, 31)
    assert abs(light[165, 190] - light[110, 190]) < 0.05        # print gone
    assert light[240, 270] < 0.85 * light[240, 150]             # shadow kept


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_whole_frame_h264_keeps_size_and_softens_edges():
    f = np.zeros((64, 64, 3), np.uint8)
    f[:, 32:] = 255
    out = D.h264(f, 35)
    assert out.shape == f.shape and abs(float(out.mean()) - float(f.mean())) < 8


def test_broadcast_chain_falls_back_to_jpeg_without_ffmpeg(monkeypatch):
    monkeypatch.setattr(D.shutil, "which", lambda name: None)
    f = np.random.default_rng(0).integers(0, 255, (32, 32, 3), dtype=np.uint8)
    out, info = D.broadcast(f, np.random.default_rng(0), get_settings())
    assert out.shape == f.shape and info["codec"] == "jpeg420"


def test_realism_stats_rank_sharp_saturated_crops_higher():
    import cv2

    from app.generic.synth.realism import crop_stats

    sharp = np.full((60, 120, 3), 230, np.uint8)
    sharp[20:40, 20:100] = (200, 20, 20)
    soft = cv2.GaussianBlur(sharp, (0, 0), 3)
    dull = (0.5 * sharp + 0.5 * sharp.mean(axis=2, keepdims=True)).astype(np.uint8)
    a, b, c = crop_stats(sharp), crop_stats(soft), crop_stats(dull)
    assert a[1] > b[1] and a[2] > c[2] and a[0] > 0


def test_optical_blur_softens_the_print_but_not_its_label():
    f, p = _frame_and_person()
    sharp_out, sharp = _render([p], f.copy(), generic_synth_print_blur_px=[0.0, 0.0])
    soft_out, soft = _render([p], f.copy(), generic_synth_print_blur_px=[3.0, 3.0])
    box = lambda labels: [lb.box for lb in labels if lb.kind == "logo"]  # noqa: E731
    assert box(sharp) == box(soft)
    grad = lambda im: np.abs(np.diff(im[100:260, 110:290].astype(float), axis=1)).max()  # noqa: E731
    assert grad(soft_out) < 0.6 * grad(sharp_out)


def test_realism_by_size_buckets_and_skips_saturated_shirts():
    from app.generic.synth.realism import by_size

    white = np.full((40, 80, 3), 230, np.uint8)
    white[15:25, 10:70] = 30
    yellow = white.copy()
    yellow[:, :] = (230, 200, 20)
    out = by_size([(20, white), (20, white), (40, white), (20, yellow)])
    assert out["16-32"]["n"] == 2 and out["32-64"]["n"] == 1 and out["0-16"]["n"] == 0
