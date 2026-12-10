"""Prints drawn on players of a frame (design/16), on small synthetic frames:
torso and facing from keypoints, real prints removed by the repaint, prints
kept on the player's own pixels, occlusion and the label convention."""
from __future__ import annotations

import shutil

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from app.config import get_settings
from app.generic.registry.schema import ClubPack, Slot
from app.generic.synth import degrade as D
from app.generic.synth import frame_render as F
from app.generic.synth import printing as P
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
    base = {"generic_synth_blank_share": 0.0, "generic_synth_number_share": 0.0,
            "generic_synth_fold_shade": 0.0, "generic_synth_fake_erase_rate": 0.0,
            "generic_synth_layout_shuffle": 0.0, "generic_synth_slot_jitter": 0.0,
            "generic_synth_min_box_input_px": 4.0}
    return get_settings().model_copy(update={**base, **kw})


def _render(people, frame, extra=(), **kw):
    pack, slots = _pack()
    return F.render_frame(frame, people, list(extra), pack, slots, "home",
                          {"acme": [_logo()], "collar": [_logo()]}, np.random.default_rng(0), _settings(**kw))


def _red(im):
    return (im[..., 0] > 150) & (im[..., 1] < 80)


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
    front = P.layout(pack, slots, "home", "front", logos, rng, _settings())
    back = P.layout(pack, slots, "home", "back", logos, rng, _settings())
    assert [(s.brand, s.slot) for s in front] == [("acme", "chest_main")]
    assert {s.slot: s.uv[1] for s in back} == {"back_upper": 0.18, "collar_back": P.COLLAR_V}
    assert P.layout(pack, slots, "home", "front", {}, rng, _settings()) == []   # no artwork, no print


def test_shuffled_layouts_deal_logos_to_other_shirt_slots():
    pack, slots = _pack()
    logos = {"acme": [_logo()], "collar": [_logo()]}
    rng = np.random.default_rng(1)
    seen = {(s.brand, s.slot) for _ in range(40)
            for s in P.layout(pack, slots, "home", "back", logos, rng, _settings(generic_synth_layout_shuffle=1.0))}
    assert ("collar", "back_upper") in seen or ("acme", "collar_back") in seen


def test_real_prints_are_erased_and_stripes_kept():
    f, p = _frame_and_person()
    f[200:212, 110:290] = (200, 30, 30)                         # a hoop across the whole torso
    f[140:170, 180:220] = (20, 20, 160)                         # a real logo on the chest
    r = _render([p], f, generic_synth_blank_share=1.0)
    blue = (r.frame[..., 2] > 120) & (r.frame[..., 0] < 80)
    assert not blue[140:170, 180:220].any()                     # logo gone
    assert r.ignore[145:165, 185:215].all()                     # its spot: ignore, not background
    assert _red(r.frame)[200:212, 130:270].mean() > 0.9         # stripe kept
    assert not r.labels


def test_erase_takes_the_whole_print_soft_edges_and_light_strokes_included():
    f, p = _frame_and_person()
    word = Image.new("L", (110, 40), 0)                         # letters running together, inside the torso
    ImageDraw.Draw(word).text((4, 2), "KLGKLG", fill=255, font=ImageFont.load_default(size=30))
    soft = np.asarray(word.filter(ImageFilter.GaussianBlur(2)), np.float32)[..., None] / 255
    reg = f[150:190, 145:255].astype(np.float32)
    f[150:190, 145:255] = (reg * (1 - soft) + np.array([30, 30, 90]) * soft).astype(np.uint8)
    r = _render([p], f, generic_synth_blank_share=1.0)
    diff = np.abs(r.frame[150:190, 145:255].astype(int) - SHIRT).max(2)
    assert (diff > 25).mean() < 0.03 and diff.mean() < 5        # no legible ghost (stroke-only erase: 11 %, 10.5)


def test_a_busy_shirt_that_cannot_be_cleaned_is_ignored_not_erased():
    f, p = _frame_and_person()
    for x in range(132, 272, 12):
        f[120:300, x:x + 6] = (30, 30, 120)                     # stripes that stop mid-chest
    r = _render([p], f)
    assert not r.labels and r.ignore[p.mask].all() and np.array_equal(r.frame, f)


def test_pinstripes_and_a_hand_on_the_chest_are_not_erased():
    f, p = _frame_and_person()
    for x in range(130, 280, 20):
        f[80:380, x:x + 2] = (40, 40, 160)                      # thin pinstripes, collar to hem
    p.kpts[0] = (200, 70, 1)
    p.mask[60:80, 185:215] = True
    f[60:80, 185:215] = (190, 140, 110)                         # his face
    f[200:215, 150:185] = (190, 140, 110)                       # his hand on his chest ...
    f[203:211, 110:150] = (190, 140, 110)                       # ... and the forearm it comes in on
    r = _render([p], f, generic_synth_blank_share=1.0)
    stripes = (f[..., 2] > 120) & (f[..., 0] < 80)
    kept = (r.frame[..., 2] > 120) & (r.frame[..., 0] < 80)
    assert (kept & stripes).sum() > 0.9 * stripes.sum()
    assert np.abs(r.frame[203:212, 155:180].astype(int) - f[203:212, 155:180]).max() < 10


def test_erased_area_gets_the_fabrics_grain_not_more():
    from app.generic.synth import erase as E

    rng = np.random.default_rng(0)
    import cv2
    grain = cv2.GaussianBlur(rng.normal(0, 6, (200, 200)).astype(np.float32), (0, 0), 0.8)
    f = np.clip(150 + grain, 0, 255).astype(np.uint8)[..., None].repeat(3, 2)
    fab = np.ones((200, 200), bool)
    hole = np.zeros((200, 200), bool)
    hole[80:120, 60:140] = True
    f[hole] = 20
    fab &= ~hole
    E.erase(f, hole, fab, rng)
    g = f.astype(np.float32).mean(2)
    hp = g - cv2.GaussianBlur(g, (0, 0), 1.5)
    inner, outer = hp[88:112, 70:130].std(), hp[10:60, 10:190].std()
    assert 0.7 < inner / outer < 1.3


def test_print_lands_on_the_chest_and_only_on_the_player():
    f, p = _frame_and_person()
    r = _render([p], f)
    logo = [lb for lb in r.labels if lb.kind == "logo"]
    assert len(logo) == 1 and logo[0].visible > 0.95 and logo[0].ink > 25
    x0, y0, x1, y1 = logo[0].box
    assert 110 <= x0 < x1 <= 290 and 100 <= y0 < y1 <= 260      # inside the torso
    assert _red(r.frame).any() and not (_red(r.frame) & ~p.mask).any()


def test_boxed_artwork_is_printed_as_the_mark_alone():
    boxed = Image.new("RGBA", (120, 40), (20, 60, 200, 255))      # a blue box ...
    ImageDraw.Draw(boxed).text((10, 10), "ACME ACME", fill=(255, 255, 255, 255))
    f, p = _frame_and_person()
    pack, slots = _pack()
    r = F.render_frame(f, [p], [], pack, slots, "home", {"acme": [boxed], "collar": [boxed]},
                       np.random.default_rng(0), _settings(generic_synth_plate_share=0.0))
    blue = (r.frame[..., 2] > 150) & (r.frame[..., 0] < 80)
    assert any(lb.kind == "logo" for lb in r.labels) and blue.sum() < 30   # ... is not printed
    from app.generic import gallery as G
    assert G.strip_plate(_logo()) is None                           # no plate: nothing to strip


def test_a_player_in_front_hides_the_print_and_sets_the_label():
    f, p = _frame_and_person()
    for cover, kind in ((slice(110, 200), "logo"), (slice(110, 235), "weak")):
        front_mask = np.zeros((400, 400), bool)
        front_mask[120:300, cover] = True                       # stands in front of the chest
        back = Person(p.box, p.kpts, p.mask & ~front_mask)
        r = _render([back], f.copy(), extra=[front_mask])
        lab = [lb for lb in r.labels if lb.slot == "chest_main"][0]
        assert lab.kind == kind and lab.visible < 0.9
        assert not (_red(r.frame) & front_mask).any()


def test_the_print_never_covers_the_players_own_arm():
    f, p = _frame_and_person(arm_across=True)
    from app.generic.synth.people import arm_mask
    arms = arm_mask(p, (400, 400), 0.2 * 120)
    f[arms & p.mask] = (190, 140, 110)                          # a bare forearm, not shirt-coloured
    r = _render([p], f)
    assert not np.array_equal(r.frame[p.mask & ~arms], f[p.mask & ~arms])   # a print was drawn
    assert np.array_equal(r.frame[arms & p.mask], f[arms & p.mask])
    assert r.ignore[arms & p.mask].all()                        # the arm may carry a real logo


def test_ignore_is_a_mask_that_never_covers_the_shirt_or_a_positive():
    f, p = _frame_and_person()
    tiny = np.zeros((400, 400), bool)
    tiny[20:40, 20:30] = True
    k = np.zeros((17, 3), np.float32)
    k[5], k[6], k[11], k[12] = (24, 22, 1), (27, 22, 1), (24, 36, 1), (27, 36, 1)
    small = Person(np.array([20, 20, 30, 40], np.float32), k, tiny)
    r = _render([p, small], f)
    assert r.ignore[tiny].all()                                 # unused player: all of him
    assert r.ignore[300:380, 110:290][p.mask[300:380, 110:290]].all()   # below the hips
    x0, y0, x1, y1 = (round(c) for c in [lb for lb in r.labels if lb.kind == "logo"][0].box)
    assert not r.ignore[y0:y1, x0:x1].any()                     # never over a positive
    assert r.ignore[130:250, 150:250].mean() < 0.2              # the shirt stays a negative area


def test_players_off_the_pitch_are_ignored_but_not_for_what_is_under_their_feet():
    f, p = _frame_and_person()
    f[250:400][~p.mask[250:400]] = (90, 90, 90)                 # a steward on concrete
    r = _render([p], f)
    assert not r.labels and r.ignore[p.mask].all()
    g, q = _frame_and_person()
    g[380:400, 100:300] = (30, 30, 30)                          # a graphic right under the feet
    lying = np.zeros((400, 400), bool)
    lying[300:400, 290:400] = True                              # a player on the ground beside him
    g[lying] = (200, 200, 60)
    r = _render([q], g, extra=[lying])
    assert any(lb.kind == "logo" for lb in r.labels)


def test_bare_torso_is_judged_against_the_wearers_own_skin():
    amber = (130, 96, 35)                                       # inside the generic skin range
    f, p = _frame_and_person()
    f[p.mask] = amber
    f[60:80, 185:215] = (60, 40, 30)                            # his face, another tone
    p.kpts[0] = (200, 70, 1)
    p.mask[60:80, 185:215] = True
    assert F.analyse(f, p, p.mask, _settings()) is not None     # an amber kit is a shirt
    f[60:80, 185:215] = amber                                   # same tone as his face: bare
    assert F.analyse(f, p, p.mask, _settings()) is None
    b, o = _frame_and_person(front=False)
    b[o.mask] = amber
    o.kpts[8], o.kpts[10] = (120, 200, 1), (120, 240, 1)        # seen from behind: a forearm
    b[195:245, 112:128] = (60, 40, 30)
    assert F.analyse(b, o, o.mask, _settings()) is not None
    g, q = _frame_and_person()
    g[q.mask] = (200, 150, 120)                                 # skin-toned, no skin of his seen
    r = _render([q], g)
    assert not r.labels and r.ignore[q.mask].all()


def test_weak_prints_go_to_the_ignore_mask_not_to_the_labels():
    f, p = _frame_and_person()
    r = _render([p], f, generic_synth_min_ink_contrast=1000.0)
    lab = [lb for lb in r.labels if lb.slot == "chest_main"][0]
    x0, y0, x1, y1 = (round(c) for c in lab.box)
    assert lab.kind == "weak" and r.ignore[y0:y1, x0:x1].mean() > 0.5


def test_print_blur_matches_the_sharpness_of_a_real_print():
    from app.generic.synth import erase as E

    f, p = _frame_and_person()
    sh = F.analyse(f, p, p.mask, _settings())
    sp = P.layout(*_pack(), "home", "front", {"acme": [_logo()]}, np.random.default_rng(0), _settings())[0]
    wp = P.warp_print(sp, _logo(), sh.m, f.shape[:2], np.random.default_rng(0), _settings())
    x0, y0, x1, y1 = wp.box
    args = (f[y0:y1, x0:x1], wp, sh.region[y0:y1, x0:x1], sh.light[y0:y1, x0:x1])
    where = (wp.extent * sh.region[y0:y1, x0:x1]) > 0.3
    soft = E.sharpness(P.blend(*args, 3.4), where)
    crisp = E.sharpness(P.blend(*args, 0.0), where)
    assert P.match_blur(*args, soft) >= 2.6 and P.match_blur(*args, crisp) <= 0.5


def test_fake_erases_keep_away_from_prints():
    from app.generic.synth import erase as E

    f, p = _frame_and_person()
    keep = np.zeros((400, 400), bool)
    keep[100:260, 110:290] = True
    fab = p.mask.copy()
    m = E.fake_erase(f, fab, 30, np.random.default_rng(0), keep)
    assert m is None or not (m & keep).any()


def test_coco_rle_round_trip_and_ignore_pieces():
    from app.generic.synth import coco

    m = np.zeros((20, 30), bool)
    m[2:5, 3:9] = True
    m[10:18, 20:25] = True
    pieces = coco.ignore_annotations(m)
    assert sorted(a["area"] for a in pieces) == [18, 40] and all(a["iscrowd"] == 1 for a in pieces)
    mask_api = pytest.importorskip("pycocotools.mask")
    r = coco.rle(m)
    back = mask_api.decode(mask_api.frPyObjects(r, *r["size"]))
    assert np.array_equal(back.astype(bool), m)


def test_shirt_light_keeps_shading_and_drops_prints():
    from app.generic.synth import erase as E

    f, p = _frame_and_person()
    f[130:200, 150:250] = (20, 20, 160)                         # a print larger than the window
    f[:, 200:290] = (f[:, 200:290] * 0.7).astype(np.uint8)       # the right side in shadow
    fab = E.fabric_mask(f, p.mask, SHIRT)
    light = E.shirt_light(f, fab, 31)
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


def test_realism_by_size_buckets_and_skips_saturated_shirts():
    from app.generic.synth.realism import by_size

    white = np.full((40, 80, 3), 230, np.uint8)
    white[15:25, 10:70] = 30
    yellow = white.copy()
    yellow[:, :] = (230, 200, 20)
    out = by_size([(20, white), (20, white), (40, white), (20, yellow)])
    assert out["16-32"]["n"] == 2 and out["32-64"]["n"] == 1 and out["0-16"]["n"] == 0


def test_an_erased_print_takes_the_shirts_own_weave_not_a_flat_fill():
    # a fabric with a visible weave and folds: inpainting smooths it away and a
    # detector reads the flat patch (review 13); the hole gets the same weave back
    from app.generic.synth import erase as E

    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:240, 0:240].astype(np.float32)
    weave = 8 * np.sin(xx * 2 * np.pi / 4) * np.sin(yy * 2 * np.pi / 4) + 10 * np.sin(xx * 2 * np.pi / 15 + yy / 9)
    f = np.clip(150 + weave, 0, 255).astype(np.uint8)[..., None].repeat(3, 2)
    hole = np.zeros((240, 240), bool)
    hole[100:140, 80:160] = True
    f[hole] = 20
    fab = ~hole
    E.erase(f, hole, fab, rng, texture_sigma=2.5)
    g = f.astype(np.float32).mean(2)
    import cv2
    hp = g - cv2.GaussianBlur(g, (0, 0), 2.5)
    inner, outer = hp[106:134, 88:152].std(), hp[10:80, 10:230].std()
    assert 0.8 < inner / outer < 1.25                           # the weave is back at its own strength
    assert abs(g[106:134, 88:152].mean() - 150) < 6             # on the shirt's colour, no print left
