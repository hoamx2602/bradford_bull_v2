"""Shorts, sleeve and sock panels of the synthetic frames (design/16 §2.9)."""
from __future__ import annotations

from datetime import date

import numpy as np
import pytest
from PIL import Image, ImageDraw

from app.config import get_settings
from app.generic.registry.schema import Brand, ClubPack, Slot
from app.generic.synth import frame_render as F
from app.generic.synth import limbs as M
from app.generic.synth.people import Person, torso

PITCH, SHIRT, SHORTS, SOCK, SKIN = (40, 120, 40), (235, 235, 235), (30, 40, 160), (200, 170, 20), (190, 130, 100)


def _player(facing: str = "front") -> tuple[np.ndarray, Person]:
    """A standing player on grass: shirt, shorts to above the knee, bare knees, socks."""
    frame = np.full((600, 400, 3), PITCH, np.uint8)
    mask = np.zeros((600, 400), bool)

    def paint(x0, y0, x1, y1, colour):
        frame[y0:y1, x0:x1] = colour
        mask[y0:y1, x0:x1] = True

    paint(140, 90, 260, 250, SHIRT)
    paint(105, 100, 140, 180, SHIRT)                  # sleeves
    paint(260, 100, 295, 180, SHIRT)
    paint(105, 180, 135, 250, SKIN)
    paint(265, 180, 295, 250, SKIN)
    paint(145, 250, 255, 360, SHORTS)
    for x in (150, 210):
        paint(x, 360, x + 40, 420, SKIN)
        paint(x, 420, x + 40, 540, SOCK)
    paint(175, 40, 225, 90, SKIN)                     # head
    k = np.zeros((17, 3), np.float32)
    k[:, 2] = 0.9
    # COCO left = the wearer's left = viewer's right when seen from the front
    right_x = {"front": 1, "back": -1}[facing]
    for i, (dx, y) in {0: (0, 65), 5: (55, 105), 7: (75, 180), 9: (80, 245), 11: (32, 248),
                       13: (30, 385), 15: (30, 520)}.items():
        k[i, :2] = (200 + right_x * dx, y)
        if i:
            k[i + 1, :2] = (200 - right_x * dx, y)
    return frame, Person(np.array([100, 40, 300, 540], np.float32), k, mask)


def _pack() -> tuple[ClubPack, dict[str, Slot]]:
    slots = {
        "shorts_front_l": Slot(garment="shorts", side="front", anchors={"front": ["shorts-front-r"]}, max_area_cm2=100),
        "shorts_back_upper": Slot(garment="shorts", side="back", anchors={"back": ["shorts-back"]}, max_area_cm2=200),
        "sleeve_l": Slot(garment="shirt", side="both",
                         anchors={"front": ["sleeve-r"], "back": ["sleeve-l"]}, max_area_cm2=100),
        "sock_upper": Slot(garment="socks", side="both",
                           anchors={"front": ["sock-l", "sock-r"], "back": ["sock-l", "sock-r"]}, max_area_cm2=60),
    }
    pack = ClubPack(club="c", name="C", league="l", season="2026", valid_from=date(2026, 1, 1),
                    kits={"home": {"images": [{"file": "k.jpg", "views": ["front"]}]}},
                    brands={"seat": Brand(name="Seat", slots={"home": ["shorts_back_upper"]}),
                            "thigh": Brand(name="Thigh", slots={"home": ["shorts_front_l"]}),
                            "arm": Brand(name="Arm", slots={"home": ["sleeve_l"]}),
                            "calf": Brand(name="Calf", slots={"home": ["sock_upper"]})})
    return pack, slots


def _logo() -> Image.Image:
    im = Image.new("RGBA", (120, 60), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    for x in (8, 46, 84):
        d.rectangle([x, 6, x + 26, 54], fill=(10, 10, 10, 255))
    return im


@pytest.fixture
def settings():
    return get_settings().model_copy(update={"generic_synth_layout_shuffle": 0.0, "generic_synth_blank_share": 0.0,
                                             "generic_synth_fake_erase_rate": 0.0, "generic_synth_slot_jitter": 0.0})


def test_panels_cover_the_joints_they_hang_from(settings):
    _, p = _player()
    by_name = {pn.name: pn for pn in M.panels(p, torso(p), settings)}
    assert set(by_name) == {"shorts", "sleeve-l", "sleeve-r", "sock-l", "sock-r"}
    shorts = by_name["shorts"].quad
    assert shorts[0, 0] < 168 and shorts[1, 0] > 232          # wider than the hip keypoints
    assert 330 < shorts[2, 1] < 385                           # hem above the knee
    assert by_name["sock-l"].quad[:, 0].mean() < by_name["sock-r"].quad[:, 0].mean()
    assert by_name["sleeve-l"].quad[:, 0].mean() < 200 < by_name["sleeve-r"].quad[:, 0].mean()


def test_no_knees_no_shorts_or_socks(settings):
    _, p = _player()
    p.kpts[13:, 2] = 0.0
    assert {pn.name for pn in M.panels(p, torso(p), settings)} == {"sleeve-l", "sleeve-r"}


@pytest.mark.parametrize("facing,expected", [
    ("front", {("shorts", "shorts_front_l"), ("sleeve-r", "sleeve_l"), ("sock-l", "sock_upper"), ("sock-r", "sock_upper")}),
    ("back", {("shorts", "shorts_back_upper"), ("sleeve-l", "sleeve_l"), ("sock-l", "sock_upper"), ("sock-r", "sock_upper")}),
])
def test_each_slot_lands_on_its_viewer_side(settings, facing, expected):
    _, p = _player(facing)
    pack, slots = _pack()
    logos = {k: [_logo()] for k in pack.brands}
    got = {(pn.name, sp.slot) for pn in M.panels(p, torso(p), settings)
           for sp in M.layout(pn, pack, slots, "home", logos, np.random.default_rng(0), settings)}
    assert got == expected


@pytest.mark.parametrize("facing,slots_drawn", [("front", {"shorts_front_l", "sleeve_l", "sock_upper"}),
                                                ("back", {"shorts_back_upper", "sleeve_l", "sock_upper"})])
def test_render_labels_logos_below_and_beside_the_torso(settings, facing, slots_drawn):
    frame, p = _player(facing)
    pack, slots = _pack()
    logos = {k: [_logo()] for k in pack.brands}
    r = F.render_frame(frame, [p], [], pack, slots, "home", logos, np.random.default_rng(1), settings)
    positives = [lb for lb in r.labels if lb.kind == "logo"]
    assert slots_drawn <= {lb.slot for lb in positives}
    for lb in positives:                                      # a positive is never ignored
        x0, y0, x1, y1 = (int(v) for v in lb.box)
        assert r.ignore[y0:y1, x0:x1].mean() < 0.2
    assert not r.ignore[300:320, 180:220].any()               # the shorts were cleaned: background again
    assert (np.abs(r.frame[360:415, 150:190].astype(int) - np.array(SKIN)) < 30).all()   # bare knee untouched


def test_a_hand_on_the_shorts_is_neither_printed_nor_cleaned(settings):
    frame, p = _player()
    frame[255:330, 150:195] = SKIN                    # a hand and forearm over the left leg
    p.kpts[9, :2] = (170, 290)                        # wearer's right wrist, viewer's left
    p.kpts[10, :2] = (170, 290)
    pack, slots = _pack()
    logos = {k: [_logo()] for k in pack.brands}
    r = F.render_frame(frame, [p], [], pack, slots, "home", logos, np.random.default_rng(1), settings)
    assert (r.frame[270:310, 155:185] == np.array(SKIN)).all()


def test_no_skin_seen_leaves_the_lower_body_ignored(settings):
    frame, p = _player("back")
    p.kpts[[9, 10], 2] = 0.0                          # no forearm, and no face from behind
    pack, slots = _pack()
    logos = {k: [_logo()] for k in pack.brands}
    r = F.render_frame(frame, [p], [], pack, slots, "home", logos, np.random.default_rng(1), settings)
    assert r.ignore[300:320, 180:220].all()


def test_enclosed_keeps_prints_and_drops_what_borders_the_cloth():
    fabric = np.zeros((40, 40), bool)
    fabric[5:30, 5:30] = True
    fabric[12:20, 12:22] = False                      # a print inside
    got = M.enclosed(fabric, 3)
    assert got[15, 16] and not got[35, 16] and not got[2, 2]


def test_limbs_off_leaves_the_lower_body_ignored(settings):
    frame, p = _player()
    pack, slots = _pack()
    logos = {k: [_logo()] for k in pack.brands}
    off = settings.model_copy(update={"generic_synth_limbs": False})
    r = F.render_frame(frame, [p], [], pack, slots, "home", logos, np.random.default_rng(1), off)
    assert not r.labels
    assert r.ignore[300:320, 180:220].all()


def test_kit_logos_pick_the_variant_printed_on_that_kit():
    b = Brand(name="B", logos=["a.png", "b.png"], kit_logos={"home": ["a.png"]})
    assert b.logos_on("home") == ["a.png"]
    assert b.logos_on("away") == ["a.png", "b.png"]
    with pytest.raises(ValueError, match="not listed"):
        Brand(name="B", logos=["a.png"], kit_logos={"home": ["c.png"]})


def test_only_brands_worn_on_the_kit_lend_their_artwork():
    # The layout shuffle deals any loaded artwork into any slot, so an away-only
    # sponsor must not be loaded for a home render (it was: Floor Tonic).
    pack = ClubPack(
        club="c", name="C", league="l", season="s", valid_from=date(2025, 1, 1),
        kits={k: {"name": k, "images": [{"file": "k.jpg", "views": ["front"]}]} for k in ("home", "away")},
        brands={"both": {"name": "Both", "logos": ["h.png", "a.png"], "slots": {"home": ["s1"], "away": ["s1"]},
                         "kit_logos": {"home": ["h.png"], "away": ["a.png"]}},
                "away_only": {"name": "Away only", "logos": ["x.png"], "slots": {"away": ["s2"]}}},
    )
    assert pack.artwork_on("home") == {"both": ["h.png"]}
    assert pack.artwork_on("away") == {"both": ["a.png"], "away_only": ["x.png"]}
    with pytest.raises(KeyError):
        pack.artwork_on("hom")
