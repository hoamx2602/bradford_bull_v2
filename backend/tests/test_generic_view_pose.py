"""View angles of the printed shirt (design/15 §2.5): roll, yaw and pitch
turn the print as a camera would see it, without exposing empty or mirrored
corners around the logo."""
from __future__ import annotations

import numpy as np
from PIL import Image

from app.config import get_settings
from app.generic.synth import view_pose as VP
from app.generic.synth.kit_paste import KitSample

FABRIC = (230, 230, 230)


def _sample(w: int = 600, h: int = 600, lw: int = 240, lh: int = 80) -> KitSample:
    fab = np.full((h, w, 3), FABRIC, np.float32)
    img = fab.copy()
    alpha = np.zeros((h, w), np.float32)
    x0, y0 = (w - lw) // 2, (h - lh) // 2
    img[y0:y0 + lh, x0:x0 + lw] = (200, 20, 20)
    alpha[y0:y0 + lh, x0:x0 + lw] = 1.0
    u8 = lambda a: Image.fromarray(a.astype(np.uint8))  # noqa: E731
    return KitSample(u8(img), (x0, y0, x0 + lw, y0 + lh), "file", alpha, u8(fab))


def _wh(s: KitSample) -> tuple[int, int]:
    return s.box[2] - s.box[0], s.box[3] - s.box[1]


def test_square_on_view_keeps_the_logo():
    t = VP.turn(_sample(), VP.ViewAngles(), focal=4.0)
    assert abs(_wh(t)[0] - 240) <= 2 and abs(_wh(t)[1] - 80) <= 2


def test_roll_of_a_quarter_turn_stands_a_wide_logo_up():
    w, h = _wh(VP.turn(_sample(), VP.ViewAngles(roll=np.pi / 2), focal=4.0))
    assert abs(w - 80) <= 3 and abs(h - 240) <= 3


def test_roll_of_45_degrees_widens_the_axis_aligned_box():
    # a rolled logo's detection box takes in more of its surroundings
    w, h = _wh(VP.turn(_sample(), VP.ViewAngles(roll=np.pi / 4), focal=50.0))
    assert w * h > 1.8 * 240 * 80


def test_yaw_foreshortens_across_and_pitch_up_down():
    yw, yh = _wh(VP.turn(_sample(), VP.ViewAngles(yaw=np.radians(60)), focal=50.0))
    assert abs(yw / 240 - 0.5) < 0.05 and abs(yh - 80) <= 4
    pw, ph = _wh(VP.turn(_sample(), VP.ViewAngles(pitch=np.radians(60)), focal=50.0))
    assert abs(ph / 80 - 0.5) < 0.06 and abs(pw - 240) <= 6


def test_turning_never_shows_an_empty_or_mirrored_logo_corner():
    # logo near the patch edge, steep turn: everything outside the logo box is fabric
    s = _sample(w=300, h=120, lw=240, lh=80)
    t = VP.turn(s, VP.ViewAngles(roll=0.7, yaw=0.8, pitch=0.5), focal=4.0)
    a = np.asarray(t.image).astype(int)
    x0, y0, x1, y1 = t.box
    out = np.ones(a.shape[:2], bool)
    out[max(0, y0 - 2):y1 + 2, max(0, x0 - 2):x1 + 2] = False
    assert (np.abs(a[out] - FABRIC).max(axis=1) < 12).all()
    assert (np.asarray(t.fabric).astype(int) - FABRIC).__abs__().max() < 12


def test_angle_sampling_respects_the_settings():
    s = get_settings().model_copy(update={"generic_synth_roll_sd_deg": 10.0, "generic_synth_roll_wide_share": 0.0,
                                          "generic_synth_yaw_max_deg": 40.0, "generic_synth_pitch_max_deg": 0.0})
    rng = np.random.default_rng(0)
    a = [VP.sample_angles(rng, s) for _ in range(2000)]
    roll = np.degrees([x.roll for x in a])
    assert 8 < roll.std() < 12 and max(abs(np.degrees(x.yaw)) for x in a) <= 40 and all(x.pitch == 0 for x in a)
    wide = s.model_copy(update={"generic_synth_roll_wide_share": 1.0})
    roll_w = np.degrees([VP.sample_angles(rng, wide).roll for _ in range(2000)])
    assert (np.abs(roll_w) > 45).mean() > 0.4                 # uniform up to 90
