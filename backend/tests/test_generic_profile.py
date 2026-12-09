"""Render profile (design/16 §2.8): ink, contrast and compression measured on
the footage itself and applied to the drawn prints. Small synthetic frames."""
from __future__ import annotations

import shutil

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from app.generic.synth import degrade as D
from app.generic.synth import frame_render as F
from app.generic.synth import profile as R
from test_generic_frame_render import SHIRT, _frame_and_person, _logo, _pack, _settings

NAVY = (30, 40, 90)


def _printed_shirt(ink=NAVY):
    f, p = _frame_and_person()
    f[150:170, 160:240] = ink                                   # a real print on the chest
    return f, p


def test_print_contrast_reads_the_ink_core_not_its_soft_edge():
    import cv2

    f, p = _printed_shirt()
    strokes = np.zeros((400, 400), bool)
    strokes[146:174, 156:244] = True                            # mask a little wider than the ink
    soft = cv2.GaussianBlur(f, (0, 0), 1.5)
    c, ink = R.print_contrast(soft, strokes, p.mask)
    lab = R._lab(np.array([NAVY, SHIRT]))
    assert c > 0.7 * np.linalg.norm(lab[0] - lab[1])
    assert np.abs(np.array(ink) - NAVY).max() < 40


def test_measure_prints_finds_the_ink_on_its_shirt():
    f, p = _printed_shirt()
    sh = F.analyse(f, p, p.mask, _settings())
    stats = R.measure_prints(f, [sh])
    assert len(stats) == 1
    st = stats[0]
    assert np.abs(np.array(st.base) - SHIRT).max() < 10 and np.abs(np.array(st.ink) - NAVY).max() < 15
    assert 15 <= st.short_px <= 30


def _profile(*prints):
    return R.Profile("v.mp4", prints=[R.PrintStat(*q) for q in prints])


def test_ink_comes_from_shirts_of_the_same_colour_and_is_none_elsewhere():
    p = _profile((SHIRT, NAVY, 40.0, 20.0), ((20, 20, 20), (240, 240, 240), 60.0, 20.0))
    rng = np.random.default_rng(0)
    assert R.ink_for(p, (230, 232, 228), rng, 20, 15, 16) == NAVY
    assert R.ink_for(p, (25, 22, 20), rng, 20, 15, 16) == (240, 240, 240)
    assert R.ink_for(p, (200, 30, 30), rng, 20, 15, 16) is None          # a red shirt: never seen
    assert R.ink_for(_profile((SHIRT, NAVY, 5.0, 20.0)), SHIRT, rng, 20, 15, 16) is None   # too faint to trust
    assert R.ink_for(None, SHIRT, rng, 20, 15, 16) is None
    assert R.ink_for(_profile((SHIRT, NAVY, 40.0, 8.0)), SHIRT, rng, 20, 15, 16) is None   # a fold, not a logo


def test_contrast_target_prefers_prints_of_about_the_same_size_and_skips_specks():
    p = _profile((SHIRT, NAVY, 50.0, 60.0), (SHIRT, NAVY, 30.0, 20.0), (SHIRT, NAVY, 8.0, 6.0))
    rng = np.random.default_rng(0)
    assert R.contrast_for(p, SHIRT, 18.0, rng, 20, 16) == 30.0
    assert R.contrast_for(p, SHIRT, 10.0, rng, 20, 16) == 30.0        # small prints: the smallest real logos
    assert R.contrast_for(p, SHIRT, 70.0, rng, 20, 16) == 50.0
    assert R.contrast_for(p, SHIRT, 300.0, rng, 20, 16) in (30.0, 50.0)   # none that size: any


def test_drawn_prints_take_the_videos_ink_and_no_more_contrast_than_its_prints():
    f, p = _frame_and_person()
    pack, slots = _pack()
    word = Image.new("RGBA", (160, 50), (0, 0, 0, 0))            # lettering: recolourable, unlike a blob
    ImageDraw.Draw(word).text((4, 4), "ACME", fill=(200, 20, 20, 255), font=ImageFont.load_default(size=40))
    logos = {"acme": [word], "collar": [_logo()]}
    s = _settings(generic_synth_profile_ink_share=1.0, generic_synth_min_ink_contrast=0.0)
    free = F.render_frame(f.copy(), [p], [], pack, slots, "home", logos, np.random.default_rng(0), s)
    prof = _profile((SHIRT, NAVY, 20.0, 20.0), (SHIRT, NAVY, 20.0, 40.0))
    r = F.render_frame(f.copy(), [p], [], pack, slots, "home", logos, np.random.default_rng(0), s, prof)
    lab, lab_free = r.labels[0], free.labels[0]
    assert lab_free.contrast > 30 and lab.contrast <= 20.0 * 1.15     # red at full strength vs the video's
    x0, y0, st = r.strokes[0]
    core = r.frame[y0:y0 + st.shape[0], x0:x0 + st.shape[1]][st]
    assert core[:, 2].mean() > core[:, 0].mean()                       # navy-ish, not the file's red


def test_profile_round_trips_through_json(tmp_path):
    p = _profile((SHIRT, NAVY, 12.5, 20.0))
    p.crf = [27, 29]
    p.save(tmp_path / "p.json")
    q = R.Profile.load(tmp_path / "p.json")
    assert q.crf == [27, 29] and q.prints[0].ink == NAVY and q.prints[0].contrast == 12.5


def test_crf_calibration_picks_the_quality_whose_size_matches():
    sizes = {c: int(1e6 * 0.85 ** c) for c in range(10, 50)}
    frame = np.zeros((8, 8, 3), np.uint8)
    assert R.calibrate_crf(frame, sizes[30], encode=lambda _, c: sizes[c]) == 30
    assert R.calibrate_crf(frame, sizes[31], encode=lambda _, c: sizes[c]) in (30, 32)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_crf_calibration_recovers_the_encoder_quality():
    rng = np.random.default_rng(0)
    import cv2

    f = cv2.GaussianBlur(rng.integers(0, 255, (128, 160, 3)).astype(np.uint8), (0, 0), 2)
    assert abs(R.calibrate_crf(f, R.h264_bytes(f, 30)) - 30) <= 2


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_broadcast_uses_the_videos_crf_and_its_own_resolution():
    f = np.full((64, 96, 3), 128, np.uint8)
    _, info = D.broadcast(f, np.random.default_rng(0), _settings(), [31])
    assert info["crf"] == 31 and info["scale"] == 1.0 and info["source"] == "profile"


def test_a_print_weaker_than_the_videos_real_ones_is_inked_stronger():
    f, p = _frame_and_person()
    pack, slots = _pack()
    word = Image.new("RGBA", (160, 50), (0, 0, 0, 0))
    ImageDraw.Draw(word).text((4, 4), "ACME", fill=(200, 20, 20, 255), font=ImageFont.load_default(size=40))
    logos = {"acme": [word], "collar": [_logo()]}
    s = _settings(generic_synth_profile_ink_share=1.0, generic_synth_min_ink_contrast=0.0,
                  generic_synth_print_blur_px=[1.5, 1.5])
    pale = (205, 205, 215)                                     # the ink as seen: washed out
    weak = _profile((SHIRT, pale, 16.0, 20.0), (SHIRT, pale, 16.0, 40.0))
    strong = _profile((SHIRT, pale, 16.0, 20.0), (SHIRT, pale, 16.0, 40.0), (SHIRT, pale, 45.0, 30.0))
    strong.prints = [q for q in strong.prints if q.contrast == 45.0] + [R.PrintStat(SHIRT, pale, 16.0, 5.0)]
    a = F.render_frame(f.copy(), [p], [], pack, slots, "home", logos, np.random.default_rng(0), s, weak)
    b = F.render_frame(f.copy(), [p], [], pack, slots, "home", logos, np.random.default_rng(0), s, strong)
    assert b.labels[0].contrast > a.labels[0].contrast + 10 and b.labels[0].contrast > 25   # bounded by MAX_REINK
