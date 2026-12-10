"""Render profile (design/16 §2.8): ink, contrast and compression measured on
the footage itself and applied to the drawn prints. Small synthetic frames."""
from __future__ import annotations

import shutil

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from app.config import get_settings
from app.generic.synth import degrade as D
from app.generic.synth import frame_render as F
from app.generic.synth import profile as R
from test_generic_frame_render import SHIRT, _frame_and_person, _logo, _pack, _settings

NAVY = (62, 66, 92)              # a navy print as a broadcast shows it (Lab chroma ~17)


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
    """Real prints as (base, ink, contrast, short px[, fill, weight]); lettering-like by default."""
    return R.Profile("v.mp4", prints=[R.PrintStat(*q) if len(q) > 4 else R.PrintStat(*q, 0.5, 0.15)
                                      for q in prints])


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


def test_a_print_weaker_than_the_videos_real_ones_is_inked_stronger_within_a_bound():
    f, p = _frame_and_person()
    pack, slots = _pack()
    word = Image.new("RGBA", (160, 50), (0, 0, 0, 0))
    ImageDraw.Draw(word).text((4, 4), "ACME", fill=(200, 20, 20, 255), font=ImageFont.load_default(size=40))
    logos = {"acme": [word], "collar": [_logo()]}
    kw = dict(generic_synth_profile_ink_share=1.0, generic_synth_min_ink_contrast=0.0,
              generic_synth_print_blur_px=[1.5, 1.5], generic_synth_profile_min_contrast=0.0)
    pale = (205, 205, 215)                                     # the ink as seen: washed out
    strong = _profile((SHIRT, pale, 45.0, 30.0))               # real prints read far stronger

    def contrast(prof, **more):
        r = F.render_frame(f.copy(), [p], [], pack, slots, "home", logos, np.random.default_rng(0),
                           _settings(**kw, **more), prof)
        return r.labels[0].contrast
    as_seen = contrast(strong, generic_synth_profile_max_reink=1.0)    # the seen ink, not pushed
    pushed = contrast(strong)
    assert 1.15 * as_seen < pushed <= 1.6 * as_seen + 1        # pushed, by no more than MAX_REINK 1.5


def test_pushing_an_ink_changes_its_lightness_not_its_hue_or_chroma():
    navy, white = (60, 70, 120), (235, 235, 235)
    pushed = R.push_lightness(navy, white, 1.5)
    a = R._lab(np.array([navy, pushed, white]))[:2]
    assert a[1, 0] < a[0, 0] - 5                              # darker, away from the white shirt
    assert abs(a[1, 1] - a[0, 1]) < 4 and abs(a[1, 2] - a[0, 2]) < 4   # same a*, b*
    assert R.push_lightness(navy, white, 1.0) == pytest.approx(navy, abs=2)


def test_only_neutral_real_inks_are_references():
    rng = np.random.default_rng(0)
    trim = _profile((SHIRT, (200, 40, 50), 45.0, 40.0))         # red: a sponsor ink or a piece of red trim
    fold = _profile(((200, 150, 40), (160, 115, 20), 25.0, 40.0))   # a darker shade of an amber shirt
    letters = _profile((SHIRT, NAVY, 30.0, 30.0))
    assert R.ink_for(trim, SHIRT, rng, 20, 15, 16, 20.0) is None
    assert R.ink_for(fold, (200, 150, 40), rng, 20, 15, 16, 20.0) is None
    assert R.contrast_for(trim, SHIRT, 30.0, rng, 20, 16, 20.0) is None
    assert R.ink_for(letters, SHIRT, rng, 20, 15, 16, 20.0) == NAVY


def test_shape_of_measures_stroke_weight():
    import cv2

    thin = np.zeros((60, 120), np.uint8)
    cv2.putText(thin, "KLG", (8, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.6, 1, 2)
    bold = np.zeros((60, 120), np.uint8)
    cv2.putText(bold, "KLG", (8, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.6, 1, 7)
    patch = np.zeros((60, 120), bool)
    patch[10:50, 10:110] = True
    w_thin, w_bold = R.shape_of(thin.astype(bool), thin.astype(bool))[1], R.shape_of(bold.astype(bool), bold.astype(bool))[1]
    assert w_bold > 2 * w_thin and R.shape_of(patch, patch) == pytest.approx((1.0, 1.0), abs=0.1)


def test_a_redrawn_number_takes_the_ink_of_number_sized_prints():
    # small prints read lighter (blurred into the shirt) than big ones (review 11)
    white = (225, 225, 230)
    prof = _profile((white, (110, 110, 120), 30.0, 22.0), (white, (115, 112, 120), 28.0, 26.0),
                    (white, (55, 55, 65), 55.0, 80.0))
    s = get_settings()
    rng = np.random.default_rng(0)
    assert all(F.number_ink(prof, white, rng, s) == (55, 55, 65) for _ in range(10))
    small = _profile((white, (110, 110, 120), 30.0, 22.0))
    assert F.number_ink(small, white, rng, s) == (110, 110, 120)     # none that big: any reference
    assert F.number_ink(None, white, rng, s) == (20, 20, 20)         # no profile: black on a light shirt


def test_on_a_mid_tone_shirt_inks_follow_the_side_the_videos_prints_take():
    # a white kit in shadow (L* ~60): real prints on it are dark; a light
    # highlight "print" must not make a white mark (review 12)
    shade = (150, 150, 155)
    prof = _profile((shade, (40, 40, 45), 40.0, 30.0), (shade, (45, 45, 50), 38.0, 28.0),
                    (shade, (50, 48, 55), 35.0, 26.0), (shade, (235, 235, 240), 40.0, 30.0))
    assert R.ink_side(prof, shade, 25.0, 15.0, 16.0) == -1
    rng = np.random.default_rng(0)
    inks = {R.ink_for(prof, shade, rng, 25.0, 15.0, 16.0) for _ in range(40)}
    assert (235, 235, 240) not in inks and inks
    mixed = _profile((shade, (40, 40, 45), 40.0, 30.0), (shade, (235, 235, 240), 40.0, 30.0))
    assert R.ink_side(mixed, shade, 25.0, 15.0, 16.0) == 0       # no clear side: both kept
