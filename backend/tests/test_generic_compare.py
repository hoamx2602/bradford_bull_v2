"""Print prefilter, stroke weight and the review sheets (design/16 §2.6, §5.2)."""
from __future__ import annotations

import numpy as np
import pytest

from app.generic.synth import compare as C
from app.generic.synth import printing as P
from app.generic.synth import realism


def _lines(width: int = 1200, period: int = 60, stroke: int = 12) -> np.ndarray:
    art = np.zeros((300, width, 4), np.float32)
    for x in range(period // 2, width, period):
        art[:, x:x + stroke, 3] = 255
    return P._stack(art, None)


@pytest.mark.parametrize("target", [40, 80, 160])
def test_a_large_logo_shrunk_to_a_few_pixels_keeps_its_ink_and_thin_strokes_stay_faint(target):
    # strokes 1/5 of the art; at 40 px wide each is 0.4 px: it must come out as
    # a faint 0.4 line, not a full-ink pixel or nothing (point sampling: 0.44 ink, max 1)
    dst = np.array([[10, 10], [10 + target, 10], [10 + target, 10 + target / 4], [10, 10 + target / 4]],
                   np.float32)
    wp = P._warp(_lines(), dst, (200, 400))
    a = wp.stack[..., 3] / 255.0
    inner = a[2:-2, 2:-2]
    assert inner.mean() == pytest.approx(0.2, abs=0.03)
    stroke_px = 12 / 1200 * target
    assert inner.max() <= min(1.0, stroke_px) + 0.15


def test_prefilter_leaves_art_already_small_enough_alone():
    st = _lines(width=60, period=20, stroke=4)
    dst = np.array([[0, 0], [120, 0], [120, 400], [0, 400]], np.float32)   # art 60 x 300
    assert P.prefilter(st, dst, 1.0) is st


def _word(stroke: int, h: int = 40, w: int = 110) -> np.ndarray:
    img = np.full((h, w, 3), 225, np.uint8)
    t, b = 6, h - 6
    for x in (8, 38, 62, 92):                      # four uprights and two bars, "H H"
        img[t:b, x:x + stroke] = 40
    for x0, x1 in ((8, 38), (62, 92)):
        img[h // 2 - stroke // 2:h // 2 + (stroke + 1) // 2, x0:x1 + stroke] = 40
    return img


def test_stroke_weight_tells_bold_from_thin_lettering():
    thin, bold = realism.stroke_stats(_word(2)), realism.stroke_stats(_word(6))
    assert thin and bold
    assert bold[0] > 2 * thin[0] and bold[1] > thin[1]
    assert realism.stroke_stats(np.full((40, 110, 3), 200, np.uint8)) is None    # plain fabric


def _crop(stroke: int, brand: str = "acme", clip: str = "clipA") -> C.Crop:
    img = _word(stroke)
    return C.Crop(img, 40.0, brand, clip, np.pad(img, ((40, 40), (60, 60), (0, 0)), constant_values=200))


def test_metrics_ratio_is_one_for_alike_crops_and_flags_bolder_strokes():
    real = [_crop(2), _crop(3)]
    same = C.metrics([_crop(2), _crop(3)], real)
    assert same["all"]["ratio"]["weight"] == pytest.approx(1.0, abs=0.05)
    bold = C.metrics([_crop(6), _crop(7)], real)
    assert bold["brand"]["acme"]["ratio"]["weight"] > 1.5
    assert bold["clip"]["clipA"]["real"]["n"] == 2


def test_sheets_pair_real_and_synthetic_at_one_zoom():
    syn, real = [_crop(6) for _ in range(3)] + [_crop(4, "other")], [_crop(2) for _ in range(5)]
    pages = C.brand_sheets(syn, real, zoom=3, page_h=900)
    assert pages and pages[0].size == (1900, 900)
    a = np.asarray(pages[0])
    assert (a[6:6 + 40 * 3, 170:170 + 110 * 3] != 20).any()    # first real crop at 3x
    assert C.context_sheets(syn, real) and C.erase_sheets([(_word(2), _word(1), "clipA")])
    assert C.erase_sheets([]) == []
