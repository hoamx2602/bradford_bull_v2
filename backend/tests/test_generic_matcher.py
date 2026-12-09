"""Day-0 matcher B0 pieces (design/14): gallery renders, OCR text matching, the
candidate-constrained decision and the E0 summary. No model weights needed."""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageDraw

from app.generic import gallery as G
from app.generic import ocr
from app.generic.evaluate import Crop, size_bucket, summarise
from app.generic.matcher_b0 import Gallery, decide, match_normalise


def _logo_jpg(tmp_path, bg=(255, 255, 255)):
    im = Image.new("RGB", (120, 60), bg)
    ImageDraw.Draw(im).rectangle([30, 15, 90, 45], fill=(200, 0, 0))
    p = tmp_path / "logo.jpg"
    im.save(p, quality=95)
    return p


def test_plain_background_of_a_jpeg_is_keyed_out(tmp_path):
    logo = G.load_logo(_logo_jpg(tmp_path))
    a = np.asarray(logo.getchannel("A"))
    # cropped to the red block (plus soft edge); corners of the crop transparent-ish
    assert logo.width < 120 and logo.height < 60
    assert a[a.shape[0] // 2, a.shape[1] // 2] == 255


def test_png_alpha_is_kept_and_trimmed(tmp_path):
    im = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
    ImageDraw.Draw(im).rectangle([20, 40, 79, 59], fill=(0, 0, 255, 255))
    p = tmp_path / "l.png"
    im.save(p)
    assert G.load_logo(p).size == (60, 20)


@pytest.mark.parametrize("short_px", [16, 32, 64])
def test_render_has_the_requested_logo_size(short_px):
    logo = Image.new("RGBA", (200, 50), (255, 0, 0, 255))
    im = G.render(logo, (255, 255, 255), short_px, np.random.default_rng(0), pad=0.1)
    # short side of the render = logo short side + padding of 10 % of the LONG side, both sides
    expected = short_px + 2 * 0.1 * 200 * short_px / 50
    assert abs(im.height - expected) <= 2


def test_broadcastise_count_and_determinism():
    logo = Image.new("RGBA", (80, 40), (0, 120, 0, 255))
    a = G.broadcastise(logo, [(255, 255, 255), (0, 0, 0)], [16, 32], per_size=3, seed=1)
    b = G.broadcastise(logo, [(255, 255, 255), (0, 0, 0)], [16, 32], per_size=3, seed=1)
    assert len(a) == 12
    assert all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(a, b))


def test_kit_colours_find_the_shirt_colour(tmp_path):
    im = Image.new("RGB", (200, 200), (20, 20, 20))
    ImageDraw.Draw(im).rectangle([40, 40, 160, 160], fill=(220, 30, 30))
    p = tmp_path / "kit.jpg"
    im.save(p)
    cols = G.kit_colours([p])
    assert cols[:2] == [(255, 255, 255), (0, 0, 0)]
    assert any(c[0] > 180 and c[1] < 80 for c in cols)


def test_text_matching_rules():
    assert ocr.levenshtein("KLG", "KIG") == 1
    assert ocr.partial_similarity("BARTERCARD", "XXBARTERCARDYY") == 1.0
    words = ocr.distinct_words({
        "chadlaw": ocr.brand_words("Chadwick Lawrence", [["Yorkshire's Legal People"]]),
        "cch": ocr.brand_words("Cedar Court Hotels", [["CEDAR COURT HOTELS", "YORKSHIRE"]]),
        "em_workwear": ["EM", "WORKWEAR"],
    })
    assert not any(w.startswith("YORKSHIRE") for ws in words.values() for w in ws)  # shared -> dropped
    assert ocr.text_scores(["CHADWICK LAWRENCE"], words)["chadlaw"] == 1.0
    # a 2-letter word must be a whole token: "EM" inside "MEMBER" is not evidence
    assert ocr.text_scores(["MEMBER"], words).get("em_workwear", 0) < 0.5
    assert ocr.text_scores(["EM"], words)["em_workwear"] == 1.0


def test_decide_stays_inside_the_candidate_set():
    brands = ["a", "b", "c"]
    scores = np.array([0.9, 0.5, 0.4])            # "a" is most similar overall
    d = decide(scores, brands, ["b", "c"])
    assert d.brand == "b" and d.source == "image" and d.margin == pytest.approx(0.1)
    assert decide(scores, brands, []).brand is None


def test_ocr_overrides_only_above_threshold_and_inside_candidates():
    brands = ["a", "b"]
    scores = np.array([0.9, 0.1])
    assert decide(scores, brands, ["a", "b"], {"b": 0.95}, 0.8).brand == "b"
    assert decide(scores, brands, ["a", "b"], {"b": 0.6}, 0.8).brand == "a"
    assert decide(scores, brands, ["a"], {"b": 0.95}, 0.8).brand == "a"


def test_gallery_scores_take_the_best_renders():
    g = Gallery(["x", "y"], [np.array([[1.0, 0.0], [0.0, 1.0]]), np.array([[0.6, 0.8]])])
    sc = g.scores(np.array([[1.0, 0.0]]), top_k=1)
    assert sc.tolist() == [[1.0, 0.6]]


def test_summary_by_size_and_scope():
    crops = [Crop("A", 0, 0.0, [0, 0, 10, 10], "a", 0.9, 10.0),
             Crop("A", 1, 0.5, [0, 0, 40, 40], "b", 0.9, 40.0)]
    s = summarise(crops, ["a", "x"], ["image", "image"])
    assert s["top1"] == 0.5 and s["size"]["<20px"]["top1"] == 1.0
    assert summarise(crops, ["a", "x"], ["image", "image"], [True, False])["n"] == 1
    assert size_bucket(20) == "20-32px"


@pytest.mark.skipif(not ocr.available(), reason="Apple Vision (swift) not available")
def test_vision_reads_a_clear_word():
    im = Image.new("RGB", (240, 80), "white")
    d = ImageDraw.Draw(im)
    try:
        from PIL import ImageFont
        font = ImageFont.load_default(size=48)
    except TypeError:                                   # old Pillow
        font = None
    d.text((20, 10), "KLG", fill="black", font=font)
    texts = ocr.recognise([im], upscale=1)[0]
    assert any("KLG" in ocr.norm(t) for t in texts)


def test_mono_variants_cover_white_black_and_own_colour():
    logo = Image.new("RGBA", (40, 20), (0, 0, 0, 0))
    ImageDraw.Draw(logo).rectangle([5, 5, 34, 14], fill=(200, 20, 20, 255))
    vs = G.mono_variants(logo)
    inks = [tuple(np.asarray(v)[10, 20, :3]) for v in vs]
    assert (255, 255, 255) in inks and (0, 0, 0) in inks and (200, 20, 20) in inks
    # shape kept: alpha unchanged
    assert all(np.array_equal(np.asarray(v)[..., 3], np.asarray(logo)[..., 3]) for v in vs)


def test_mono_skips_low_contrast_backgrounds():
    logo = Image.new("RGBA", (40, 20), (255, 255, 255, 255))
    plain_only = G.broadcastise(logo, [(255, 255, 255)], [16], per_size=1, seed=0)
    with_mono = G.broadcastise(logo, [(255, 255, 255)], [16], per_size=1, seed=0, mono=True)
    # white ink on a white shirt is invisible -> skipped; black ink is added
    assert len(with_mono) == len(plain_only) + 1


def test_motion_blur_smears_a_point_into_a_line():
    im = Image.new("RGB", (64, 64), "black")
    im.putpixel((32, 32), (255, 255, 255))
    class MaxRng:                       # longest blur, angle 30 degrees
        def uniform(self, lo, hi):
            return hi if hi < 1 else 30.0

    out = np.asarray(G._motion_blur(im, MaxRng(), 0.3))[..., 0]
    ys, xs = np.nonzero(out)
    assert out.shape == (64, 64) and len(xs) > 3 and out.max() < 255
    # points lie on one line through the centre: rank-1 spread
    pts = np.stack([xs - xs.mean(), ys - ys.mean()], 1).astype(float)
    sv = np.linalg.svd(pts, compute_uv=False)
    assert sv[1] < 0.35 * sv[0]


def test_match_normalisation_removes_a_hub():
    # Truth: crops 0-4 are brand 0, 5-9 brand 2. Brand 1 is a hub: high on every crop.
    rng = np.random.default_rng(0)
    sc = rng.normal(0.30, 0.01, (40, 3))
    sc[:20, 0] += 0.25
    sc[20:, 2] += 0.25
    sc[:, 1] = rng.normal(0.62, 0.01, 40)
    assert (sc.argmax(1) == 1).all()                       # the hub wins everything
    fixed = match_normalise(sc, min_crops=30).argmax(1)
    assert fixed.tolist() == [0] * 20 + [2] * 20


def test_match_normalisation_leaves_small_matches_alone():
    sc = np.array([[0.1, 0.9], [0.2, 0.8]])
    assert np.array_equal(match_normalise(sc, min_crops=30), sc)


def test_wilson_interval():
    from app.generic.evaluate import wilson

    lo, hi = wilson(85, 100)
    assert lo < 0.85 < hi and round(lo, 2) == 0.77 and round(hi, 2) == 0.91
    assert wilson(0, 0) is None


def test_kit_colours_ignore_a_dominant_backdrop(tmp_path):
    # product shot: dark backdrop is 80 % of the picture; kit = white shirt + red + amber trim
    im = Image.new("RGB", (400, 400), (40, 44, 48))
    d = ImageDraw.Draw(im)
    d.rectangle([140, 100, 260, 300], fill=(250, 250, 250))
    d.rectangle([140, 100, 260, 125], fill=(220, 20, 20))
    d.rectangle([140, 126, 260, 150], fill=(240, 180, 30))
    p = tmp_path / "sheet.jpg"
    im.save(p, quality=95)
    cols = G.kit_colours([p])
    assert any(c[0] > 180 and c[1] < 60 for c in cols)                  # red
    assert any(c[0] > 200 and 140 < c[1] < 210 and c[2] < 80 for c in cols)  # amber
    assert not any(max(abs(a - b) for a, b in zip(c, (40, 44, 48))) < 25 for c in cols)


def test_colour_cast_warms_white_towards_cream():
    im = Image.new("RGB", (8, 8), (180, 180, 180))

    class Warm:
        def uniform(self, lo, hi):
            return hi if lo < 0 else 1.0

    r, g, b = G._colour_cast(im, Warm(), 0.25).getpixel((0, 0))
    assert r > g > b and b < 160
    assert G._colour_cast(im, np.random.default_rng(0), 0.0) is im


def test_soft_prior_keeps_a_strong_brand_outside_the_set():
    brands = ["boundary", "inside"]
    sc = np.array([0.30, 0.22])          # true brand fell into the neighbouring zone's set
    assert decide(sc, brands, ["inside"]).brand == "inside"                        # hard: lost
    assert decide(sc, brands, ["inside"], outside_penalty=0.05).brand == "boundary"
    assert decide(sc, brands, ["inside"], outside_penalty=0.10).brand == "inside"  # weak lead: prior wins
    assert decide(sc, brands, ["boundary", "inside"], outside_penalty=0.05).brand == "boundary"
