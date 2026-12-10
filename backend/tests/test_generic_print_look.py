"""How a drawn print looks next to real ones (review 08): blur chosen on grainy
fabric, colour edges, occlusion edges, pin holes, faint positives."""
from __future__ import annotations

import numpy as np
from test_generic_frame_render import _frame_and_person, _logo, _pack, _settings

from app.generic.synth import frame_render as F
from app.generic.synth import printing as P


BASE = np.array([190, 179, 190], np.float32)


def _mark_print(short_px: int):
    """Thin lettering (a sponsor word mark drawn big, then shrunk) at `short_px`."""
    from PIL import Image, ImageDraw, ImageFont

    word = Image.new("RGBA", (420, 110), (0, 0, 0, 0))
    ImageDraw.Draw(word).text((6, 4), "acme grp", fill=(90, 86, 115, 255), font=ImageFont.load_default(size=90))
    s = short_px / word.height
    w, h = word.width * s, word.height * s
    shape = (int(h + 40), int(w + 40))
    dst = np.array([[20, 20], [20 + w, 20], [20 + w, 20 + h], [20, 20 + h]], np.float32)
    return P._warp(P._stack(np.asarray(word, np.float32), None), dst, shape)


def _grain(shape, spread, rng):
    """erase.fabric_grain-like noise with a high-pass spread of `spread` grey levels."""
    import cv2

    n = cv2.GaussianBlur(rng.normal(0, 1, shape).astype(np.float32), (0, 0), 0.8)
    return n * (spread / (n - cv2.GaussianBlur(n, (0, 0), 1.5)).std())


def test_blur_matched_on_grainy_fabric_is_the_blur_of_the_real_print():
    # the real print's sharpness is measured where it stands; the drawn one on an
    # erased, re-grained patch. Grain raises |Laplacian|, so without care the
    # match reads "too sharp" and blurs more (review 08: 1.5-4.5 for a true 1.1)
    rng = np.random.default_rng(0)
    steps = list(P.BLUR_STEPS)
    for short_px in (20, 28):
        wp = _mark_print(short_px)
        x0, y0, x1, y1 = wp.box
        one = np.ones((y1 - y0, x1 - x0), np.float32)
        clean = np.broadcast_to(BASE, (*one.shape, 3)).astype(np.uint8).copy()
        target = P.piece_sharpness(P.blend(clean, wp, one.astype(bool), one, 1.1, chroma=False), wp.extent > 0.3)
        picks = [P.match_blur(np.clip(BASE + _grain(one.shape, 2.0, rng)[..., None], 0, 255).astype(np.uint8),
                              wp, one.astype(bool), one, target) for _ in range(5)]
        assert abs(steps.index(float(np.median(picks))) - steps.index(1.1)) == 0, (short_px, picks)
        assert max(abs(steps.index(b) - steps.index(1.1)) for b in picks) <= 1, (short_px, picks)


def _edge_slope(img, axis_px):
    return np.abs(np.diff(img.astype(np.float32), axis=1))[:, axis_px - 3:axis_px + 3].max()


def test_print_colour_edges_are_softer_than_its_lightness_edges():
    import cv2

    region = np.full((40, 40, 3), 230, np.uint8)
    art = np.zeros((40, 40, 4), np.float32)
    art[:, 20:, :3] = (200, 30, 40)
    art[:, 20:, 3] = 255
    wp = P.Warped(P._stack(art, None), (0, 0, 40, 40))
    ones = np.ones((40, 40), bool), np.ones((40, 40), np.float32)
    sharp = P.blend(region, wp, *ones, 0.0, chroma=False)
    soft = P.blend(region, wp, *ones, 0.0, chroma=True)
    y_s, y_c = (cv2.cvtColor(im, cv2.COLOR_RGB2YCrCb) for im in (sharp, soft))
    assert np.abs(y_s[..., 0].astype(int) - y_c[..., 0]).max() <= 3                      # lightness kept
    assert _edge_slope(y_c[..., 1], 20) < 0.75 * _edge_slope(y_s[..., 1], 20)           # colour edge softer


def test_an_arm_in_front_cuts_the_print_with_the_prints_own_blur():
    region = np.full((40, 40, 3), 230, np.uint8)
    art = np.zeros((40, 40, 4), np.float32)
    art[..., 3] = 255                                          # black ink everywhere
    wp = P.Warped(P._stack(art, None), (0, 0, 40, 40))
    draw = np.ones((40, 40), bool)
    draw[:, 20:] = False                                       # an arm covers the right half
    out = P.blend(region, wp, draw, np.ones((40, 40), np.float32), 2.0, chroma=False)[20, :, 0].astype(int)
    assert out[14] < 60 and out[26] > 200                      # print left, arm right
    assert 60 < out[19] < 200 or 60 < out[20] < 200            # a soft step, not 0 -> 230 in one pixel


def test_positives_washed_out_by_the_chain_become_ignore():
    f, p = _frame_and_person()
    pack, slots = _pack()
    r = F.render_frame(f.copy(), [p], [], pack, slots, "home", {"acme": [_logo()], "collar": [_logo()]},
                       np.random.default_rng(0), _settings())
    assert any(lb.kind == "logo" for lb in r.labels)
    kept = F.demote_faint(r, r.frame, 15.0)
    assert [lb.kind for lb in kept.labels] == [lb.kind for lb in r.labels]
    washed = r.frame.copy()
    for lb in r.labels:                                        # the chain flattened every print
        x0, y0, x1, y1 = (int(v) for v in lb.box)
        washed[y0:y1, x0:x1] = np.median(f[y0:y1, x0:x1].reshape(-1, 3), axis=0)
    d = F.demote_faint(r, washed, 15.0)
    assert all(lb.kind == "weak" for lb in d.labels)
    for lb in r.labels:
        x0, y0, x1, y1 = (int(v) for v in lb.box)
        assert d.ignore[y0:y1, x0:x1].all()


def test_single_skin_coloured_pixels_do_not_punch_holes_but_a_hand_still_covers():
    f, p = _frame_and_person()
    p.kpts[0] = (200, 70, 1)
    p.mask[60:80, 185:215] = True
    f[60:80, 185:215] = (190, 140, 110)                         # his face
    f[230:250, 150:185] = (190, 140, 110)                       # his hand on his belly ...
    f[236:244, 110:150] = (190, 140, 110)                       # ... and the forearm it comes in on
    torso = F.analyse(f, p, p.mask, _settings()).region          # the shirt without any specks
    rng = np.random.default_rng(1)
    specks = np.zeros(f.shape[:2], bool)
    specks[120:300, 130:270] = rng.random((180, 140)) < 0.03   # lone fabric pixels in skin tone
    specks &= torso
    f[specks] = (190, 140, 110)
    sh = F.analyse(f, p, p.mask, _settings())
    assert sh is not None
    assert sh.canvas[specks].mean() > 0.95                      # but prints are drawn across them
    assert not sh.canvas[233:247, 153:182].any()                # the hand still covers


def test_a_dark_back_number_is_not_mistaken_for_skin():
    # seen from behind the "nose" keypoint lands on dark hair; a navy number then
    # sat near the skin sample and was cut from the shirt, never erased (review 09)
    f, p = _frame_and_person(front=False)
    p.kpts[0] = (200, 70, 0.9)
    p.mask[60:80, 185:215] = True
    f[60:80, 185:215] = (35, 30, 40)                            # the back of his head: hair
    f[170:260, 170:230] = (40, 40, 70)                          # his old number, navy
    sh = F.analyse(f, p, p.mask, _settings())
    assert sh is not None
    number = np.zeros(f.shape[:2], bool)
    number[175:255, 175:225] = True
    assert sh.region[number].mean() > 0.95                      # analysed as part of the shirt ...
    assert any((pm & number).sum() > 0.5 * number.sum() for pm in sh.prints)   # ... and found as a print


def test_recolouring_keeps_an_accent_in_its_own_colour():
    from PIL import Image

    art = Image.new("RGBA", (120, 40), (0, 0, 0, 0))
    a = np.asarray(art).copy()
    a[5:35, 5:70] = (20, 20, 20, 255)                           # the word, black
    a[5:35, 85:110] = (220, 30, 30, 255)                        # the red triangle
    for x in range(8, 68, 8):
        a[10:30, x:x + 3] = 0                                   # lettering, not a blob
    out = np.asarray(P.recolour(Image.fromarray(a, "RGBA"), (60, 66, 92), 0.7))
    assert tuple(out[20, 6, :3]) == (60, 66, 92)                 # main colour takes the ink
    assert tuple(out[20, 95, :3]) == (220, 30, 30)               # the accent keeps its own
