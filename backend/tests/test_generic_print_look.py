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
    assert (out[20:] == 230).all()                             # ... that never spills onto the arm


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


def test_recolouring_keeps_an_accent_as_its_own_muted_colour():
    import cv2
    from PIL import Image

    art = Image.new("RGBA", (120, 40), (0, 0, 0, 0))
    a = np.asarray(art).copy()
    a[5:35, 5:70] = (20, 20, 20, 255)                           # the word, black
    a[5:35, 85:110] = (220, 30, 30, 255)                        # the red triangle
    for x in range(8, 68, 8):
        a[10:30, x:x + 3] = 0                                   # lettering, not a blob
    out = np.asarray(P.recolour(Image.fromarray(a, "RGBA"), (60, 66, 92), 0.7, accent_chroma=20.0))
    assert tuple(out[20, 6, :3]) == (60, 66, 92)                 # main colour takes the ink
    lab = cv2.cvtColor(out[20:21, 95:96, :3].copy(), cv2.COLOR_RGB2LAB)[0, 0].astype(float)
    a_, b_ = lab[1] - 128, lab[2] - 128
    assert a_ > 5 and a_ > abs(b_)                               # the accent stays red, not grey ...
    assert np.hypot(a_, b_) <= 22                                # ... but as muted as a real one (review 10)


def test_extra_chroma_blur_softens_colour_edges_more_than_one_420_pass():
    import cv2

    region = np.full((40, 40, 3), 230, np.uint8)
    art = np.zeros((40, 40, 4), np.float32)
    art[:, 20:, :3] = (200, 30, 40)
    art[:, 20:, 3] = 255
    wp = P.Warped(P._stack(art, None), (0, 0, 40, 40))
    ones = np.ones((40, 40), bool), np.ones((40, 40), np.float32)
    once = cv2.cvtColor(P.blend(region, wp, *ones, 0.0, chroma=True), cv2.COLOR_RGB2YCrCb)
    more = cv2.cvtColor(P.blend(region, wp, *ones, 0.0, chroma=1.5), cv2.COLOR_RGB2YCrCb)
    assert np.abs(once[..., 0].astype(int) - more[..., 0]).max() <= 6                    # lightness kept (RGB clip)
    assert _edge_slope(more[..., 1], 20) < 0.75 * _edge_slope(once[..., 1], 20)        # colour softer still


def test_blur_target_comes_from_real_strokes_like_the_drawn_mark_not_the_nearest_print():
    # a back: the number (thick strokes, reads sharp) sits right next to the slot,
    # thin real lettering further away; the drawn mark is thin (review 10)
    sh = F.Shirt.__new__(F.Shirt)
    object.__setattr__(sh, "sharp", [((0.5, 0.2), 0.9, 14.0),     # number piece, beside the slot
                                     ((0.5, 0.85), 0.35, 3.0),     # thin lettering, far
                                     ((0.3, 0.85), 0.40, 2.5)])
    assert F._target(sh, 3.0, None) == np.median([0.35, 0.40])
    assert F._target(sh, 12.0, None) == 0.9                        # a block number matches the number
    object.__setattr__(sh, "sharp", [])
    assert F._target(sh, 3.0, 0.5) == 0.5                          # nothing on the player: the frame's


def test_a_grey_or_olive_forearm_sample_is_not_taken_as_skin():
    # a long sleeve or glove at the forearm: dark, grey-green (review 10: L* 14-18)
    f, p = _frame_and_person(front=False)
    p.kpts[7], p.kpts[9] = (125, 180, 1), (125, 230, 1)         # an arm down his side, inside his mask
    t = F.torso(p)
    for e, w in ((7, 9),):
        x, y = ((p.kpts[e, :2] + p.kpts[w, :2]) / 2).astype(int)
        f[y - 12:y + 13, x - 12:x + 13] = (33, 45, 36)
    assert F.skin_colour(f, p, t) is None
    for e, w in ((7, 9),):
        x, y = ((p.kpts[e, :2] + p.kpts[w, :2]) / 2).astype(int)
        f[y - 12:y + 13, x - 12:x + 13] = (109, 69, 75)          # dark skin in a pink-cast frame
    assert F.skin_colour(f, p, t) is not None


def test_a_light_accent_on_a_white_shirt_is_drawn_near_the_ink_not_near_the_shirt():
    import cv2
    from PIL import Image

    a = np.zeros((40, 120, 4), np.uint8)
    a[5:35, 5:70] = (20, 20, 20, 255)                           # the word, black
    a[5:35, 85:110] = (250, 200, 200, 255)                      # a pale pink ring
    for x in range(8, 68, 8):
        a[10:30, x:x + 3] = 0
    white, ink = (225, 225, 230), (60, 60, 70)
    out = np.asarray(P.recolour(Image.fromarray(a, "RGBA"), ink, 0.7, accent_chroma=20.0, base=white))
    L = lambda c: cv2.cvtColor(np.uint8([[c]]), cv2.COLOR_RGB2LAB)[0, 0, 0] * 100 / 255   # noqa: E731
    lw, li, la = L(white), L(ink), L(tuple(out[20, 95, :3]))
    assert li < la < lw                                          # between ink and shirt ...
    assert (lw - la) >= 0.55 * (lw - li)                         # ... at >= 0.6 of the ink's contrast


def test_a_mark_keeps_its_proportions_on_a_front_on_torso_high_and_low():
    # a front-on upright player: the shoulder-joint quad is ~0.67 as wide as it is
    # tall and ~0.66 as wide at the hips; a shirt-sized 45 cm put ~0.57 of the
    # mark's width on it (review 12)
    from PIL import Image

    from app.generic.synth.people import Torso

    sw, h = 134.0, 200.0                                        # 0.67 wide per height
    hw = 0.66 * sw
    quad = np.array([[200 - sw / 2, 100], [200 + sw / 2, 100], [200 + hw / 2, 100 + h], [200 - hw / 2, 100 + h]],
                    np.float32)
    m = P.torso_map(Torso(quad, "front", sw, h))
    art = Image.new("RGBA", (200, 100), (0, 0, 0, 0))
    a = np.asarray(art).copy()
    a[...] = (20, 20, 20, 255)                                  # a solid 2:1 block
    art = Image.fromarray(a, "RGBA")
    s = _settings(generic_synth_bend_max=0.0, generic_synth_fold_amp=0.0)
    for v in (0.2, 0.75):
        wp = P.warp_print(P.SlotPrint("x", "s", art, (0.5, v), 200.0), art, m, (400, 400),
                          np.random.default_rng(0), s)
        ys, xs = np.nonzero(wp.extent > 0.5)
        aspect = (xs.max() - xs.min() + 1) / (ys.max() - ys.min() + 1)
        assert 0.85 * 2.0 < aspect < 1.15 * 2.0, (v, aspect)


def test_torso_coordinates_round_trip_and_split_the_torso_evenly():
    from app.generic.synth.people import Torso

    quad = np.array([[120, 80], [260, 90], [240, 300], [150, 290]], np.float32)   # tapered, a little turned
    m = P.torso_map(Torso(quad, "front", 140.0, 210.0))
    uv = np.random.default_rng(0).uniform(-0.1, 1.1, (200, 2))
    assert np.allclose(P.px_to_uv(m, P.uv_to_px(m, uv)), uv, atol=1e-4)
    mid = P.uv_to_px(m, np.array([[0.5, 0.5]]))[0]
    assert np.allclose(mid, quad.mean(axis=0), atol=1e-3)      # v 0.5 is half way down, not pulled to the hips


def test_a_back_gets_a_name_line_above_its_number_both_in_proportion():
    from app.generic.synth.people import Torso

    quad = np.array([[130, 100], [270, 100], [246, 310], [154, 310]], np.float32)
    m = P.torso_map(Torso(quad, "back", 140.0, 210.0))
    rng = np.random.default_rng(1)
    num = P.number_print((30, 30, 40), rng, m, (400, 400), v_per_u=0.6)
    name = P.name_print((30, 30, 40), rng, m, (400, 400), v_per_u=0.6)
    ny, nx = np.nonzero(num.extent > 0.5)
    my, mx = np.nonzero(name.extent > 0.5)
    ny, my = ny + num.box[1], my + name.box[1]                  # extents are local to each box
    assert my.max() < ny.min()                                  # the name sits above the number
    assert 100 + 0.2 * 210 < my.min() and my.max() < 100 + 0.3 * 210
    assert (nx.max() - nx.min()) / (ny.max() - ny.min()) > 0.6  # digits not squeezed into slivers


def test_a_file_ink_on_the_wrong_side_falls_back_to_a_single_ink_on_the_right_one():
    from PIL import Image

    from app.generic.synth import kit_paste as K

    a = np.zeros((40, 120, 4), np.uint8)
    for x in range(6, 114, 9):
        a[8:32, x:x + 4] = (245, 245, 245, 255)                 # white lettering
    logo = Image.fromarray(a, "RGBA")
    shade = (120, 120, 125)                                     # a white kit in shadow
    got = K.choose_ink(logo, shade, 0.5, 0.7, min_contrast=20.0, side=-1)
    assert got is not None and got[1] == "mono"
    ink = np.asarray(got[0])[..., :3][np.asarray(got[0])[..., 3] > 128].mean(axis=0)
    assert ink.mean() < 120                                     # dark, like the video's prints there
    assert K.choose_ink(logo, shade, 0.5, 0.7, min_contrast=20.0)[1] == "file"   # no side known: as before
