"""Design/12: scene clips are whole shots around shots with a clearly visible logo."""
from __future__ import annotations

from app.pipeline import scenes
from app.pipeline.datatypes import Detection

BIG, SMALL = 30.0, 1.0   # box side on a 100x100 frame: 30 % vs 1 % of the frame height


def _d(t, brand="klg", side=BIG, dt=0.5):
    d = Detection(t=t, class_id=0, raw_name=brand, brand_key=brand, brand_name=brand.upper(), conf=0.5,
                  xyxy=(0.0, 0.0, side, side), track_id=-1, frame_w=100, frame_h=100)
    d.dt = dt
    return d


def _span(a, b, **kw):
    """One detection per 0.5 s sample in [a, b)."""
    n = int(round((b - a) / 0.5))
    return [_d(a + 0.5 * i, **kw) for i in range(n)]


def _build(dets, duration, cuts, person_h=None):
    return scenes.build_scenes(dets, duration, cuts, person_h or {}, sample_fps=2.0)


def test_wide_shot_with_tiny_logos_is_not_a_scene():
    # The detector sees the logo for the whole 30 s wide shot, but it is 1 % of the frame high.
    r = _build(_span(0, 30, side=SMALL), 30.0, [])
    assert r["anchorShots"] == 0 and r["scenes"] == []


def test_close_up_takes_the_shot_before_it_as_context():
    # shots: [0,10) wide play, [10,13) close-up with a big logo, [13,30) wide
    dets = _span(0, 10, side=SMALL) + _span(10, 13) + _span(13, 30, side=SMALL)
    r = _build(dets, 30.0, [10.0, 13.0])
    assert len(r["scenes"]) == 1
    sc = r["scenes"][0]
    assert sc["end"] == 13.0                       # never cuts into the following shot
    assert sc["start"] == 0.0                      # the whole 10 s play fits under the 20 s maximum
    assert sc["topBrand"] == "klg" and sc["legibleSeconds"] == 3.0


def test_a_long_previous_shot_is_trimmed_to_its_tail():
    # 30 s of wide play, then a 3 s close-up: the play does not fit whole
    dets = _span(0, 30, side=SMALL) + _span(30, 33) + _span(33, 50, side=SMALL)
    (sc,) = _build(dets, 50.0, [30.0, 33.0])["scenes"]
    assert (sc["start"], sc["end"]) == (27.0, 33.0)   # the play's last 3 s + the close-up = 6 s minimum


def test_whole_previous_shot_is_used_when_it_fits():
    dets = _span(4, 8, side=SMALL) + _span(8, 11)
    r = _build(dets, 20.0, [4.0, 8.0, 11.0])
    assert [(s["start"], s["end"]) for s in r["scenes"]] == [(4.0, 11.0)]


def test_neighbouring_close_ups_join_into_one_scene_up_to_the_maximum():
    cuts = [5.0, 10.0, 15.0, 20.0, 25.0]
    dets = _span(0, 30)                             # six 5 s shots, all with a clear logo
    r = _build(dets, 30.0, cuts)
    spans = [(s["start"], s["end"]) for s in r["scenes"]]
    assert spans == [(0.0, 20.0), (20.0, 30.0)]
    assert all(s["duration"] <= 20.0 for s in r["scenes"])


def test_scenes_never_overlap():
    dets = _span(0, 2) + _span(2, 4, side=SMALL) + _span(4, 6) + _span(6, 40, side=SMALL)
    r = _build(dets, 40.0, [2.0, 4.0, 6.0, 20.0])
    sc = r["scenes"]
    assert all(a["end"] <= b["start"] for a, b in zip(sc, sc[1:]))


def test_long_anchor_shot_is_cut_to_its_best_window():
    dets = _span(0, 20, side=SMALL) + _span(20, 30) + _span(30, 60, side=SMALL)
    r = _build(dets, 60.0, [])                      # one 60 s shot
    (sc,) = r["scenes"]
    assert sc["duration"] == 20.0
    assert sc["start"] <= 20.0 and sc["end"] >= 30.0


def test_shot_type_from_person_height_and_reels():
    dets = _span(0, 6) + _span(10, 16, brand="aon") + _span(20, 26)
    person_h = {t / 2: (0.6 if t < 12 else 0.1) for t in range(60)}
    r = _build(dets, 30.0, [6.0, 10.0, 16.0, 20.0, 26.0], person_h)
    assert r["scenes"][0]["shotTypes"][0] == "close-up"
    assert r["shotSecondsByType"]["wide"] > 0
    reels = {x["class"]: x for x in r["reels"]}
    assert set(reels) == {"klg", "aon"}
    assert len(reels["klg"]["sceneIds"]) == 2 and reels["klg"]["legibleSeconds"] == 12.0


def test_scenes_do_not_depend_on_sampling_rate():
    def dense(a, b, side=BIG):
        return [_d(a + 0.1 * i, side=side, dt=0.1) for i in range(int(round((b - a) / 0.1)))]
    slow = _span(0, 10, side=SMALL) + _span(10, 13) + _span(13, 30, side=SMALL)
    fast = dense(0, 10, SMALL) + dense(10, 13) + dense(13, 30, SMALL)
    a = _build(slow, 30.0, [10.0, 13.0])["scenes"]
    b = scenes.build_scenes(fast, 30.0, [10.0, 13.0], {}, sample_fps=10.0)["scenes"]
    assert [(s["start"], s["end"]) for s in a] == [(s["start"], s["end"]) for s in b]
    assert abs(a[0]["legibleSeconds"] - b[0]["legibleSeconds"]) < 0.05


def test_a_long_thin_logo_is_not_clear_however_large_its_area():
    # 60 x 1.5 box: 0.9 % of the frame area (more than a 9 x 9 box) but letters 1.5 % high.
    thin = []
    for i in range(20):
        d = _d(i * 0.5)
        d.xyxy = (0.0, 0.0, 60.0, 1.5)
        thin.append(d)
    assert _build(thin, 10.0, [])["anchorShots"] == 0
