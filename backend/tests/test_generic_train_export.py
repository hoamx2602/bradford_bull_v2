"""Synthetic set -> detector training set (design/16 §3): marks inside
ignore regions removed (RF-DETR drops iscrowd annotations before the loss)
while smooth content there is kept, positives only, split by video;
per-render seeds independent of run order."""
from __future__ import annotations

import json

import numpy as np
from PIL import Image

from app.generic.synth import jobs, train_export


def _src(tmp_path):
    src = tmp_path / "synth"
    (src / "images").mkdir(parents=True)
    (src / "ignore").mkdir()
    rng = np.random.default_rng(0)
    images, anns = [], []
    for i, video in enumerate(["clipA_x.mp4", "clipA_x.mp4", "clipG_y.mp4"]):
        img = np.full((120, 200, 3), 120, np.uint8)
        img[40:60, 20:60] = 20                                  # a positive
        img[30:70, 120:180] = 255                               # a real logo left in the ignore
        img[45:55, 130:170] = 0
        ig = np.zeros((120, 200), bool)
        ig[25:75, 115:185] = True
        name = f"f{i}.jpg"
        Image.fromarray(img).save(src / "images" / name, quality=95)
        Image.fromarray(ig.astype(np.uint8) * 255).save(src / "ignore" / name.replace(".jpg", ".png"))
        images.append({"id": i + 1, "file_name": name, "width": 200, "height": 120, "video": video})
        anns.append({"id": len(anns) + 1, "image_id": i + 1, "category_id": 1, "bbox": [20, 40, 40, 20],
                     "area": 800, "iscrowd": 0, "brand": "x"})
        anns.append({"id": len(anns) + 1, "image_id": i + 1, "category_id": 1, "bbox": [115, 25, 70, 50],
                     "area": 3500, "iscrowd": 1, "segmentation": {"size": [120, 200], "counts": [0]}})
    (src / "annotations.json").write_text(json.dumps({"images": images, "annotations": anns,
                                                       "categories": [{"id": 1, "name": "logo"}]}))
    return src, rng


def test_marks_in_ignore_regions_are_removed_and_only_positives_written(tmp_path):
    src, _ = _src(tmp_path)
    counts = train_export.export(src, tmp_path / "out", {"clipG"}, sigma_frac=0.05, min_diff=10)
    assert counts == {"train": {"images": 2, "logos": 2}, "valid": {"images": 1, "logos": 1}}
    d = json.loads((tmp_path / "out" / "train" / "_annotations.coco.json").read_text())
    assert all(a["iscrowd"] == 0 and a["category_id"] == 1 for a in d["annotations"])
    assert {c["name"] for c in d["categories"]} == {"logos", "logo"}
    out = np.asarray(Image.open(tmp_path / "out" / "train" / "f0.jpg")).astype(int)
    orig = np.asarray(Image.open(src / "images" / "f0.jpg")).astype(int)
    assert np.abs(out[40:60, 20:60] - orig[40:60, 20:60]).max() <= 6       # the positive untouched
    mark = out[45:55, 130:170].mean(), out[35:42, 130:170].mean()
    assert abs(mark[0] - mark[1]) < 0.2 * abs(orig[45:55, 130:170].mean() - orig[35:42, 130:170].mean())
    assert (tmp_path / "out" / "test" / "_annotations.coco.json").exists()  # RF-DETR wants a test split


def test_a_renders_seed_depends_only_on_its_frame_not_on_run_order():
    a = jobs.job_seed(0, "clipA.mp4", 120, 2)
    assert a == jobs.job_seed(0, "clipA.mp4", 120, 2)
    assert len({jobs.job_seed(0, "clipA.mp4", f, k) for f in (0, 60, 120) for k in range(3)}) == 9
    assert jobs.job_seed(1, "clipA.mp4", 120, 2) != a


def test_smooth_content_in_an_ignore_region_is_kept():
    """A limb-like shading ramp and a flat shirt inside the mask stay as they
    are: only marks go (review of the first export: whole players blurred)."""
    h, w = 120, 240
    x = np.linspace(80, 200, w, dtype=np.float32)
    img = np.repeat(np.repeat(x[None, :, None], h, 0), 3, 2).astype(np.uint8)     # smooth ramp
    img[5:115, 140:238] = (200, 30, 30)                                           # flat red shirt
    img[70:80, 165:215] = (255, 255, 255)                                         # lettering on it
    ig = np.zeros((h, w), bool)
    ig[10:110, 20:235] = True
    out = train_export.suppress_marks(img, ig, sigma_frac=0.01, min_diff=10).astype(int)
    src = img.astype(int)
    assert np.abs(out[20:100, 30:130] - src[20:100, 30:130]).max() <= 2           # ramp untouched
    assert np.abs(out[30:45, 165:215] - src[30:45, 165:215]).max() <= 2           # shirt away from mark and edges
    lettering = np.abs(out[70:80, 165:215] - np.array([200, 30, 30])).mean()
    assert lettering < 0.5 * np.abs(src[70:80, 165:215] - np.array([200, 30, 30])).mean()
    outside = ~ig
    assert (out[outside] == src[outside]).all()
