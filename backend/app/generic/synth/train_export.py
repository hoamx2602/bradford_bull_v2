"""Synthetic step 4 (design/16 §3): a synthetic set as a detector training set.

RF-DETR's COCO loader drops every `iscrowd=1` annotation before the loss
(rfdetr 1.11 `datasets/coco.py`), so the ignore masks would train as
background. Those regions hold real logos the generator could not erase or
label (unused players, arms, shorts, below the hips): taught as background,
they would teach the detector to miss real logos.

The first export blurred the whole ignore mask. On the 2026-12-10 set that
was a median 24 % of each frame and up to 67 % (close-ups): whole players
turned to smudges, a look no real frame has. Here only the MARKS in the mask
are removed: pixels that differ from a local blur of the image by more than
`min_diff` (strokes, lettering, numbers, crests and their edges), grown by a
pixel and filled from the blur of the pixels around them (marks left out,
so a mark does not tint its own fill). Smooth skin, fabric and shading are left as
they are, so people still look like people, and nothing logo-like is left.

Split by video, never by frame: renders of one frame and nearby frames are
near duplicates, so a frame-level split would leak into validation.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

CATEGORIES = [{"id": 0, "name": "logos", "supercategory": "none"},
              {"id": 1, "name": "logo", "supercategory": "logos"}]


def suppress_marks(rgb: np.ndarray, ignore: np.ndarray, sigma_frac: float, min_diff: float) -> np.ndarray:
    """`rgb` with the marks inside `ignore` replaced by a local blur.

    A mark pixel differs from the image blurred at sigma = `sigma_frac` x the
    long side by more than `min_diff` (RGB distance). Marks are grown by one
    pixel, filled with the blurred colour of the non-mark pixels around them
    and feathered over about a pixel. Pixels outside `ignore` never change."""
    import cv2

    if not ignore.any():
        return rgb
    sigma = max(2.0, sigma_frac * max(rgb.shape[:2]))
    f = rgb.astype(np.float32)
    soft = cv2.GaussianBlur(f, (0, 0), sigma)
    mark = (np.linalg.norm(f - soft, axis=2) > min_diff) & ignore
    mark = cv2.dilate(mark.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ignore
    # Fill from the surroundings, not from the mark itself. A strong mark's halo
    # (where the blur is pulled towards it) is flagged too, so the fill reaches
    # twice as far; beyond that (a large solid crest) the plain blur is used.
    keep = (~mark).astype(np.float32)
    wsum = cv2.GaussianBlur(keep, (0, 0), 2 * sigma)[..., None]
    reach = cv2.GaussianBlur(f * keep[..., None], (0, 0), 2 * sigma)
    fill = np.where(wsum > 1e-3, reach / np.maximum(wsum, 1e-6), soft)
    a = cv2.GaussianBlur(mark.astype(np.float32), (0, 0), 1.0)
    a = (np.maximum(a, mark) * ignore)[..., None]
    return np.clip(f * (1 - a) + fill * a, 0, 255).astype(rgb.dtype)


def export(src: Path, dst: Path, valid_videos: set[str], sigma_frac: float = 0.002,
           min_diff: float = 10.0) -> dict:
    """Write `dst`/{train,valid,test}/ (images + `_annotations.coco.json`) from a
    synth_frames output folder `src`; images of a video whose name starts with
    one of `valid_videos` go to valid (test is a copy of valid, as RF-DETR
    wants one). Returns counts per split."""
    from PIL import Image

    data = json.loads((src / "annotations.json").read_text())
    by_img: dict[int, list] = {}
    for a in data["annotations"]:
        if not a.get("iscrowd"):
            by_img.setdefault(a["image_id"], []).append(a)
    splits = {"train": ([], []), "valid": ([], [])}
    for im in data["images"]:
        split = "valid" if any(im["video"].startswith(v) for v in valid_videos) else "train"
        imgs, anns = splits[split]
        out_dir = dst / split
        out_dir.mkdir(parents=True, exist_ok=True)
        rgb = np.asarray(Image.open(src / "images" / im["file_name"]).convert("RGB"))
        ig_path = src / "ignore" / im["file_name"].replace(".jpg", ".png")
        if ig_path.exists():
            rgb = suppress_marks(rgb, np.asarray(Image.open(ig_path)) > 127, sigma_frac, min_diff)
        Image.fromarray(rgb).save(out_dir / im["file_name"], quality=95)
        iid = len(imgs) + 1
        imgs.append({"id": iid, "file_name": im["file_name"], "width": im["width"], "height": im["height"]})
        for a in by_img.get(im["id"], []):
            anns.append({"id": len(anns) + 1, "image_id": iid, "category_id": 1, "bbox": a["bbox"],
                         "area": a["area"], "iscrowd": 0})
    counts = {}
    for split, (imgs, anns) in splits.items():
        (dst / split).mkdir(parents=True, exist_ok=True)
        (dst / split / "_annotations.coco.json").write_text(json.dumps(
            {"images": imgs, "annotations": anns, "categories": CATEGORIES}))
        counts[split] = {"images": len(imgs), "logos": len(anns)}
    if (dst / "test").exists():
        shutil.rmtree(dst / "test")
    shutil.copytree(dst / "valid", dst / "test")
    return counts
