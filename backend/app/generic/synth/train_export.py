"""Synthetic step 4 (design/16 §3): a synthetic set as a detector training set.

RF-DETR's COCO loader drops every `iscrowd=1` annotation before the loss
(rfdetr 1.11 `datasets/coco.py`), so the ignore masks would train as
background. Those regions hold real logos the generator could not erase or
label (unused players, arms, below the hips): taught as background, they
would teach the detector to miss real logos. Here they are blurred out
instead, so nothing logo-like is left in them, and only the positive boxes
are written. A Gaussian of `blur_frac` x the image's long side removes marks
of the sizes in play (short side 10-80 px) while keeping the scene's layout
and colour.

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


def blur_ignore(rgb: np.ndarray, ignore: np.ndarray, blur_frac: float) -> np.ndarray:
    """`rgb` with the `ignore` pixels replaced by a strong blur of the image,
    feathered over a few pixels so no hard edge is left to learn from."""
    import cv2

    if not ignore.any():
        return rgb
    sigma = max(2.0, blur_frac * max(rgb.shape[:2]))
    soft = cv2.GaussianBlur(rgb, (0, 0), sigma)
    a = cv2.GaussianBlur(ignore.astype(np.float32), (0, 0), 2.0)
    a = np.maximum(a, ignore)[..., None]
    return np.clip(rgb * (1 - a) + soft * a, 0, 255).astype(rgb.dtype)


def export(src: Path, dst: Path, valid_videos: set[str], blur_frac: float = 0.01) -> dict:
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
            rgb = blur_ignore(rgb, np.asarray(Image.open(ig_path)) > 127, blur_frac)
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
