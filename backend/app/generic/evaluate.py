"""Offline evaluation helpers for the generic matcher (plan Phase 0 "E0").

- sample_crops: logo crops + labels from a per-frame detection dump and its video.
  Labels are the specialist detector's classes at high confidence (a pseudo-label;
  its precision is audited by eye, see docs/design/14).
- summarise: top-1 accuracy overall, by crop size, by brand and by decision source.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

from PIL import Image

from app.config import normalize_class

SIZE_BUCKETS = ((0, 20, "<20px"), (20, 32, "20-32px"), (32, 64, "32-64px"), (64, 1e9, ">=64px"))


@dataclass
class Crop:
    clip: str
    frame: int
    t: float
    box: list[float]
    label: str
    conf: float
    short_px: float
    file: str = ""


def size_bucket(short_px: float) -> str:
    return next(name for lo, hi, name in SIZE_BUCKETS if lo <= short_px < hi)


def sample_crops(dump_path: Path, video_path: Path, clip: str, out_dir: Path,
                 every_n: int, min_conf: float, pad: float) -> list[Crop]:
    """Every `every_n`-th frame of the dump, detections with conf >= min_conf,
    cut from the video with `pad` margin per side and saved as PNG."""
    import cv2

    frames = json.loads(dump_path.read_text())
    wanted = {i: f for i, f in enumerate(frames)
              if i % every_n == 0 and any(d[3] >= min_conf for d in f["dets"])}
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    crops: list[Crop] = []
    idx = -1
    try:
        while wanted:
            ok, img = cap.read()
            if not ok:
                break
            idx += 1
            f = wanted.pop(idx, None)
            if f is None:
                continue
            h, w = img.shape[:2]
            sx, sy = w / f["w"], h / f["h"]
            for k, (_, name, b, conf) in enumerate(f["dets"]):
                if conf < min_conf:
                    continue
                x0, y0, x1, y1 = b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy
                px, py = pad * (x1 - x0), pad * (y1 - y0)
                X0, Y0 = max(0, int(x0 - px)), max(0, int(y0 - py))
                X1, Y1 = min(w, int(x1 + px + 1)), min(h, int(y1 + py + 1))
                if X1 - X0 < 4 or Y1 - Y0 < 4:
                    continue
                c = Crop(clip, idx, f["t"], [round(v, 1) for v in b], normalize_class(name),
                         round(conf, 4), round(min(x1 - x0, y1 - y0), 1))   # native px
                c.file = f"{clip}_{idx:05d}_{k:02d}.png"
                rgb = cv2.cvtColor(img[Y0:Y1, X0:X1], cv2.COLOR_BGR2RGB)
                Image.fromarray(rgb).save(out_dir / c.file)
                crops.append(c)
    finally:
        cap.release()
    return crops


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """95 % Wilson score interval of a proportion k/n."""
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(c - h, 4), round(c + h, 4)


def summarise(crops: list[Crop], preds: list[str | None], sources: list[str],
              scope: list[bool] | None = None) -> dict:
    """Top-1 accuracy of `preds` against crop labels; `scope` masks crops in."""
    scope = scope or [True] * len(crops)
    rows = [(c, p, s) for c, p, s, keep in zip(crops, preds, sources, scope) if keep]
    acc = lambda rs: round(sum(c.label == p for c, p, _ in rs) / len(rs), 4) if rs else None  # noqa: E731
    by: dict[str, dict] = {"size": defaultdict(list), "brand": defaultdict(list),
                           "source": defaultdict(list), "clip": defaultdict(list)}
    for r in rows:
        c, _, s = r
        by["size"][size_bucket(c.short_px)].append(r)
        by["brand"][c.label].append(r)
        by["source"][s].append(r)
        by["clip"][c.clip].append(r)
    hits = sum(c.label == p for c, p, _ in rows)
    return {"n": len(rows), "top1": acc(rows), "ci95": wilson(hits, len(rows)),
            **{k: {g: {"n": len(rs), "top1": acc(rs)} for g, rs in sorted(v.items())}
               for k, v in by.items()}}


def crops_to_json(crops: list[Crop]) -> list[dict]:
    return [asdict(c) for c in crops]
