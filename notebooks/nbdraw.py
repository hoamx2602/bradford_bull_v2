# nbcode: nbdraw.py
# ruff: noqa: F821
# Công cụ vẽ dùng chung cho các notebook (không phải code production). sync_code.py chép nguyên văn
# notebooks/nbdraw.py vào ô này; sửa ở file đó. `config` là module đã định nghĩa ở ô %%module app.config.
from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np

# 5 clip kiểm tra của doc 01-03 (26 s mỗi clip, kit sân nhà).
CLIPS_DIR = config.DATA_ROOT.parent / "bradford_bulls_deliverables" / "artifacts" / "client_verification_2026-10-28" / "clips"
CLIPS = {
    "A": "clipA_196-222_logo_dense",
    "D": "clipD_3674-3700_steady",
    "E": "clipE_5185-5211_best",
    "G": "clipG_sthelens_sFgakTDb1e0_191-217",
    "H": "clipH_doncaster_gb2etlBnsFs_215-241",
}


def clip_path(key: str) -> Path:
    """Đường dẫn clip kiểm tra theo chữ cái (A, D, E, G, H)."""
    return CLIPS_DIR / f"{CLIPS[key]}.mp4"


# ── vẽ ────────────────────────────────────────────────────────────────────
def read_frame(video: Path, t: float):
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, img = cap.read()
    cap.release()
    return img if ok else None


def draw_dets(img, dets, label=lambda d: f"{d.brand_key} {d.conf:.2f}",
              color=lambda d: (0, 255, 0) if d.context == "live" else (0, 0, 255)):
    """Vẽ box lên bản sao của ảnh (mặc định: xanh = live, đỏ = đồ hoạ của đài)."""
    out = img.copy()
    for d in dets:
        x1, y1, x2, y2 = (int(v) for v in d.xyxy)
        cv2.rectangle(out, (x1, y1), (x2, y2), color(d), 2)
        cv2.putText(out, label(d), (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color(d), 2)
    return out


def tile(video: Path, t: float, xyxy, lines: list[str], size=(300, 200)):
    """Crop quanh một box (box xanh) với chú thích ở trên."""
    img = read_frame(video, t)
    w, h = size
    if img is None:
        return np.zeros((h, w, 3), np.uint8)
    x1, y1, x2, y2 = (int(v) for v in xyxy)
    px, py = max(30, 2 * (x2 - x1)), max(30, 2 * (y2 - y1))
    ox, oy = max(0, x1 - px), max(0, y1 - py)
    crop = img[oy:y2 + py, ox:x2 + px].copy()
    cv2.rectangle(crop, (x1 - ox, y1 - oy), (x2 - ox, y2 - oy), (0, 255, 0), 1)
    out = cv2.resize(crop, size)
    cv2.rectangle(out, (0, 0), (w, 16 * len(lines) + 2), (0, 0, 0), -1)
    for i, s in enumerate(lines):
        cv2.putText(out, s, (2, 13 + 16 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
    return out


def grid(tiles: list, cols: int = 5):
    tiles = list(tiles)
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    return np.vstack([np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)])


def show(img, title: str | None = None, width: float = 14) -> None:
    """Hiện ảnh BGR trong notebook."""
    import matplotlib.pyplot as plt

    h, w = img.shape[:2]
    plt.figure(figsize=(width, width * h / w))
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.axis("off")
    if title:
        plt.title(title)
    plt.show()


def sample(items: list, n: int, seed: int = 0) -> list:
    """Mẫu ngẫu nhiên tái lập được (lấy hết nếu ít hơn n)."""
    return random.Random(seed).sample(items, min(n, len(items)))
