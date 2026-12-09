"""Synthetic step 2 (design/16): the players of a real broadcast frame, as
layers a synthetic print can be drawn into.

Per person: an instance mask (YOLO11-seg), COCO-17 keypoints (YOLO11-pose),
the torso quad from shoulders and hips, which way the shirt faces, and the
arms that may cross it. Occlusion comes from the masks themselves: where
another player stands in front, the seg model gives those pixels to that
player, so this player's mask already leaves them out.

Pure geometry here; `detect_people` is the only function that runs models
(ultralytics imported lazily).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# COCO-17 keypoint indices (wearer-sided: L_SHO is the wearer's left shoulder)
L_SHO, R_SHO, L_ELB, R_ELB, L_WRI, R_WRI, L_HIP, R_HIP = 5, 6, 7, 8, 9, 10, 11, 12


@dataclass(frozen=True)
class Person:
    box: np.ndarray             # (4,) xyxy, image pixels
    kpts: np.ndarray            # (17, 3) x, y, confidence
    mask: np.ndarray            # (H, W) bool, the pixels the seg model gives this person


@dataclass(frozen=True)
class Torso:
    """The shirt front or back between shoulders and hips, viewer-sided:
    quad = shoulder viewer-left, shoulder viewer-right, hip viewer-right,
    hip viewer-left (image px)."""

    quad: np.ndarray            # (4, 2) float32
    facing: str                 # "front" (chest to camera) or "back"
    shoulder_px: float          # shoulder-to-shoulder distance in the image
    height_px: float            # shoulder line to hip line


def _pt(kpts: np.ndarray, i: int, conf: float) -> np.ndarray | None:
    x, y, c = kpts[i]
    return np.array([x, y], np.float32) if c >= conf else None


def torso(person: Person, kp_conf: float = 0.3) -> Torso | None:
    """The torso quad, or None unless both shoulders and both hips are seen.
    Facing from handedness: seen from the front, the wearer's left shoulder is
    on the viewer's right."""
    pts = [_pt(person.kpts, i, kp_conf) for i in (L_SHO, R_SHO, L_HIP, R_HIP)]
    if any(p is None for p in pts):
        return None
    ls, rs, lh, rh = pts
    facing = "front" if ls[0] > rs[0] else "back"
    sho_l, sho_r = (rs, ls) if facing == "front" else (ls, rs)
    hip_l, hip_r = (rh, lh) if facing == "front" else (lh, rh)
    quad = np.stack([sho_l, sho_r, hip_r, hip_l]).astype(np.float32)
    shoulder = float(np.linalg.norm(sho_r - sho_l))
    height = float(np.linalg.norm((hip_l + hip_r) / 2 - (sho_l + sho_r) / 2))
    return Torso(quad, facing, shoulder, height)


def arm_mask(person: Person, shape: tuple[int, int], width_px: float,
             kp_conf: float = 0.3) -> np.ndarray:
    """Capsules over the upper and lower arms (shoulder-elbow, elbow-wrist), as
    wide as `width_px`: the person's own pixels a print on the shirt must not
    cover when an arm crosses the chest."""
    import cv2

    out = np.zeros(shape, np.uint8)
    w = max(1, round(width_px))
    for a, b in ((L_SHO, L_ELB), (L_ELB, L_WRI), (R_SHO, R_ELB), (R_ELB, R_WRI)):
        p, q = _pt(person.kpts, a, kp_conf), _pt(person.kpts, b, kp_conf)
        if p is not None and q is not None:
            cv2.line(out, tuple(np.round(p).astype(int)), tuple(np.round(q).astype(int)), 1, w)
    return out.astype(bool)


def detect_people(frame_bgr: np.ndarray, seg_model, pose_model, device: str, imgsz: int,
                  conf: float) -> list[Person]:
    """Persons with both a mask and a skeleton (one-to-one by box IoU, as the
    body-seg engine pairs them); masks are returned at frame size."""
    import cv2

    from app.pipeline.bodyseg_yolo import _match_poses

    h, w = frame_bgr.shape[:2]
    seg = seg_model.predict(frame_bgr, imgsz=imgsz, conf=conf, classes=[0], device=device,
                            retina_masks=True, verbose=False)
    pose = pose_model.predict(frame_bgr, imgsz=imgsz, conf=conf, device=device, verbose=False)
    if not seg or seg[0].masks is None or not pose or pose[0].keypoints is None:
        return []
    masks = seg[0].masks.data.cpu().numpy()
    seg_boxes = seg[0].boxes.xyxy.cpu().numpy()
    kps = pose[0].keypoints.data.cpu().numpy()
    pose_boxes = pose[0].boxes.xyxy.cpu().numpy()
    out = []
    for i, j in _match_poses(seg_boxes, pose_boxes).items():
        m = masks[i] > 0.5
        if m.shape != (h, w):
            m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        out.append(Person(seg_boxes[i].astype(np.float32), kps[j].astype(np.float32), m))
    return out
