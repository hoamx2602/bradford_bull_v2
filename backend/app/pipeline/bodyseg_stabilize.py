"""Temporal stabiliser for the DensePose body-part overlay.

DensePose runs independently on every frame, with nothing tying one frame to
the next. On the York v Bradford demo clips that showed up as whole players
popping in and out (the detected count changed on 54% of frame pairs) and part
labels churning -- 32.3% of ROI cells flipped label per frame.

Instances are tracked by IoU, need a couple of frames before they are drawn,
and are held briefly when a detection drops out. Part labels are smoothed by
averaging the per-class SCORES in DensePose's own ROI space: that grid is
normalised to the person's box, so averaging across frames is motion-
compensated by construction. The box is smoothed as well, otherwise the
ROI->pixel mapping jitters and the averaging misaligns along part edges.

Reviewing the rendered clips frame by frame (not just their statistics) showed
what still read as broken, and it decides what is drawn at all:

  * players lying on the ground, bent double in a tackle, or piled on top of
    each other are where DensePose (2018, trained on mostly upright people)
    stops being readable: their labels reshuffle every frame and no amount of
    smoothing makes them right. Those tracks are not drawn -- a clean overlay
    on the players the model can read beats a scrambled one on everyone.
  * only players the team tracker calls the target team are drawn, decided per
    track with hysteresis. Scoping by "has a logo in this frame" made players
    blink as their logo came in and out of detection, and a region crop around
    them both sliced bystanders in half at its edge and painted opponents.
  * a held track keeps its last box. Extrapolating at its last velocity sent
    stray boxes drifting across the frame as orphaned heads.
"""
from __future__ import annotations

import cv2
import numpy as np

from app.pipeline.bodyseg import GROUP_OF, _PART_BGR


def _iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, x2 - x1), max(0.0, y2 - y1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return float(inter / (aa + ab - inter + 1e-9))


class DensePoseStabilizer:
    """Per-frame DensePose, smoothed over time. Call `step` with each frame."""

    def __init__(self, predictor, *, iou_thr: float = 0.35, coast: int = 2,
                 min_hits: int = 2, alpha: float = 0.30, box_alpha: float = 0.6,
                 min_aspect: float = 0.9, max_overlap: float = 0.40,
                 target_iou: float = 0.30, show_on: float = 0.6,
                 show_off: float = 0.35):
        self.predictor = predictor
        self.iou_thr = iou_thr
        self.coast = coast
        self.min_hits = min_hits
        # alpha chosen by sweep on demo_022, measured in ROI space (image-space
        # churn is dominated by player motion and shows nothing): raw DensePose
        # flips 32.3% of ROI cells per frame; 0.45 -> 18.0%, 0.30 -> 13.7%,
        # 0.20 -> 10.4%. 0.30 is ~3.3 frames of memory (66ms at 50fps).
        self.alpha = alpha
        self.box_alpha = box_alpha
        self.min_aspect = min_aspect      # box h/w below this: lying / bent over
        self.max_overlap = max_overlap    # IoU with another player: piled up
        self.target_iou = target_iou      # DensePose box <-> team-tracker box
        # Whether a player is drawn has hysteresis. Deciding it fresh every
        # frame made players blink: another player's box sweeping past tripped
        # the overlap gate for one frame, or the person detector and DensePose
        # disagreed on a box for two. Both scores below are sticky EMAs, a
        # player appears once their score clears `show_on` and disappears only
        # when it falls below `show_off`.
        self.show_on = show_on
        self.show_off = show_off
        self._tracks: list[dict] = []
        # Blink counters: how often a drawn player switched off/on, with the
        # hysteresis ("held") and as an instantaneous per-frame decision would
        # have ("instant"). This is the quantity a viewer perceives as flicker.
        self.stats = {"held_flips": 0, "instant_flips": 0, "shown_track_frames": 0}

    def reset(self) -> None:
        """New clip: identities and smoothed scores must not carry over."""
        self._tracks = []
        self.stats = {"held_flips": 0, "instant_flips": 0, "shown_track_frames": 0}

    # ── internals ────────────────────────────────────────────────────────

    def _detect(self, frame):
        import torch
        with torch.no_grad():
            inst = self.predictor(frame)["instances"].to("cpu")
        if not inst.has("pred_densepose") or len(inst) == 0:
            return [], None, None
        dp = inst.pred_densepose
        boxes = inst.pred_boxes.tensor.numpy()
        return boxes, dp.fine_segm.numpy(), dp.coarse_segm.numpy()

    def _assign(self, boxes):
        """Greedy IoU matching, best pairs first; one detection per track."""
        pairs = sorted(
            ((_iou(b, t["box"]), di, ti)
             for di, b in enumerate(boxes) for ti, t in enumerate(self._tracks)),
            reverse=True)
        md: dict[int, int] = {}
        used: set[int] = set()
        for score, di, ti in pairs:
            if score < self.iou_thr or di in md or ti in used:
                continue
            md[di] = ti
            used.add(ti)
        return md

    def _update_target(self, target_boxes):
        """Sticky per-track team membership. A frame where the team tracker
        sees the player as target pushes the score up; any other frame decays
        it slowly, so a briefly missed or unvoted frame does not blink them.

        Matching is one-to-one, best IoU first. With "overlaps any target box"
        an opponent standing next to a Bradford player borrowed their label:
        the two boxes overlapped enough, and the opponent flashed into the
        overlay for a few frames in the middle of a ruck."""
        pairs = sorted(((_iou(tr["box"], tb), ti, bi)
                        for ti, tr in enumerate(self._tracks)
                        for bi, tb in enumerate(target_boxes)), reverse=True)
        hit_tracks: set[int] = set()
        used_boxes: set[int] = set()
        for score, ti, bi in pairs:
            if score < self.target_iou:
                break
            if ti in hit_tracks or bi in used_boxes:
                continue
            hit_tracks.add(ti)
            used_boxes.add(bi)
        for ti, tr in enumerate(self._tracks):
            hit = ti in hit_tracks
            tr["hit"] = hit
            tr["tgt"] = 0.85 * tr["tgt"] + 0.15 * (1.0 if hit else 0.0)

    def _readable(self, tr, alive) -> bool:
        b = tr["box"]
        w, h = b[2] - b[0], b[3] - b[1]
        if w <= 0 or h / w < self.min_aspect:
            return False
        return not any(o is not tr and _iou(b, o["box"]) > self.max_overlap
                       for o in alive)

    def _decide(self, alive, gated: bool) -> None:
        """Update each track's sticky `shown` flag (and the blink counters)."""
        for tr in alive:
            readable = self._readable(tr, alive)
            tr["rd"] = 0.8 * tr.get("rd", float(readable)) + 0.2 * float(readable)
            score = min(tr["tgt"], tr["rd"]) if gated else tr["rd"]
            was = tr.get("shown", False)
            tr["shown"] = was
            if was and score < self.show_off:
                tr["shown"] = False
            elif not was and score >= self.show_on:
                tr["shown"] = True
            instant = readable and (tr.get("hit", False) if gated else True)
            if "inst" in tr and instant != tr["inst"]:
                self.stats["instant_flips"] += 1
            if was != tr["shown"] and tr.get("ever", False):
                self.stats["held_flips"] += 1
            tr["inst"] = instant
            tr["ever"] = tr.get("ever", False) or tr["shown"]
            self.stats["shown_track_frames"] += int(tr["shown"])

    def _render(self, overlay, counts, gated: bool):
        h, w = overlay.shape[:2]
        alive = [t for t in self._tracks if t["hits"] >= self.min_hits]
        self._decide(alive, gated)
        # Broadcast cameras look down at the pitch: the lower a player's feet
        # sit in the frame, the nearer they are. Paint far to near so the
        # nearer player owns the pixels where two overlap.
        for tr in sorted(alive, key=lambda t: t["box"][3]):
            if not tr.get("shown", False):
                continue
            b = tr["box"]
            x1, y1 = max(0, int(b[0])), max(0, int(b[1]))
            x2, y2 = min(w, int(b[2])), min(h, int(b[3]))
            if x2 <= x1 or y2 <= y1:
                continue
            bw, bh = x2 - x1, y2 - y1
            fine = np.stack([cv2.resize(c, (bw, bh), interpolation=cv2.INTER_LINEAR)
                             for c in tr["fine"]])
            coarse = np.stack([cv2.resize(c, (bw, bh), interpolation=cv2.INTER_LINEAR)
                               for c in tr["coarse"]])
            lab = fine.argmax(0)
            fg = coarse.argmax(0)
            region = overlay[y1:y2, x1:x2]
            for pid in range(1, 25):
                m = (lab == pid) & (fg > 0)
                if m.any():
                    region[m] = _PART_BGR[pid]
                    counts[pid] += int(m.sum())

    # ── public ───────────────────────────────────────────────────────────

    def step(self, frame, counts: np.ndarray, target_boxes=None) -> np.ndarray:
        """`target_boxes`: person boxes the team tracker labels target this
        frame. None draws every readable player (no team gating)."""
        boxes, fine, coarse = self._detect(frame)
        md = self._assign(boxes) if len(boxes) else {}

        for di, ti in md.items():
            tr = self._tracks[ti]
            a = self.alpha
            tr["fine"] = a * fine[di] + (1 - a) * tr["fine"]
            tr["coarse"] = a * coarse[di] + (1 - a) * tr["coarse"]
            tr["box"] = self.box_alpha * boxes[di] + (1 - self.box_alpha) * tr["box"]
            tr["hits"] += 1
            tr["missed"] = 0

        matched = set(md.values())
        survivors = []
        for ti, tr in enumerate(self._tracks):
            if ti not in matched:
                tr["missed"] += 1
                if tr["missed"] > self.coast:
                    continue
            survivors.append(tr)
        self._tracks = survivors

        for di in range(len(boxes)):
            if di not in md:
                self._tracks.append({"box": boxes[di].astype(np.float64),
                                     "fine": fine[di].copy(), "coarse": coarse[di].copy(),
                                     "hits": 1, "missed": 0, "tgt": 0.0, "hit": False})

        if target_boxes is not None:
            self._update_target(target_boxes)

        overlay = np.zeros_like(frame)
        self._render(overlay, counts, gated=target_boxes is not None)
        return overlay


def counts_to_groups(counts: np.ndarray) -> dict[str, int]:
    out: dict[str, int] = {}
    for pid in range(1, 25):
        g = GROUP_OF[pid]
        out[g] = out.get(g, 0) + int(counts[pid])
    return out
