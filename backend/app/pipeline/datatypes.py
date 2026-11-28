"""Shared value objects passed between pipeline stages."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class VideoMeta:
    duration_seconds: float
    fps: float
    width: int
    height: int
    frame_count: int         # decoded-frame estimate (duration x fps), not the header count
    interlaced: bool = False  # first decoded frame is flagged interlaced (50i broadcast)


@dataclass
class Detection:
    """One logo detection in one sampled frame."""

    t: float                 # presentation timestamp (PTS) of the sampled frame, seconds
    class_id: int
    raw_name: str            # model class name, e.g. "bartercard_home"
    brand_key: str           # normalized, e.g. "bartercard"
    brand_name: str          # display name, e.g. "Bartercard"
    conf: float
    xyxy: tuple[float, float, float, float]
    track_id: int            # -1 if the tracker produced no id this frame
    frame_w: int
    frame_h: int
    visibility: float = 0.0  # filled by visibility stage
    # Individual Tier-1 factor components (filled by the visibility stage). Kept
    # separately so AI-percentage can be recomputed later under a different
    # subset of enabled factors WITHOUT re-running detection. visibility is still
    # the product of all four.
    f_size: float = 1.0      # sqrt(box_area / frame_area)
    f_pos: float = 1.0       # Gaussian position score (centre=1, corner~0.1)
    f_clarity: float = 1.0   # detector confidence
    f_obb: float = 1.0       # OBB penalty (1.0 for HBB model)
    body_zone: str | None = None  # filled by body-zone stage
    # Team-filter verdict: True = on a target-team player (keep), False = on an
    # opponent/referee or unattached (drop). None = stage disabled.
    on_target_team: bool | None = None
    # Why: owner's label "target" / "other", "unknown" (owner not confident yet)
    # or "unassigned" (no person box holds the logo). None = stage disabled.
    team_state: str | None = None
    # Screen time this sample stands for: gap to the next sampled frame (real
    # PTS spacing, not 1/sample_fps). Filled after the sampling pass.
    dt: float = 0.0
    # Broadcast context of the detection (doc 01 §4.3): "live" or "graphic"
    # (static scorebug / watermark). Only "live" counts as kit exposure.
    context: str = "live"
    # Local sharpness of the logo crop (variance of Laplacian on a 64x32 resize).
    # Descriptive feature only: not part of visibility until calibrated (doc 06).
    f_sharp: float | None = None

    @property
    def cx(self) -> float:
        return (self.xyxy[0] + self.xyxy[2]) / 2

    @property
    def cy(self) -> float:
        return (self.xyxy[1] + self.xyxy[3]) / 2

    @property
    def area(self) -> float:
        return max(0.0, self.xyxy[2] - self.xyxy[0]) * max(0.0, self.xyxy[3] - self.xyxy[1])


@dataclass
class PersonPose:
    """One detected person with COCO-17 keypoints in one frame."""

    xyxy: tuple[float, float, float, float]
    # 17 keypoints, each (x, y, conf). COCO order.
    keypoints: list[tuple[float, float, float]] = field(default_factory=list)
