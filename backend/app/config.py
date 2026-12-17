"""Central runtime configuration.

Every tunable lives here so the pipeline code never hard-codes a path, threshold,
or infrastructure choice. Swapping to the full production stack later means
changing env vars (DB_URL, STORAGE_BACKEND, QUEUE_BACKEND) — not editing logic.
"""
from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field

# backend/ root (this file is backend/app/config.py)
BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_DIR.parent

# Everything that is data rather than source (weights, runs, DB, uploads, match
# videos, reports) lives OUTSIDE the git repo, in one data root. Default is the
# sibling folder `bradford_bulls_data/`; override with LOGOLENS_DATA_DIR.
#   <DATA_ROOT>/backend/          app.db, uploads/, output/, kit_anchors/, team_refs.pkl
#   <DATA_ROOT>/models/runs/      RF-DETR / YOLO training runs (checkpoints)
#   <DATA_ROOT>/models/logo_detection_runs/   older YOLO26 runs
#   <DATA_ROOT>/models/weights/   stock ultralytics weights (yolo11*.pt)
#   <DATA_ROOT>/match_input/, match_reports/  full-match CLI in/out
DATA_ROOT = Path(
    os.environ.get("LOGOLENS_DATA_DIR") or (REPO_ROOT.parent / "bradford_bulls_data")
).expanduser()
APP_DATA_DIR = DATA_ROOT / "backend"
MODELS_DIR = DATA_ROOT / "models"
WEIGHTS_DIR = MODELS_DIR / "weights"
# Club / league configuration (kits, sponsor logos) — tracked in git.
REGISTRY_DIR = REPO_ROOT / "registry"
BRADFORD_CLUB_DIR = REGISTRY_DIR / "super_league" / "clubs" / "bradford_bulls"

# Pinned production logo checkpoint (validated; never auto-pick "newest").
DEFAULT_RFDETR_CHECKPOINT = MODELS_DIR / "runs" / "rfdetr_matchsplit_r896" / "checkpoint_best_ema.pth"
DEFAULT_YOLO_CHECKPOINT = MODELS_DIR / "logo_detection_runs" / "logo_yolo26m" / "weights" / "best.pt"


def _default_logo_model() -> str:
    """Legacy YOLO26 logo weights; overridable via MODEL_PATH."""
    return str(DEFAULT_YOLO_CHECKPOINT)


def _default_rfdetr_model() -> str:
    """Pinned RF-DETR checkpoint; overridable via RFDETR_MODEL_PATH."""
    return str(DEFAULT_RFDETR_CHECKPOINT)


def resolve_repo_path(p: str) -> str:
    """Resolve a possibly-relative path from .env so the same value works on
    every machine: absolute paths are kept; relative ones are tried against the
    current dir, the repo root, backend/, the data root and the models dir."""
    if not p:
        return p
    path = Path(p).expanduser()
    if path.is_absolute():
        return str(path)
    for base in (Path.cwd(), REPO_ROOT, BACKEND_DIR, DATA_ROOT, MODELS_DIR):
        if (base / path).exists():
            return str((base / path).resolve())
    return str(path)


def short_model_path(path: str) -> str:
    """Checkpoint path relative to the models dir when inside it, else
    `<run folder>/<file>`, so reports never carry a user's absolute path."""
    p = Path(path)
    try:
        return p.resolve().relative_to(MODELS_DIR.resolve()).as_posix()
    except ValueError:
        return f"{p.parent.name}/{p.name}" if p.parent.name else p.name


def resolve_weights(name: str) -> str:
    """Stock ultralytics weights: an existing path wins, then WEIGHTS_DIR/<name>;
    otherwise the bare name is returned so ultralytics downloads it."""
    if not name:
        return name
    found = resolve_repo_path(name)
    if Path(found).exists():
        return found
    local = WEIGHTS_DIR / Path(name).name
    return str(local) if local.exists() else name


_RFDETR_CONFIG_TYPES = {
    "RFDETRNanoConfig": "nano", "RFDETRSmallConfig": "small",
    "RFDETRMediumConfig": "medium", "RFDETRBaseConfig": "base",
    "RFDETRLargeConfig": "large", "RFDETR2XLargeConfig": "2xlarge",
}


def rfdetr_checkpoint_meta(checkpoint: str) -> dict:
    """Read the `training_config.json` that rfdetr writes next to a run's
    checkpoints (same folder, or the parent of a `weights/` folder).

    Returns {variant, resolution, class_names} for whatever is known, or {}
    when there is no such file (older runs) — callers then keep their
    configured defaults, so nothing changes for those checkpoints.
    """
    import json

    ck = Path(checkpoint)
    for cand in (ck.parent / "training_config.json", ck.parent.parent / "training_config.json"):
        if cand.is_file():
            try:
                cfg = json.loads(cand.read_text(encoding="utf-8"))
            except Exception:  # pragma: no cover - unreadable file -> no meta
                return {}
            meta: dict = {"source": str(cand)}
            variant = _RFDETR_CONFIG_TYPES.get(cfg.get("model_config_type", ""))
            if variant:
                meta["variant"] = variant
            res = (cfg.get("model_config") or {}).get("resolution")
            if res:
                meta["resolution"] = int(res)
            names = cfg.get("class_names")
            if isinstance(names, list) and names:
                meta["class_names"] = [str(n) for n in names]
            return meta
    return {}


# Currencies an upload may price in (design/08 W9); EMV is in the CPM's currency.
SUPPORTED_CURRENCIES = frozenset({"GBP", "USD", "EUR"})


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── Service ──────────────────────────────────────────────────────────
    app_name: str = "Logo Analytics API"
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"

    # ── Storage (swap STORAGE_BACKEND=s3 + add storage/s3.py later) ──────
    storage_backend: str = "local"
    storage_dir: Path = APP_DATA_DIR / "uploads"

    # ── Database (swap DB_URL -> postgresql+psycopg://... later) ─────────
    db_url: str = f"sqlite:///{(APP_DATA_DIR / 'app.db').as_posix()}"

    # ── Queue (swap QUEUE_BACKEND=celery + add jobs/celery_app.py later) ─
    queue_backend: str = "inprocess"
    worker_concurrency: int = 1

    # ── Models ───────────────────────────────────────────────────────────
    # Logo detector backend: "rfdetr" = the pinned production RF-DETR checkpoint
    # (match split, doc 02); "yolo" = legacy YOLO26m (ultralytics 8.3.40 only,
    # not validated on the match split) kept as a fallback.
    logo_backend: str = "rfdetr"
    model_path: str = ""            # YOLO weights; filled by _default_logo_model() if empty
    # RF-DETR weights (only used when logo_backend=rfdetr). The .pth has no
    # class names baked in; they come from the run's training_config.json
    # (see rfdetr_class_names_source below).
    rfdetr_model_path: str = ""     # filled by _default_rfdetr_model() if empty
    #   Relative paths resolve against the repo root, so one .env value works on
    #   Windows and macOS, e.g. runs/rfdetr_matchsplit_r896/checkpoint_best_ema.pth
    rfdetr_variant: str = "auto"    # auto | nano | small | medium | base | large | 2xlarge
    #   auto = read the variant from the run's training_config.json
    rfdetr_resolution: int = 0      # 0 = training resolution from training_config.json
    #   when present (e.g. 896 for rfdetr_matchsplit_r896), else the variant default
    # Where brand names for RF-DETR class ids come from:
    #   auto   = the run's training_config.json class_names when present, else
    #            RFDETR_CLASS_NAMES + rfdetr_class_offset (legacy runs only)
    #   config = RFDETR_CLASS_NAMES + rfdetr_class_offset; refused when the run
    #            has its own class names (the legacy order mislabels brands)
    rfdetr_class_names_source: str = "auto"
    # RF-DETR confidence floor — SEPARATE from `conf` (which is tuned for YOLO).
    # Doc 02 §8.2 (2026-11-28): on the 5 verification clips, 0.35 changed the
    # reported numbers by 0 % (team filter on) to -1 % (off), so 0.20 stays
    # until an audited test set and a full match decide it (02b L2, L13).
    rfdetr_conf: float = 0.20
    # Per-track brand majority vote of the RF-DETR IoU tracker. Off since doc 03
    # §8.3 (2026-11-28): at 2 fps the tracker links neighbouring logos (KLG and
    # AON on the same shorts) and the vote overwrote correct labels — 30 spot-
    # checked rewrites: raw label right in 22, voted label right in 0; WAPE vs
    # 30 fps 11.6 % with the vote, 7.1 % without. True only to reproduce old runs.
    rfdetr_brand_vote: bool = False
    # category_id of the FIRST brand in the model's output. The training COCO had
    # id 0 = 'logos' placeholder and brands at 1..17, so predicted class_id is
    # 1-indexed into RFDETR_CLASS_NAMES. Set to 0 if your brand names come out
    # shifted by one.
    rfdetr_class_offset: int = 1
    # Pose model is a SEPARATE stock checkpoint used only for body-zone
    # attribution — the fine-tuned logo model is detect-only and can't produce
    # human keypoints. YOLO26 has no pose variant yet, so we use YOLO11-pose
    # (newest available generation). Bump to yolo11m/x-pose.pt for better zones.
    pose_model: str = "yolo11n-pose.pt"   # auto-downloaded by ultralytics
    device: str = "auto"            # auto | cpu | mps | cuda | 0

    # ── Inference / sampling ─────────────────────────────────────────────
    sample_fps: float = 2.0         # frames analysed per second of video (PTS grid)
    # Deinterlace (bwdif) sources whose frames are flagged interlaced (1080i50).
    deinterlace: bool = True
    # Timestamp gaps: in containers listed in pts_hole_formats (stream captures,
    # where a jump is a discontinuity) a forward PTS jump longer than
    # pts_hole_seconds is a hole — missing content, not screen time. Elsewhere
    # (MP4/MOV) a gap is a held picture, as players show it, and counts.
    pts_hole_seconds: float = 1.0
    pts_hole_formats: str = "mpegts,hls"
    # Any container: one sampled frame is credited with at most this much screen
    # time (a held picture longer than this is logged in result.sampling.longHolds).
    sample_max_hold_seconds: float = 5.0
    # A backward PTS step longer than this is a reset (rebased); shorter ones are
    # jitter / out-of-order frames and are clamped without shifting the clock.
    pts_reset_seconds: float = 1.0
    # Fallback when the stream declares no frame rate; header frame count that
    # disagrees with stream timing by more than this fraction is logged.
    ingest_default_fps: float = 25.0
    ingest_header_tolerance: float = 0.02
    ingest_interlace_probe_frames: int = 30  # frames probed at start and middle for the interlaced flag
    imgsz: int = 1280               # model was trained at 1280; lower for speed
    conf: float = 0.25              # detection confidence floor
    iou: float = 0.5
    tracker: str = "bytetrack.yaml"
    enable_pose: bool = True        # body-zone attribution

    # ── Broadcast structure pass (doc 01 C3/C4): one cheap decode before analytics
    structure_enabled: bool = True
    shot_detection_enabled: bool = True   # TransNetV2 (pip transnetv2-pytorch)
    shot_threshold: float = 0.3           # per-frame transition prob.; 0.3 chosen on doc 01 E2
    shot_device: str = "cpu"              # no MPS kernel for BatchNorm3d (crashes)
    shot_batch_windows: int = 8           # 100-frame windows per TransNetV2 forward
    # Cuts up to t are final once frames this far past t are scored.
    structure_cut_lookahead_seconds: float = 1.0
    # Stall guard, per sample: the longest the analytics loop waits for one cut
    # decision. Past it the worker is stopped and cuts are switched off for the
    # job (logged in result.structure.error). Not a budget for the whole job.
    structure_max_wait_seconds: float = 120.0
    # After the analytics loop, wait at most this long for the worker to finish
    # (it builds the masks); if it is still running, masks are skipped.
    structure_join_timeout_seconds: float = 300.0
    # Static-overlay mask: grayscale thumbnails sampled at overlay_fps, pixels
    # within ±overlay_tol of the window median in ≥ overlay_stable_frac of the
    # window AND on an edge of the median are "graphic" (scorebug, watermark).
    overlay_mask_enabled: bool = True
    overlay_fps: float = 2.0
    overlay_thumb_width: int = 160
    overlay_window_seconds: float = 120.0
    overlay_step_seconds: float = 10.0
    overlay_tol: int = 10
    overlay_stable_frac: float = 0.9
    overlay_dilate_px: int = 2
    overlay_min_window_seconds: float = 10.0  # shorter windows can't judge stability
    overlay_bucket_px: int = 8                # spatial bucket for the same-place search
    # A detection is "graphic" when ≥ this share of its box is in the mask AND
    # boxes of any brand sat at the same place (IoU ≥ overlay_static_iou) for at
    # least overlay_min_static_seconds of screen time — shirt logos move,
    # graphics don't. In seconds so the rule is the same at any SAMPLE_FPS.
    overlay_min_box_frac: float = 0.5
    overlay_static_iou: float = 0.7
    overlay_min_static_seconds: float = 1.0
    # Logo-crop sharpness feature: crop resized to this size before the Laplacian.
    sharp_crop_width: int = 64
    sharp_crop_height: int = 32

    # ── Annotated preview video ──────────────────────────────────────────
    preview_enabled: bool = True
    # Temporal smoothing of the preview: track boxes across frames, vote each
    # box's brand, and "coast" (hold) a box for a few frames when detection
    # drops — kills the per-frame flicker / brand-flipping that RF-DETR's
    # low-confidence boxes produce. Applies to both backends.
    preview_stabilize: bool = True
    preview_stab_coast: int = 4     # frames to keep drawing a box after it drops
    preview_stab_min_hits: int = 2  # frames a box must persist before it's drawn
    preview_width: int = 960        # downscale preview frames to this width
    preview_imgsz: int = 960        # detection size for the preview pass (speed)
    # Preview runs detection on EVERY frame at native fps (smooth, like the YOLO
    # notebook), separate from the sampled analytics pass. Cap total frames so a
    # long match doesn't trigger full-fps inference over hours — 1800 native
    # frames ≈ first 60–72s of footage.
    preview_max_frames: int = 1800

    # ── Body-part segmentation (DensePose / Detectron2) ──────────────────
    # Heavy + needs detectron2+densepose (CUDA recommended). The stage is
    # skipped gracefully if those aren't importable, so the rest of the
    # pipeline always runs. On CPU keep fps/frames low.
    enable_bodyseg: bool = True
    # Engine: "yolo" = YOLO11-seg + pose (runs on MPS/GPU, fast, segments every
    # frame → smooth, multi-person). "densepose" = DensePose (CUDA/CPU only,
    # pixel-perfect, no MPS). Default yolo so Apple GPUs are used.
    bodyseg_engine: str = "yolo"
    bodyseg_seg_model: str = "yolo11n-seg.pt"  # ultralytics seg weights (yolo engine)
    bodyseg_fps: float = 3.0          # DensePose-only: refresh rate/sec (overlay
                                      # held between runs). yolo runs every frame.
    bodyseg_max_frames: int = 900     # cap on native output frames (~30s @30fps)
    bodyseg_width: int = 960          # downscale output width
    bodyseg_alpha: float = 0.55       # overlay opacity over the frame
    bodyseg_conf: float = 0.7         # person detection threshold
    bodyseg_config: str = ""          # densepose yaml path; empty -> auto-detect
    bodyseg_weights: str = (
        "https://dl.fbaipublicfiles.com/densepose/"
        "densepose_rcnn_R_50_FPN_s1x/165712039/model_final_162be9.pkl"
    )

    # ── Team filter (count only logos on TARGET-team players) ────────────
    # Filters logo detections to those worn by the target team (Bradford),
    # dropping opponent/referee/board hits of shared sponsors. Runs as part of
    # the standard upload flow: if no refs file exists, references are
    # AUTO-BOOTSTRAPPED from the uploaded video (cluster jerseys, pick the
    # target cluster via kit anchors or kit luminance). Designed for CUDA
    # (DEVICE=0); SigLIP falls back to colour-only if transformers is missing;
    # any failure disables the stage gracefully (analysis runs unfiltered).
    team_filter_enabled: bool = True
    team_auto_refs: bool = True           # bootstrap refs from the video itself
    # Frames sampled for the bootstrap. Generous because crops that are
    # overlapped (tackles), clipped at the frame edge, or blurry are discarded
    # — busy clips can yield only a handful of usable crops per frame.
    team_bootstrap_frames: int = 96
    # Kits considered dark for the luminance pick (csv). Bradford away = black.
    team_dark_kits: str = "away"
    team_refs_path: str = ""              # default: data/team_refs.pkl
    team_person_model: str = "yolo11m.pt" # person detector (auto-downloaded)
    team_person_conf: float = 0.35
    team_person_imgsz: int = 960
    team_siglip_every: int = 5            # re-embed each track every N sampled frames
    team_hysteresis: float = 1.25         # vote lead needed to flip a track's label
    team_vote_decay: float = Field(default=0.95, gt=0, le=1)
    team_min_vote_margin: float = Field(default=0.20, ge=0, le=1)
    team_min_votes: float = 2.0           # vote mass before an OTHER label may drop logos
    team_keep_unknown: bool = True        # keep logos on not-yet-confident tracks
    team_pose_torso: bool = True          # locate the shirt from pose keypoints,
                                          # not the bbox band (close-up footage)
    team_keep_unassigned: bool = False    # keep logos not attached to any person
    team_save_debug_refs: bool = True     # copy bootstrapped refs to DATA_ROOT/backend/auto_refs

    # ── Team-detection overlay video ─────────────────────────────────────
    # Standalone video showing the team filter's view: tracked persons boxed
    # by voted team (TARGET vs OTHER). Runs a fresh tracking pass at native
    # fps, capped like the preview so long matches stay cheap.
    teamdet_video_enabled: bool = True
    teamdet_max_frames: int = 900         # native output frames (~30s @30fps)
    teamdet_width: int = 960              # downscale output width

    # ── Upload limits ────────────────────────────────────────────────────
    max_upload_mb: int = 2048
    allowed_ext: str = ".mp4,.mov,.avi,.mkv"

    # ── Exposure / pricing defaults (see LOGOS_Exposure_Pricing_Algorithm.md)
    # Below this a detection doesn't count toward a segment. The pricing doc
    # suggests 0.1. Measured (design/06 §1.3, §8): the visibility product has
    # no unit, its median is ~0.009, and 0.02 already drops ~3/4 of detections
    # (74 % on 5 clips, 81 % on 2 full matches; 59-100 % per clip), mostly real
    # small or blurred logos, which changes brand shares. Replacing it is
    # design/06-07 work, pending a decision.
    visibility_floor: float = 0.02
    # QI valuation (design/20), chosen on the Settings page. Our own weights, not
    # calibrated: full_size is sqrt(box area / frame area) scoring 1 (0.1 = 1 % of the frame).
    qi_full_size: float = Field(default=0.1, gt=0, le=1)
    qi_location_floor: float = Field(default=0.25, ge=0, le=1)
    qi_clutter_k: float = Field(default=0.15, ge=0)
    qi_full_seconds: float = Field(default=1.0, ge=0)
    qi_short_factor: float = Field(default=0.5, ge=0, le=1)
    # Currency of CPM and EMV when an upload names none; also the currency of
    # analyses from before 2026-11-28, whose CPM had no stated currency (user
    # decision, design/08 §8). Uploads may choose one of SUPPORTED_CURRENCIES.
    default_currency: str = "GBP"
    # Analysis health card thresholds (design/09 §8): warn when the team filter drops
    # at least this share of detections, when at least this share of its decisions
    # rest on the keep/drop policy, and when exposure seconds fall below this share
    # of Screen seconds (visibility floor).
    health_team_drop_rate: float = Field(default=0.6, ge=0, le=1)
    health_policy_share: float = Field(default=0.5, ge=0, le=1)
    health_floor_kept_share: float = Field(default=0.3, ge=0, le=1)
    # Overrides `git describe` in the run manifest (deploys without .git).
    code_version: str = ""
    # Brand-level runs bridge absences up to this many seconds (in time, not
    # samples, so segments don't change with SAMPLE_FPS). Runs also break at cuts.
    segment_gap_seconds: float = 1.0

    # ── Brand analytics (design/12) ───────────────────────────────────────
    # Bucket width of the per-brand "exposure over time" series, and the grid of
    # the on-screen position heatmap (columns x rows of the frame).
    analytics_bucket_seconds: float = Field(default=60.0, gt=0)
    analytics_heatmap_cols: int = Field(default=6, ge=1)
    analytics_heatmap_rows: int = Field(default=4, ge=1)

    # ── Scene clips (design/12) ───────────────────────────────────────────
    # A logo is "clearly visible" in a sample when the short side of its box is
    # at least this share of the frame height (percent; 2 % = 22 px at 1080p,
    # ~15 arcmin on a TV seen from 2.5 m, about where text becomes readable [SL]).
    # Height, not area: a long logo with small letters has a large area but is
    # unreadable. A shot anchors a scene when one brand is clearly visible for at least
    # `scene_min_logo_seconds` in it. Scenes are whole shots joined into
    # [scene_min_seconds, scene_max_seconds]; a brand reel takes that brand's
    # best scenes up to `scene_reel_max_seconds`.
    scene_min_logo_height_pct: float = Field(default=2.0, ge=0)
    scene_min_logo_seconds: float = Field(default=1.0, ge=0)
    scene_min_seconds: float = Field(default=6.0, gt=0)
    scene_max_seconds: float = Field(default=20.0, gt=0)
    scene_reel_max_seconds: float = Field(default=60.0, gt=0)
    # Logo segments (design/18): every piece of the video with a logo, split by
    # scene_min_seconds / scene_max_seconds, rendered with boxes and stored after
    # each analysis. Off = a clip is rendered when somebody opens it.
    segment_auto_render: bool = True
    segment_width: int = Field(default=1280, ge=160)
    # Detector runs per second of clip; boxes follow the picture in between. A full
    # match is ~170k frames, so detecting on each one takes longer than the match.
    segment_detect_fps: float = Field(default=10.0, gt=0)
    # Shot type from the tallest person box (share of frame height), median over
    # the shot's samples: >= close-up -> "close-up", >= medium -> "medium",
    # else "wide". No person data -> type unknown.
    shot_closeup_person_height: float = Field(default=0.45, gt=0, le=1)
    shot_medium_person_height: float = Field(default=0.2, gt=0, le=1)

    # ── Commercial insights (design/17) ───────────────────────────────────
    # Market benchmarks (third-party reports, some confidential, so data and not
    # source). Empty = DATA_ROOT/benchmarks/kit_benchmarks.yaml; no file = no
    # league comparison, the measured numbers are unaffected.
    benchmarks_file: str = ""
    # Registry club whose pack says which brand sits where on the kit.
    commercial_club: str = "bradford_bulls"
    # Videos at least this long count as a full match (season averages and
    # projections). Match recordings here run 93-104 min, highlights up to 12 min
    # [ĐO-DA, app.db 2026-12-12], so anything between ~15 and ~80 min separates them.
    commercial_full_match_min_seconds: float = Field(default=3600.0, gt=0)

    # ── Generic registry onboarding (design/11 Phase 3a) ─────────────────
    # Limits on an uploaded Club Pack zip (club.yaml + kits/ + logos/), checked
    # before anything is unpacked: total uncompressed size and number of files.
    registry_pack_max_mb: float = Field(default=200.0, gt=0)
    registry_pack_max_files: int = Field(default=500, ge=1)

    # ── Generic day-0 matcher B0 (design/10 §3.4, plan Phase 0 / E0) ──────
    # Frozen image embedding (Hugging Face id) compared against "broadcastised"
    # renders of the club's logo files: every file on each kit colour, at each
    # short-side size (px), `per_size` random views (blur, JPEG, perspective).
    # A brand's image score = mean of its `top_k` most similar renders. OCR text
    # matching a candidate's words with similarity >= `ocr_min_similarity`
    # overrides the image score. Crops are cut with `crop_pad` margin per side.
    generic_embed_model: str = "google/siglip2-base-patch16-naflex"
    generic_gallery_sizes_px: list[int] = [16, 24, 32, 48, 64, 96]
    generic_gallery_per_size: int = Field(default=3, ge=1)
    generic_gallery_top_k: int = Field(default=3, ge=1)
    generic_ocr_min_similarity: float = Field(default=0.8, gt=0, le=1)
    generic_crop_pad: float = Field(default=0.1, ge=0)
    # Gallery additions (design/14 §2, §5): single-ink variants of every logo, and
    # directional motion blur up to this share of the logo's short side.
    generic_gallery_mono: bool = True
    generic_gallery_motion: float = Field(default=0.15, ge=0)
    # Broadcast white balance / lighting: random per-channel gains up to this
    # share (0.25 = a white shirt can render cream under floodlights).
    generic_gallery_cast: float = Field(default=0.25, ge=0, le=0.6)
    # A logo file is not rendered on a kit colour that fewer than this share of
    # its opaque pixels stand out from (blank references act as hubs).
    generic_gallery_min_visible: float = Field(default=0.05, ge=0, le=1)
    # No single-ink variant when the mark fills more than this share of its
    # convex hull (badge silhouettes become blobs). 0.7 sits in the gap between
    # lettering 0.14-0.56 and badges 0.78-1.0 on the Bradford files (design/14 §5.6).
    generic_gallery_mono_max_solidity: float = Field(default=0.7, gt=0, le=1)
    # Synthetic kit logos (design/15, app/generic/synth): a logo printed on the
    # kit's own fabric over a torso cylinder and folds. Visible arc of the
    # cylinder up to 2 x this (radians); fold amplitude as a share of the logo
    # height; brightness swing where the cloth tilts 30 degrees (gentler folds
    # shade proportionally less).
    generic_synth_bend_max: float = Field(default=0.9, ge=0, le=1.0)
    generic_synth_fold_amp: float = Field(default=0.06, ge=0, le=0.5)
    generic_synth_fold_shade: float = Field(default=0.15, ge=0, le=0.9)
    # Print the logo file as is only when this share of it stands out from the
    # fabric; otherwise the single-ink variant that contrasts most.
    generic_synth_print_visible: float = Field(default=0.6, ge=0, le=1)
    # Kit-pasted views per logo file and size (random fabric patch each). Sizes
    # are the logo's short side in px, apart from the matcher gallery's: no
    # 16 px (no real crop that small in E0, smallest 10 % about 25 px) and a
    # 128 px close-up size (real crops up to about 160 px).
    generic_synth_views_per_size: int = Field(default=8, ge=1)
    generic_synth_sizes_px: list[int] = [24, 32, 48, 64, 96, 128]
    # Logo width as a share of the fabric patch (min, max); plain fabric windows
    # taken per kit picture; colour spread (0-255) allowed inside one window.
    generic_synth_logo_width: list[float] = [0.4, 0.75]
    generic_synth_patches_per_picture: int = Field(default=24, ge=1)
    # Detail a kit sample keeps: drawn at this share of its size and upscaled
    # back (min, max), as a broadcast crop is softer than its pixel count.
    generic_synth_soften: list[float] = [0.55, 0.85]
    generic_synth_fabric_colour_tol: float = Field(default=40.0, gt=0)
    # View angles of the printed shirt (design/15 §2.5), estimates [SL] until pose
    # statistics of full matches replace them: in-plane lean mostly upright
    # (normal, sd) with a share of views at any lean up to the max (contact,
    # players on the ground); body turned away up to YAW_MAX; camera elevation
    # and torso lean up to PITCH_MAX; camera distance in window sizes (far =
    # nearly affine, as broadcast cameras are).
    generic_synth_roll_sd_deg: float = Field(default=10.0, ge=0, le=90)
    generic_synth_roll_wide_share: float = Field(default=0.05, ge=0, le=1)
    generic_synth_roll_max_deg: float = Field(default=90.0, ge=0, le=180)
    generic_synth_yaw_max_deg: float = Field(default=45.0, ge=0, le=80)
    generic_synth_pitch_max_deg: float = Field(default=30.0, ge=0, le=80)
    generic_synth_view_focal: float = Field(default=4.0, gt=0.5)
    # Synthetic frames (design/16): prints drawn on players of real frames.
    # Person masks and skeletons; nominal torso (shoulder width, shoulder-to-hip,
    # cm) that slot areas are laid out on; share of a slot's area limit a print
    # fills; repainted shirt margin beyond the shoulder/hip quad (torso units);
    # shirt lighting window and arm width (x shoulder width); players under
    # MIN_SHOULDER_PX are ignore regions. Estimates [SL] (design/16 §6).
    generic_synth_frame_seg_model: str = "yolo11x-seg.pt"
    generic_synth_frame_pose_model: str = "yolo11x-pose.pt"
    generic_synth_frame_imgsz: int = Field(default=1280, ge=320)
    generic_synth_frame_conf: float = Field(default=0.4, gt=0, lt=1)
    # Persons down to this confidence that are not used become ignore regions.
    generic_synth_frame_ignore_conf: float = Field(default=0.15, gt=0, lt=1)
    # The torso quad runs between the shoulder and hip JOINTS (pose keypoints),
    # not the shirt's edges: (width between the shoulder joints, height from
    # shoulders to hips) in cm, and the hip joints' width as a share of the
    # shoulders'. A front-on upright player's quad is about 0.67 wide per
    # height (p75 of 278 torsos; median 0.61 with turned players) and 0.66 at
    # the hips; 45 x 50 cm drew every mark at ~0.57 of its width (review 12).
    generic_synth_torso_cm: list[float] = [34.0, 50.0]
    generic_synth_torso_hip_ratio: float = Field(default=0.66, gt=0, le=1.5)
    generic_synth_slot_fill: list[float] = [0.6, 1.0]
    generic_synth_torso_margin: float = Field(default=0.1, ge=0, le=0.5)
    # Shorts, sleeves and socks as print panels (design/16 §2.9, synth/limbs);
    # off = torso only, for comparing the two. Sizes (width, height in cm) and
    # half widths (x shoulder width) are estimates [SL].
    generic_synth_limbs: bool = True
    generic_synth_shorts_cm: list[float] = [44.0, 32.0]
    generic_synth_sleeve_cm: list[float] = [13.0, 24.0]
    generic_synth_sock_cm: list[float] = [11.0, 28.0]
    generic_synth_sleeve_half_width: float = Field(default=0.17, gt=0)
    generic_synth_sock_half_width: float = Field(default=0.13, gt=0)
    generic_synth_hand_radius: float = Field(default=0.2, ge=0)   # disc kept clear past each wrist (x shoulder width)
    generic_synth_light_window: float = Field(default=0.25, gt=0)
    generic_synth_arm_width: float = Field(default=0.2, gt=0)
    generic_synth_min_shoulder_px: float = Field(default=14.0, ge=1)
    # A used shirt: on the pitch (grass share of the ground around the legs),
    # at least this share of the torso in its base colour; non-fabric pieces
    # running edge to edge of the visible shirt and at least STRIPE_SPAN of the
    # torso long are stripes/trim (kept), the rest are real prints (erased). Erase marks per player (Poisson mean)
    # where nothing is drawn; slot position jitter (torso units); share of
    # players whose logos are dealt to random shirt slots.
    generic_synth_pitch_green_min: float = Field(default=0.25, ge=0, le=1)
    generic_synth_min_fabric_share: float = Field(default=0.45, ge=0, le=1)
    # A torso closer than this (CIELAB) to the wearer's own skin (face, forearms) is bare.
    generic_synth_skin_dist: float = Field(default=12.0, ge=0)
    # Skin cut out of a shirt only in patches at least this wide (x shoulder width).
    generic_synth_skin_open: float = Field(default=0.02, ge=0, le=0.2)
    generic_synth_stripe_span: float = Field(default=0.25, gt=0)
    # Stripes are thicker than print lettering: non-fabric bands surviving an
    # opening this wide (x shoulder width) are stripe candidates. Erased prints
    # are grown by ERASE_GROW x shoulder width (anti-aliased edges).
    generic_synth_stripe_thick: float = Field(default=0.05, gt=0)
    # Strokes closer than this (x shoulder width) belong to one print, erased whole.
    generic_synth_print_gap: float = Field(default=0.06, gt=0)
    # A torso whose "prints" cover more than this share is a busy design the
    # stripe test could not separate: not used (ignore region), not erased.
    # A back with its number and sponsors reaches 0.3 (review 09: 14 % of backs
    # > 0.3, 5 % > 0.4; fronts at most 0.27), so the line is 0.4.
    generic_synth_max_print_share: float = Field(default=0.4, gt=0, le=1)
    generic_synth_erase_grow: float = Field(default=0.015, ge=0)
    # ... and by at least this many px: a print's soft edge (camera blur, about
    # two sigma of it) passes as shaded fabric and would stay as a ghost.
    generic_synth_erase_grow_min_px: int = Field(default=4, ge=0)
    generic_synth_fake_erase_rate: float = Field(default=1.0, ge=0)
    generic_synth_slot_jitter: float = Field(default=0.04, ge=0, le=0.3)
    generic_synth_layout_shuffle: float = Field(default=0.5, ge=0, le=1)
    # Share of prints keeping the plate (box, badge) of boxed artwork; the rest
    # print the mark alone in ink, as most shirts do (review 07: boxed prints
    # were the main gap between drawn and real kit logos).
    generic_synth_plate_share: float = Field(default=0.15, ge=0, le=1)
    # Share of prints in one ink (the mono variant contrasting most with the
    # shirt) even when the file's colours would read; real kit prints are
    # mostly single-colour.
    generic_synth_mono_share: float = Field(default=0.6, ge=0, le=1)
    # Label convention (design/16 §3): a print counts when at least MIN_VISIBLE
    # of it is seen and its visible box is at least MIN_BOX_PX (frame px) on the
    # short side; otherwise it is an ignore region.
    generic_synth_min_visible: float = Field(default=0.4, ge=0, le=1)
    generic_synth_min_box_px: float = Field(default=8.0, ge=1)
    # ... and at least MIN_BOX_INPUT_PX at the detector's input (the frame's long
    # side resized to MODEL_INPUT_PX), and the print changes the shirt by at
    # least MIN_INK_CONTRAST (mean RGB distance): a white mark on a white shirt
    # is not a positive.
    generic_synth_model_input_px: int = Field(default=896, ge=64)
    generic_synth_min_box_input_px: float = Field(default=10.0, ge=1)
    generic_synth_min_ink_contrast: float = Field(default=25.0, ge=0)
    # After the broadcast chain a positive must still read at least this
    # strongly (CIELAB, print core vs fabric ring); fainter ones become ignore.
    generic_synth_min_print_contrast: float = Field(default=15.0, ge=0)
    # Optical blur of the drawn prints (frame px, range) where no real print of
    # the player or the frame gives a sharpness to match (design/16 §2).
    generic_synth_print_blur_px: list[float] = [1.0, 2.0]
    # Artwork is area-averaged to this many times its on-screen size before the
    # perspective warp (no point-sampling of a 3,000 px logo into 40 px).
    generic_synth_print_oversample: float = Field(default=1.0, ge=1.0, le=8.0)
    # Used players left without prints, and backs given a number again.
    generic_synth_blank_share: float = Field(default=0.15, ge=0, le=1)
    generic_synth_number_share: float = Field(default=0.8, ge=0, le=1)
    # ... and of those, the share that also gets a surname line above it.
    generic_synth_name_share: float = Field(default=0.8, ge=0, le=1)
    # Whole-frame broadcast chain: resample factor range, x264 CRF range.
    generic_synth_frame_scale: list[float] = [0.6, 1.0]
    generic_synth_crf: list[int] = [23, 33]
    # Render profile (design/16 §2.8), measured per video without labels: CRF
    # calibrated on up to PROFILE_KEYFRAMES keyframes; real prints sampled
    # every PROFILE_EVERY_SEC. A drawn print takes a real ink seen on shirts
    # within PROFILE_BASE_DIST (CIELAB) of its shirt's colour (share
    # PROFILE_INK_SHARE; only inks reading at least PROFILE_MIN_CONTRAST), and
    # is faded to no more contrast than a real print of about its size there.
    generic_synth_profile_keyframes: int = Field(default=8, ge=1)
    generic_synth_profile_every_sec: float = Field(default=1.0, gt=0)
    generic_synth_profile_base_dist: float = Field(default=20.0, gt=0)
    generic_synth_profile_ink_share: float = Field(default=0.8, ge=0, le=1)
    generic_synth_profile_min_contrast: float = Field(default=15.0, ge=0)
    # Real "prints" smaller than this are mostly folds, shadows and stripe edges:
    # not used as ink or contrast references.
    generic_synth_profile_min_px: float = Field(default=16.0, ge=1)
    # A real ink measured as seen is pushed at most this many times farther from
    # the shirt colour (in lightness) when the drawn print reads weaker than the
    # real ones: about what the generator's second blur takes away.
    generic_synth_profile_max_reink: float = Field(default=1.5, ge=1)
    # Real prints are ink / contrast references only when their ink, as seen,
    # is near-neutral (CIELAB chroma): coloured patches may be kit trim or
    # fabric shades (review 08). Coloured inks come from the logo artwork.
    generic_synth_profile_max_ink_chroma: float = Field(default=20.0, ge=0)
    # On shirts at least this light (L*) a reference ink must be darker than the
    # shirt, on shirts at most this dark lighter: else it is a highlight / shadow.
    generic_synth_profile_light_base_l: float = Field(default=70.0, ge=0, le=100)
    generic_synth_profile_dark_base_l: float = Field(default=30.0, ge=0, le=100)
    # A two-ink mark's accent drawn in a profile ink takes the main ink's
    # lightness shift and at most this CIELAB chroma (real Bradford accents:
    # p95 C* 4-18 per brand, review 10).
    generic_synth_accent_max_chroma: float = Field(default=20.0, ge=0)
    # ... and a lightness contrast with the shirt of (lo, hi) x the main ink's,
    # on the same side (no white-on-white ring, no near-black on a mid ink).
    generic_synth_accent_contrast: tuple[float, float] = (0.6, 1.2)
    # Redrawn back numbers take the ink of real prints at least this big (px,
    # short side), else of any reference print.
    generic_synth_number_ink_min_px: float = Field(default=48.0, gt=0)
    # Extra Gaussian blur (px) of a drawn print's colour (YCrCb chroma) only,
    # after one 4:2:0 pass: broadcast colour edges are softer than lightness.
    generic_synth_print_chroma_blur: float = Field(default=1.0, ge=0)
    # Drawn print blur (px) is kept within this range whatever the sharpness
    # match picks.
    generic_synth_print_blur_range: tuple[float, float] = (0.5, 2.6)
    # A skin-coloured piece on the shirt is a hand or forearm only when at least
    # (this x shoulder width)^2 of it lies on the player outside the torso.
    generic_synth_hand_min: float = Field(default=0.05, gt=0)
    # Erased prints take the shirt's own texture finer than a Gaussian of this
    # sigma (x shoulder width), copied from clean fabric of the same shirt; 0 =
    # inpaint plus synthetic grain.
    generic_synth_erase_texture: float = Field(default=0.02, ge=0)
    # A skin sample (face, forearm) darker than SKIN_DARK_L (L*) and less red
    # than SKIN_MIN_A (a*) is a sleeve, glove or hair, not skin (dark wrong
    # samples a* <= 5; lighter samples kept: warm light lowers real skin's a*).
    generic_synth_skin_min_a: float = Field(default=6.0)
    generic_synth_skin_dark_l: float = Field(default=25.0, ge=0, le=100)
    # Per-match normalisation of brand scores (z-score per brand over the crops
    # of one match) against "hub" brands; matches with fewer crops are left raw.
    # 0 = off. Off by default: E0 2026-12-09 gave +7 pts on SigLIP v1 and -3 pts
    # on SigLIP 2 (design/14 §5.5); a brand that fills most crops of a match is
    # penalised like a hub.
    generic_match_norm_min_crops: int = Field(default=0, ge=0)
    # Soft slot prior (design/14 §5.3): a brand outside the candidate set of the
    # crop's estimated region loses this much image similarity (SigLIP 2 cosine
    # units) instead of being excluded. E0 2026-12-09: flat between 0.005 and 0.05;
    # 0.03 is the middle of that plateau, not its peak. Negative = hard filter.
    generic_prior_outside_penalty: float = 0.03

    def resolved_model_path(self) -> str:
        return resolve_repo_path(self.model_path) or _default_logo_model()

    def resolved_rfdetr_model_path(self) -> str:
        return resolve_repo_path(self.rfdetr_model_path) or _default_rfdetr_model()

    def resolved_team_refs(self) -> str:
        return resolve_repo_path(self.team_refs_path) or str(APP_DATA_DIR / "team_refs.pkl")

    @property
    def cors_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def pts_hole_format_set(self) -> set[str]:
        return {f.strip().lower() for f in self.pts_hole_formats.split(",") if f.strip()}

    @property
    def allowed_ext_set(self) -> set[str]:
        return {e.strip().lower() for e in self.allowed_ext.split(",") if e.strip()}


@lru_cache
def get_settings() -> Settings:
    return Settings()


# ── Brand display-name mapping ───────────────────────────────────────────
# The fine-tuned model emits raw class names (e.g. "bartercard_home"). The
# dashboard wants clean brand names. We strip _home/_away kit suffixes and look
# up a friendly label, defaulting to Title Case so unknown future sponsors still
# render acceptably.
BRAND_DISPLAY: dict[str, str] = {
    "bradford-bulls": "Bradford Bulls",
    "aon": "Aon",
    "asc_group": "ASC Group",
    "atm": "ATM Hospitality",
    "bartercard": "Bartercard",
    "cch": "CCH",
    "chadlaw": "Chadlaw",
    "ellgren": "Ellgren",
    "em_workwear": "EM Workwear",
    "fairway": "Fairway",
    "klg": "KLG",
    "mcp": "MCP",
    "mna_cladding": "MNA Cladding",
    "mna_support_service": "MNA Support Services",
    "paints_lacquers": "Paints & Lacquers",
    "romantica": "Romantica",
    "top_notch": "Top Notch",
}

# Full sponsor roster for the Location→Logo dropdown. Superset of BRAND_DISPLAY:
# adds shirt sponsors the logo detector wasn't trained on but that still appear on
# the kit (so they can be mapped to a location even without detections of their
# own). floor_tonic is the AWAY main sponsor; top_notch the HOME main sponsor.
SPONSOR_DISPLAY: dict[str, str] = {
    **BRAND_DISPLAY,
    "floor_tonic": "Floor Tonic",
    "lawrence": "Lawrence",
    "cedar_court": "Cedar Court Hotels",
}


_KIT_SUFFIX = re.compile(r"_(home|away|alt|third)$")

# Spellings that older datasets, the legacy class list or seeded settings used
# for the same sponsor; normalize_class maps them onto one key.
BRAND_ALIASES: dict[str, str] = {
    "acs_group": "asc_group",
    "romatica": "romantica",
    "mna_support": "mna_support_service",
}


def normalize_class(raw_name: str) -> str:
    """Canonical brand key: lowercase, kit suffix stripped.

    `aon_home` and `aon_away` both collapse to `aon` so a brand's exposure is
    aggregated across kits.
    """
    key = _KIT_SUFFIX.sub("", raw_name.strip().lower())
    return BRAND_ALIASES.get(key, key)


def display_name(raw_name: str) -> str:
    key = normalize_class(raw_name)
    if key in BRAND_DISPLAY:
        return BRAND_DISPLAY[key]
    # Fallback: prettify "some_brand" -> "Some Brand"
    return key.replace("-", " ").replace("_", " ").title()


# ── RF-DETR class order ──────────────────────────────────────────────────
# Unlike the YOLO weights, an RF-DETR .pth has no class names embedded. This is
# the 17-brand order used when the COCO dataset was built (train_colab_rfdetr.ipynb,
# BRAND_ORDER); the model emits a numeric class_id that indexes into this list
# (offset by Settings.rfdetr_class_offset). Keep in sync with the training recipe.
RFDETR_CLASS_NAMES: list[str] = [
    "acs_group", "aon", "atm", "bartercard", "cch", "chadlaw", "ellgren",
    "em_workwear", "fairway", "floor_tonic", "klg", "mcp", "mna_cladding",
    "mna_support_service", "paints_lacquers", "romantica", "top_notch",
]


def rfdetr_class_name(class_id: int, offset: int = 1) -> str:
    """Map an RF-DETR predicted class_id to its raw brand name.

    `offset` is the category_id of the first brand (1 when a placeholder class 0
    exists, as in the training COCO). Out-of-range ids fall back to the numeric
    id so an unexpected class never crashes the pipeline.
    """
    idx = class_id - offset
    if 0 <= idx < len(RFDETR_CLASS_NAMES):
        return RFDETR_CLASS_NAMES[idx]
    return str(class_id)
