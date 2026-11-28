"""Model loading + device resolution.

Models are heavyweight; load each once and cache. The logo detector is the
pinned RF-DETR checkpoint (LOGO_BACKEND=rfdetr, default) or the legacy YOLO26m;
the pose model is a stock ultralytics checkpoint auto-downloaded on first use.
"""
from __future__ import annotations

import logging
import threading
from functools import lru_cache

from app.config import get_settings, resolve_weights

log = logging.getLogger("app.models")


def resolve_device(requested: str) -> str:
    """Map 'auto' to the best available backend: CUDA > MPS (Apple) > CPU.

    Toggle with the DEVICE env var / setting: auto | cuda | 0 | mps | cpu.
    'cuda' and 'gpu' are aliases for the first CUDA device ('0'), which is
    the form ultralytics expects.
    """
    requested = (str(requested).strip().lower() if requested is not None else "auto") or "auto"
    if requested in ("cuda", "gpu"):
        return "0"
    if requested != "auto":
        return requested
    try:
        import torch

        if torch.cuda.is_available():
            return "0"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:  # pragma: no cover - torch always present with ultralytics
        pass
    return "cpu"


@lru_cache
def get_logo_backend():
    """Load the configured logo detector (YOLO .pt or RF-DETR .pth) once.

    Backend chosen by LOGO_BACKEND; see app.models_zoo.detectors.
    """
    from app.models_zoo.detectors import load_logo_backend

    return load_logo_backend(get_settings(), device())


# RF-DETR variant name -> class. Loaded lazily so the rfdetr package is only
# required when LOGO_BACKEND=rfdetr.
def _rfdetr_class(variant: str):
    import rfdetr

    table = {
        "nano": "RFDETRNano",
        "small": "RFDETRSmall",
        "medium": "RFDETRMedium",
        "base": "RFDETRBase",
        "large": "RFDETRLarge",
        "2xlarge": "RFDETR2XLarge",
    }
    name = table.get(variant.lower())
    if name is None or not hasattr(rfdetr, name):
        raise ValueError(
            f"unknown rfdetr_variant {variant!r}; expected one of {sorted(table)}"
        )
    return getattr(rfdetr, name)


@lru_cache
def get_rfdetr_logo_model():
    """Load the fine-tuned RF-DETR logo detector from its .pth checkpoint.

    Device follows the DEVICE toggle (auto | cuda | 0 | mps | cpu); rfdetr
    >=1.9 runs on Apple MPS. Variant / resolution / class names come from the
    run's training_config.json when the settings leave them on auto (see
    Settings.rfdetr_*). We optimise for inference once (best-effort).
    """
    import os

    from app.config import RFDETR_CLASS_NAMES, rfdetr_checkpoint_meta

    settings = get_settings()
    path = settings.resolved_rfdetr_model_path()
    meta = rfdetr_checkpoint_meta(path)
    source = settings.rfdetr_class_names_source.lower()
    if source == "config" and meta.get("class_names"):
        # The legacy list is in a different order from this run's classes
        # (docs/14: Aon came out as acs_group); refuse rather than mislabel.
        raise ValueError(
            f"RFDETR_CLASS_NAMES_SOURCE=config but {meta['source']} lists the run's "
            "class names; use auto (the legacy list would mislabel brands)")

    variant = settings.rfdetr_variant
    if variant.lower() == "auto":
        variant = meta.get("variant", "large")
    cls = _rfdetr_class(variant)

    kwargs = {"pretrain_weights": path}
    resolution = settings.rfdetr_resolution or meta.get("resolution")
    if resolution:
        kwargs["resolution"] = int(resolution)

    dev = device()
    rf_device = f"cuda:{dev}" if dev.isdigit() else dev  # 'mps' / 'cpu' / 'cuda:N'
    if rf_device == "mps":
        # Let the odd op without an MPS kernel fall back to CPU instead of failing.
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    kwargs["device"] = rf_device

    log.info(
        "loading RF-DETR logo model (%s, res=%s, device=%s): %s",
        variant, kwargs.get("resolution", "default"), rf_device, path,
    )
    model = cls(**kwargs)
    # What was actually loaded, for result.detector (doc 02 W9).
    model.logolens_variant = variant.lower()
    model.logolens_resolution = kwargs.get("resolution")

    if source == "auto" and meta.get("class_names"):
        model.logolens_class_names = meta["class_names"]  # class_id indexes directly
        log.info("RF-DETR class names from %s", meta["source"])
    else:
        off = settings.rfdetr_class_offset
        model.logolens_class_names = ["?"] * off + list(RFDETR_CLASS_NAMES)
    optimize = getattr(model, "optimize_for_inference", None)  # absent in rfdetr 1.11
    if optimize is not None:
        try:
            optimize()
        except Exception as exc:  # pragma: no cover - optional fast path
            log.warning("rfdetr optimize_for_inference skipped: %s", exc)
    return model


def checkpoint_sha256(path: str) -> str | None:
    """First 16 hex chars of the file's SHA-256 (None if missing); cached per
    (path, size, mtime) so a job pays for hashing once per process."""
    import os

    try:
        st = os.stat(path)
    except OSError:
        return None
    return _sha256_cached(str(path), st.st_size, st.st_mtime_ns)


@lru_cache(maxsize=8)
def _sha256_cached(path: str, size: int, mtime_ns: int) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


@lru_cache
def get_pose_model():
    from ultralytics import YOLO

    settings = get_settings()
    log.info("loading pose model: %s", settings.pose_model)
    return YOLO(resolve_weights(settings.pose_model))


def _load_person_model():
    from ultralytics import YOLO

    settings = get_settings()
    log.info("loading person model: %s", settings.team_person_model)
    return YOLO(resolve_weights(settings.team_person_model))


@lru_cache
def get_person_model():
    """Person model for the team filter's TRACKING (`.track`, BoT-SORT state lives on it)."""
    return _load_person_model()


# One ultralytics predictor is not thread-safe: hold this around every call on
# get_person_detector() (a job's bootstrap and the /teamrefs/extract route can overlap).
PERSON_DETECTOR_LOCK = threading.Lock()


@lru_cache
def get_person_detector():
    """A separate instance of the same person model, for plain detection only
    (ref bootstrap, ref building). Never call `.track()` on it.

    ultralytics attaches tracker callbacks to a model object on its first
    `.track()`; from then on every `.predict()` on that object also runs the
    tracker. With one shared instance, the second video in a process ran its
    bootstrap through the previous video's BoT-SORT: a crash when the frame
    size changed (the job then ran with no team filter) and boxes filtered by
    stale tracks when it did not (doc 04 §8)."""
    return _load_person_model()


@lru_cache
def get_seg_model():
    """YOLO11 instance-segmentation model (person silhouettes) for the MPS
    body-seg engine."""
    from ultralytics import YOLO

    settings = get_settings()
    log.info("loading seg model: %s", settings.bodyseg_seg_model)
    return YOLO(resolve_weights(settings.bodyseg_seg_model))


def shot_model_available() -> bool:
    import importlib.util

    return importlib.util.find_spec("transnetv2_pytorch") is not None


@lru_cache
def get_shot_model():
    """TransNetV2 shot-boundary network (MIT, weights ship inside the wheel).

    Runs on CPU (`shot_device`): its BatchNorm3d has no MPS kernel. Load it on
    the job's main thread (`StructurePass.create`), never in a worker thread.
    """
    import os
    import random

    import numpy as np
    import torch

    # The upstream module and constructor change process-wide state: an MPS
    # fallback env var at import; global seeds, deterministic algorithms and the
    # cuDNN flags in __init__. Put every one of them back so other stages are
    # unaffected.
    env_key = "PYTORCH_ENABLE_MPS_FALLBACK"
    env_before = os.environ.get(env_key)
    det_before = (torch.are_deterministic_algorithms_enabled(),
                  torch.is_deterministic_algorithms_warn_only_enabled())
    cudnn_before = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
    rng = (torch.get_rng_state(), np.random.get_state(), random.getstate())
    try:
        from transnetv2_pytorch import TransNetV2

        dev = get_settings().shot_device
        log.info("loading TransNetV2 shot model on %s", dev)
        model = TransNetV2(device=dev)
    finally:
        if env_before is None:
            os.environ.pop(env_key, None)
        else:
            os.environ[env_key] = env_before
        torch.use_deterministic_algorithms(det_before[0], warn_only=det_before[1])
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = cudnn_before
        torch.set_rng_state(rng[0])
        np.random.set_state(rng[1])
        random.setstate(rng[2])
    return model


@lru_cache
def device() -> str:
    d = resolve_device(get_settings().device)
    log.info("inference device: %s", d)
    return d


# ── DensePose (body-part segmentation) ───────────────────────────────────
from pathlib import Path  # noqa: E402

_DENSEPOSE_CONFIGS = Path(__file__).resolve().parent / "densepose_configs"


def densepose_available() -> bool:
    """True if detectron2 + densepose are importable (heavy, often CUDA-only)."""
    try:
        import detectron2  # noqa: F401
        import densepose  # noqa: F401

        return True
    except Exception:
        return False


def _densepose_config_path() -> str:
    s = get_settings()
    if s.bodyseg_config:
        return s.bodyseg_config
    return str(_DENSEPOSE_CONFIGS / "densepose_rcnn_R_50_FPN_s1x.yaml")


@lru_cache
def get_densepose_predictor():
    """Load the DensePose predictor once. detectron2 has no MPS path, so it runs
    on CUDA when present else CPU (slow)."""
    import torch
    from detectron2.config import get_cfg
    from detectron2.engine import DefaultPredictor
    from densepose import add_densepose_config

    s = get_settings()
    cfg = get_cfg()
    add_densepose_config(cfg)
    cfg.merge_from_file(_densepose_config_path())
    cfg.MODEL.WEIGHTS = s.bodyseg_weights
    cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = s.bodyseg_conf
    cfg.MODEL.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("loading DensePose predictor on %s", cfg.MODEL.DEVICE)
    return DefaultPredictor(cfg)
