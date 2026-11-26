"""Shared data locations for the training scripts.

Datasets and training runs are data, not source: they live in the data root
outside git (default: sibling folder `bradford_bulls_data/`, override with
LOGOLENS_DATA_DIR), the same root the backend reads from.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(
    os.environ.get("LOGOLENS_DATA_DIR") or (REPO_ROOT.parent / "bradford_bulls_data")
).expanduser()
DATASET_DIR = DATA_ROOT / "datasets" / "logo_detection"     # YOLO data.yaml + images/labels
RAW_COCO_DIR = DATA_ROOT / "datasets" / "logo-dataset"       # Roboflow COCO export
RUNS_DIR = DATA_ROOT / "models" / "logo_detection_runs"      # ultralytics project dir
