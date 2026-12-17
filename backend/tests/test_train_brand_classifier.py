"""training/train_brand_classifier.py: the split and the scores it reports."""
from __future__ import annotations

import importlib.util
import sys

import numpy as np
import pytest
from PIL import Image

from app.config import REPO_ROOT


@pytest.fixture(scope="module")
def tbc():
    folder = str(REPO_ROOT / "training")
    sys.path.insert(0, folder)                      # the script imports its sibling _paths
    try:
        spec = importlib.util.spec_from_file_location("train_brand_classifier",
                                                      REPO_ROOT / "training" / "train_brand_classifier.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        yield mod
    finally:
        sys.path.remove(folder)


def test_frames_of_one_stretch_share_a_block_and_a_fold(tbc):
    a, b = "clip_005_01-13_0000010_t00000417ms_jpg", "clip_005_01-13_0000060_t00002502ms_jpg"
    c = "stratum_4_frame_11878_98m_59-00s_jpg"
    assert tbc.block_of(a) == tbc.block_of(b) != tbc.block_of(c)
    assert tbc.fold_of(a) == tbc.fold_of(b) != tbc.fold_of(c)


def test_letterbox_keeps_the_logo_aspect(tbc):
    wide = Image.new("RGB", (40, 10), (255, 0, 0))
    a = np.asarray(tbc.letterbox(wide, 80))
    assert a.shape == (80, 80, 3)
    assert (a[40] == (255, 0, 0)).all()             # full width
    assert a.reshape(-1, 3).std(axis=0).max() < 1   # padded with the crop's own colour


def test_balanced_score_is_not_dominated_by_the_common_brand(tbc):
    true = np.array([0] * 9 + [1])
    out = tbc.scores(np.zeros(10, int), true, ["common", "rare", "absent"])
    assert out["accuracy"] == 0.9
    assert out["balanced"] == 0.5
    assert "absent" not in out["per_brand"]


def test_paired_interval_is_zero_for_identical_predictions(tbc):
    true = np.array([0, 1, 0, 1])
    assert tbc.paired_ci(true, true, true, ["a", "a", "b", "b"]) == [0.0, 0.0, 0.0]


def test_balance_gives_a_rare_brand_more_than_its_share(tbc):
    w = tbc.balance(np.array([0] * 99 + [1]))
    assert np.isclose(w.sum(), 1.0)
    assert 0.01 < w[-1] < 0.5
