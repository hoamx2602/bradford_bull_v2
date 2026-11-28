"""Notebooks carry production code verbatim (%%module cells); they must match backend/app."""
from __future__ import annotations

import importlib.util

from app.config import REPO_ROOT


def test_notebook_code_matches_production():
    spec = importlib.util.spec_from_file_location("sync_code", REPO_ROOT / "notebooks" / "sync_code.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    stale = mod.sync(REPO_ROOT, check=True)
    assert not stale, "notebook lệch production, chạy `python notebooks/sync_code.py`: " + ", ".join(stale)
