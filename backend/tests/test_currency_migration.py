"""design/08 §8: jobs from before 2026-11-28 get a currency (GBP, user decision) and an empty audience source."""
from __future__ import annotations

import sqlite3

import pytest
from sqlalchemy import create_engine


def test_init_db_adds_currency_and_source_to_a_legacy_jobs_table(tmp_path, monkeypatch):
    from app.db import base

    db = tmp_path / "legacy.db"
    con = sqlite3.connect(db)
    con.execute("""CREATE TABLE jobs (id VARCHAR(32) PRIMARY KEY, status VARCHAR(16), stage VARCHAR(32),
                   progress INTEGER, event_name VARCHAR(255), video_name VARCHAR(512), storage_key VARCHAR(512),
                   audience_size INTEGER, placement_type VARCHAR(64), cpm_base FLOAT)""")
    con.execute("INSERT INTO jobs VALUES ('j1', 'done', 'done', 100, 'e', 'v', 'k', 2400000, 'Highlight Clip', 22.0)")
    con.commit()
    con.close()
    monkeypatch.setattr(base, "engine", create_engine(f"sqlite:///{db}"))
    base.init_db()
    row = sqlite3.connect(db).execute("SELECT currency, audience_source FROM jobs WHERE id = 'j1'").fetchone()
    assert row == ("GBP", "")


def test_settings_default_currency_is_supported():
    from app.config import SUPPORTED_CURRENCIES, Settings

    assert Settings(_env_file=None).default_currency in SUPPORTED_CURRENCIES
    with pytest.raises(AssertionError):
        assert "XYZ" in SUPPORTED_CURRENCIES
