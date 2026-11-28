"""Doc 02 W9: detector configuration hygiene and analysis provenance."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.config import (
    BRAND_ALIASES,
    BRAND_DISPLAY,
    Settings,
    display_name,
    normalize_class,
)


def test_aliases_collapse_to_one_brand_key():
    assert normalize_class("romantica_home") == "romantica"
    assert normalize_class("romatica") == "romantica"
    assert normalize_class("acs_group") == "asc_group"
    assert normalize_class("ASC_GROUP_away") == "asc_group"
    # the model's own spelling and the old seed spelling show the same name
    assert display_name("romantica_home") == display_name("romatica") == "Romantica"
    # every alias target is a key the rest of the code knows
    assert all(v in BRAND_DISPLAY for v in BRAND_ALIASES.values())


def test_brand_label_normalises_seeded_misspelling():
    from app.api.routes_analyses import _brand_label

    assert _brand_label("romatica") == "Romantica"
    assert _brand_label("floor_tonic") == "Floor Tonic"
    assert _brand_label(None) == ""


def test_seed_canonicalises_old_aliases_in_all_rows_but_keeps_user_values():
    from app.db import base
    from app.db.models import LocationConfig, VideoLocationOverride

    base.init_db()
    with base.SessionLocal() as s:
        before = s.get(LocationConfig, "sleeve-2").brand_key
        s.get(LocationConfig, "chest-opp-badge").brand_key = "romatica"
        s.get(LocationConfig, "sleeve-2").brand_key = "klg"  # a user edit
        s.add(LocationConfig(id="user-made", name="User", order_index=99, anchor_id="chest-l",
                             brand_key="acs_group", human_percentage=0.0))
        s.add(VideoLocationOverride(analysis_id="a1", location_id="chest-opp-badge",
                                    brand_key="romatica"))
        s.commit()
    try:
        base._seed_defaults()
        base._seed_defaults()  # idempotent
        with base.SessionLocal() as s:
            assert s.get(LocationConfig, "chest-opp-badge").brand_key == "romantica"
            assert s.get(LocationConfig, "user-made").brand_key == "asc_group"
            assert s.get(LocationConfig, "sleeve-2").brand_key == "klg"
            ov = s.query(VideoLocationOverride).filter_by(analysis_id="a1").one()
            assert ov.brand_key == "romantica"
    finally:
        with base.SessionLocal() as s:
            s.get(LocationConfig, "sleeve-2").brand_key = before
            s.delete(s.get(LocationConfig, "user-made"))
            s.query(VideoLocationOverride).filter_by(analysis_id="a1").delete()
            s.commit()


def test_repository_writes_canonical_brand_keys():
    from app.db.repository import _brand_key

    assert _brand_key("romatica") == "romantica"
    assert _brand_key("klg") == "klg"
    assert _brand_key("") is None and _brand_key(None) is None


def test_legacy_class_list_is_refused_when_run_has_names(monkeypatch):
    import app.config as config
    from app.models_zoo import registry

    settings = Settings(_env_file=None, rfdetr_class_names_source="config")
    monkeypatch.setattr(registry, "get_settings", lambda: settings)
    monkeypatch.setattr(config, "rfdetr_checkpoint_meta",
                        lambda p: {"source": "training_config.json", "class_names": ["a", "b"]})
    registry.get_rfdetr_logo_model.cache_clear()
    try:
        with pytest.raises(ValueError, match="mislabel"):
            registry.get_rfdetr_logo_model()
    finally:
        registry.get_rfdetr_logo_model.cache_clear()


def test_production_defaults(monkeypatch):
    for var in ("LOGO_BACKEND", "RFDETR_VARIANT", "RFDETR_CONF"):
        monkeypatch.delenv(var, raising=False)
    s = Settings(_env_file=None)
    assert s.logo_backend == "rfdetr"
    assert s.rfdetr_variant == "auto"
    assert s.rfdetr_conf == pytest.approx(0.20)
    assert s.resolved_rfdetr_model_path().endswith(
        "runs/rfdetr_matchsplit_r896/checkpoint_best_ema.pth")


def test_yolo_loader_refuses_rfdetr():
    from app.models_zoo.detectors import load_logo_backend

    with pytest.raises(ValueError):
        load_logo_backend(SimpleNamespace(logo_backend="rfdetr"), "cpu")


def test_checkpoint_sha256_is_cached_and_tracks_changes(tmp_path):
    from app.models_zoo import registry

    p = tmp_path / "w.pth"
    p.write_bytes(b"abc")
    first = registry.checkpoint_sha256(str(p))
    assert first == "ba7816bf8f01cfea"  # sha256("abc")
    assert registry.checkpoint_sha256(str(p)) == first
    p.write_bytes(b"abcd")
    assert registry.checkpoint_sha256(str(p)) != first
    assert registry.checkpoint_sha256(str(tmp_path / "missing.pth")) is None


def test_provenance_reports_what_was_loaded(monkeypatch):
    from app.pipeline import detect_track

    # settings say auto/0; the loader stamped what it actually used
    monkeypatch.delenv("RFDETR_BRAND_VOTE", raising=False)
    settings = Settings(_env_file=None, logo_backend="rfdetr", rfdetr_conf=0.2,
                        rfdetr_variant="auto", rfdetr_resolution=0)
    det = detect_track.LogoDetector.__new__(detect_track.LogoDetector)
    det.settings = settings
    det.backend = SimpleNamespace(
        class_names=["Auto-Label-White", "aon_home"],
        model=SimpleNamespace(logolens_variant="small", logolens_resolution=896))
    monkeypatch.setattr(detect_track.registry, "checkpoint_sha256", lambda p: "deadbeef")
    prov = det.provenance()
    assert prov["backend"] == "rfdetr"
    assert prov["checkpoint"] == "runs/rfdetr_matchsplit_r896/checkpoint_best_ema.pth"
    assert not prov["checkpoint"].startswith("/")  # no absolute user path
    assert prov["sha256"] == "deadbeef"
    assert prov["confThreshold"] == 0.2
    assert prov["classNames"] == ["Auto-Label-White", "aon_home"]
    assert prov["variant"] == "small" and prov["resolution"] == 896
    assert prov["brandVote"] is False


def test_provenance_never_raises(monkeypatch):
    from app.pipeline import detect_track

    det = detect_track.LogoDetector.__new__(detect_track.LogoDetector)
    det.settings = Settings(_env_file=None, logo_backend="rfdetr")
    det.backend = SimpleNamespace()

    def boom(p):
        raise OSError("disk gone")
    monkeypatch.setattr(detect_track.registry, "checkpoint_sha256", boom)
    prov = det.provenance()
    assert prov["backend"] == "rfdetr" and "disk gone" in prov["error"]


def test_short_model_path_outside_models_dir_keeps_run_folder(tmp_path):
    from app.config import short_model_path

    assert short_model_path(str(tmp_path / "myrun" / "best.pt")) == "myrun/best.pt"


def test_tracker_keeps_raw_brand_unless_vote_is_on():
    from app.pipeline.detect_track import _IoUTracker

    box = (100.0, 100.0, 140.0, 120.0)
    # the same box seen as klg twice, then as aon (a neighbouring logo linked at 2 fps)
    for vote, last in ((False, 2), (True, 1)):
        tr = _IoUTracker(vote=vote)
        ids = [tr.update([(box, c)])[0] for c in (1, 1, 2)]
        assert ids[0][0] == ids[1][0] == ids[2][0]  # one track either way
        assert ids[2][1] == last
    assert _IoUTracker().vote is False


def test_backend_tracker_follows_brand_vote_setting(monkeypatch):
    from app.pipeline import detect_track

    monkeypatch.delenv("RFDETR_BRAND_VOTE", raising=False)
    assert Settings(_env_file=None).rfdetr_brand_vote is False
    be = detect_track._RFDETRBackend.__new__(detect_track._RFDETRBackend)
    for on in (False, True):
        be.settings = Settings(_env_file=None, rfdetr_brand_vote=on)
        be.reset_tracker()
        assert be._tracker.vote is on
