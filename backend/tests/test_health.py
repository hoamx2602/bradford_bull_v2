"""design/09 §8: label-free health flags and run manifest on a finished analysis result."""
from __future__ import annotations

from app.config import Settings
from app.pipeline import health

S = Settings(_env_file=None)


def _codes(result):
    return {f["code"]: f["level"] for f in health.health_flags(result, S)}


def test_healthy_result_has_no_red_or_amber_flags():
    r = {"logos": [{"totalExposureSeconds": 40.0}], "screenSummary": {"total": 50.0},
         "teamFilter": {"enabled": True, "dropRate": 0.1,
                        "byState": {"target": {"kept": 90, "dropped": 0}, "unknown": {"kept": 0, "dropped": 10}}},
         "structure": {}, "detector": {"sha256": "abc"}, "metadata": {"audienceSize": 1000}}
    assert _codes(r) == {}


def test_silent_failures_and_policy_decisions_are_flagged():
    nothing = {"logos": [], "screenSummary": {"total": 0}, "detector": {}, "metadata": {"audienceSize": 0}}
    assert _codes(nothing) == {"no_detections": "red", "detector_unverified": "amber", "no_audience": "info"}
    failed = {"logos": [{"totalExposureSeconds": 1.0}], "screenSummary": {"total": 10.0},
              "teamFilter": {"enabled": False, "error": "boom"}, "detector": {"sha256": "x"},
              "metadata": {"audienceSize": 5}, "structure": {"error": "timeout"}}
    assert _codes(failed) == {"team_filter_failed": "red", "floor_drops_most": "amber", "structure_error": "amber"}
    policy = {"logos": [{"totalExposureSeconds": 9.0}], "screenSummary": {"total": 10.0},
              "teamFilter": {"enabled": True, "dropRate": 0.7,
                             "byState": {"target": {"kept": 30, "dropped": 0}, "unknown": {"kept": 0, "dropped": 70}}},
              "detector": {"sha256": "x"}, "metadata": {"audienceSize": 5}}
    assert _codes(policy) == {"team_decided_by_policy": "amber"}   # policy drops are not "wrong team"
    other = {**policy, "teamFilter": {"enabled": True, "dropRate": 0.7,
                                      "byState": {"target": {"kept": 30, "dropped": 0}, "other": {"kept": 0, "dropped": 70}}}}
    assert _codes(other) == {"team_filter_drops_most": "amber"}


def test_run_manifest_records_the_settings_that_change_numbers():
    m = health.run_manifest(S)
    assert health.run_manifest(Settings(_env_file=None, code_version="v9"))["codeVersion"] == "v9"
    assert {"codeVersion", "sampleFps", "visibilityFloor", "brandVote", "teamKeepUnknown"} <= set(m)
    assert m["visibilityFloor"] == S.visibility_floor
