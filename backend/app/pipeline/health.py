"""Analysis health card and run manifest (design/09 W8, W9, W12).

Label-free checks computed from the finished result, so every report says when
it should not be trusted as-is: silent failures that have happened before
(no detection at all, the team filter failing, a floor dropping most of what
the detector saw) and decisions resting on policy rather than evidence. The
manifest records the settings and code version that produced the numbers.
Thresholds are Settings fields (health_*).
"""
from __future__ import annotations

import subprocess

from app.config import REPO_ROOT, Settings

_VERSION: str | None = None


def code_version(s: Settings) -> str:
    """Settings.code_version if set, else `git describe --always --dirty` of the
    source repo (cached after the first success; "unknown" when git is missing)."""
    global _VERSION
    if s.code_version:
        return s.code_version
    if _VERSION is None:
        try:
            out = subprocess.run(["git", "-C", str(REPO_ROOT), "describe", "--always", "--dirty"],
                                 capture_output=True, text=True, timeout=5)
            _VERSION = out.stdout.strip() or None
        except Exception:  # pragma: no cover - no git / not a checkout
            _VERSION = None
    return _VERSION or "unknown"


def run_manifest(s: Settings) -> dict:
    """The main settings that change the numbers, plus the code version."""
    return {
        "codeVersion": code_version(s),
        "sampleFps": s.sample_fps,
        "visibilityFloor": s.visibility_floor,
        "segmentGapSeconds": s.segment_gap_seconds,
        "detectorConf": s.rfdetr_conf,
        "brandVote": s.rfdetr_brand_vote,
        "structureEnabled": s.structure_enabled,
        "teamFilterEnabled": s.team_filter_enabled,
        "teamKeepUnknown": s.team_keep_unknown,
        "teamKeepUnassigned": s.team_keep_unassigned,
    }


def _flag(code: str, level: str, message: str) -> dict:
    return {"code": code, "level": level, "message": message}


def health_flags(result: dict, s: Settings) -> list[dict]:
    """[{code, level: "red"|"amber"|"info", message}] for a finished analysis result."""
    flags: list[dict] = []
    logos = result.get("logos") or []
    screen = (result.get("screenSummary") or {}).get("total", 0.0) or 0.0
    exposure = sum(lg.get("totalExposureSeconds", 0.0) for lg in logos)
    if not logos and screen == 0:
        flags.append(_flag("no_detections", "red",
                           "No sponsor logo kept in the whole video. Check the model, environment and team "
                           "filter before using this report."))
    tf = result.get("teamFilter") or {}
    if tf and not tf.get("enabled"):
        flags.append(_flag("team_filter_failed", "red",
                           f"Target-team filter did not run ({tf.get('error') or 'unknown error'}): every "
                           "detection is counted."))
    elif tf:
        by = tf.get("byState") or {}
        seen = sum(v.get("kept", 0) + v.get("dropped", 0) for v in by.values())
        other = by.get("other", {}).get("dropped", 0)   # drops on team evidence, not on policy
        if seen and other / seen >= s.health_team_drop_rate:
            flags.append(_flag("team_filter_drops_most", "amber",
                               f"Team filter dropped {other / seen:.0%} of detections as the other team; check "
                               "that it picked the right team (design/04)."))
        policy = sum(by.get(k, {}).get("kept", 0) + by.get(k, {}).get("dropped", 0) for k in ("unknown", "unassigned"))
        if seen and policy / seen >= s.health_policy_share:
            flags.append(_flag("team_decided_by_policy", "amber",
                               f"{policy / seen:.0%} of team-filter decisions rest on the keep/drop policy, not "
                               "on team evidence (design/04 §8.3)."))
    if screen > 0 and exposure / screen < s.health_floor_kept_share:
        flags.append(_flag("floor_drops_most", "amber",
                           f"Exposure seconds are {exposure / screen:.0%} of Screen seconds: the visibility "
                           "floor removed most of what the detector saw (design/06-07)."))
    structure = result.get("structure") or {}
    if structure.get("error"):
        flags.append(_flag("structure_error", "amber",
                           f"Shot cuts / graphic mask incomplete: {structure['error']}"))
    detector = result.get("detector") or {}
    if not detector.get("sha256"):
        flags.append(_flag("detector_unverified", "amber", "Detector checkpoint hash missing: model not traceable."))
    if not (result.get("metadata") or {}).get("audienceSize"):
        flags.append(_flag("no_audience", "info", "Audience is 0, so every EMV value is 0."))
    return flags
