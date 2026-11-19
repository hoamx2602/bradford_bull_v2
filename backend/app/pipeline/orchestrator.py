"""Pipeline orchestrator — runs all stages for one job and persists the result.

Emits coarse `stage`/`progress` updates that map onto the four steps the
processing screen shows: Frame extraction -> YOLO26 logo detection (incl. pose
/ body zones) -> Computing exposure -> Calculating media value.

This is the single entry point both the in-process worker and any future Celery
task call, so the queue choice never leaks into the analysis logic.
"""
from __future__ import annotations

import logging
from collections.abc import Callable

from app.db.base import session_scope
from app.db.repository import AnalysisRepository, JobRepository
from app.config import get_settings
from app.pipeline import aggregate, exposure, frames, ingest, pricing, timeline, visibility
from app.pipeline.bodyzones import BodyZoneAccumulator
from app.storage import get_storage

log = logging.getLogger("app.pipeline")

# Progress budget per stage (must sum to ~100). Detection dominates wall-clock.
P_INGEST = 5
P_TEAM = 8            # kit-reference bootstrap (team filter)
P_DETECT_START = 10
P_DETECT_END = 80
P_EXPOSURE = 92
P_PRICING = 98

# (percent, stage, detail) — mirrors each DB progress write to the caller.
ProgressCb = Callable[[int, str, str], None]


def run_analysis(job_id: str, progress_cb: ProgressCb | None = None) -> None:
    """Run every stage for `job_id`. `progress_cb(pct, stage, detail)` mirrors the
    DB progress updates to a caller that has no HTTP polling loop (the CLI
    runner); the web flow leaves it None and reads progress off the job row."""
    settings = get_settings()
    storage = get_storage()

    # 1. Load job + locate the uploaded file.
    with session_scope() as s:
        job = JobRepository(s).get(job_id)
        if job is None:
            log.error("run_analysis: job %s not found", job_id)
            return
        ctx = {
            "event_name": job.event_name,
            "video_name": job.video_name,
            "storage_key": job.storage_key,
            "audience_size": job.audience_size,
            "placement_type": job.placement_type,
            "cpm_base": job.cpm_base,
            "kit": getattr(job, "kit", None) or "away",
            "team_refs_key": getattr(job, "team_refs_key", None),
        }

    def _update(pct: int, stage: str, detail: str) -> None:
        _write_progress(job_id, pct, stage, detail)
        if progress_cb is not None:
            progress_cb(pct, stage, detail)

    try:
        video_path = storage.local_path(ctx["storage_key"])

        # 2. Ingest / probe.
        _update(P_INGEST, "frames", "Reading video metadata")
        meta = ingest.probe(video_path)

        total = frames.expected_sample_count(meta, settings.sample_fps)

        # 3. Detection + pose over sampled frames (single decode pass).
        from app.pipeline.detect_track import LogoDetector
        from app.pipeline.pose import PoseEstimator

        detector = LogoDetector()
        poser = PoseEstimator() if settings.enable_pose else None
        body = BodyZoneAccumulator()

        # Target-team filter — part of the standard upload flow. Refs priority:
        # explicit refs file > auto-bootstrap from this very video (cluster
        # jerseys, pick the target cluster for the kit chosen at upload).
        # Labels use live vote state, so very early frames of a track may pass
        # before the vote stabilises (team_keep_unknown policy). Any failure
        # logs + leaves the analysis unfiltered rather than breaking the job.
        team_tracker = None
        team_refs = None  # kept for the team-detection video's fresh pass
        if settings.team_filter_enabled:
            try:
                from app.pipeline.teamid.tracker import TeamTracker

                refs = None
                if ctx["team_refs_key"]:
                    # Teams picked manually for this upload (inline team step) —
                    # highest priority, overrides global file and auto guess.
                    import pickle as _pickle

                    _update(P_TEAM, "team", "Using manually selected teams")
                    with storage.local_path(ctx["team_refs_key"]).open("rb") as _f:
                        refs = _pickle.load(_f)
                elif settings.team_auto_refs:
                    _update(P_TEAM, "team",
                            f"Identifying target-team kit ({ctx['kit']})")
                    from app.pipeline.teamid.bootstrap import build_refs_from_video

                    refs = build_refs_from_video(video_path, ctx["kit"])
                    if refs is None:
                        raise RuntimeError("kit reference bootstrap failed")
                team_refs = refs
                team_tracker = TeamTracker(refs=refs)
            except Exception as exc:
                log.warning("team filter disabled: %s", exc)
        team_kept = team_dropped = 0

        all_dets = []
        n = 0
        for t, frame in frames.iter_sampled_frames(video_path, meta, settings.sample_fps):
            dets = detector.infer(frame, t)
            visibility.annotate(dets)
            if team_tracker is not None:
                tracked = team_tracker.process(frame)
                team_tracker.annotate(dets, tracked)
                kept = [d for d in dets if d.on_target_team]
                team_dropped += len(dets) - len(kept)
                team_kept += len(kept)
                dets = kept
            if poser is not None:
                persons = poser.infer(frame)
                body.add_frame(dets, persons)
            all_dets.extend(dets)

            n += 1
            if n % 10 == 0 or n == total:
                frac = min(1.0, n / max(1, total))
                pct = int(P_DETECT_START + frac * (P_DETECT_END - P_DETECT_START))
                _update(
                    pct, "detect",
                    f"{n}/{total} frames · {len(set(d.brand_key for d in all_dets))} brands",
                )

        # 4. Exposure aggregation (Tier 2).
        _update(P_EXPOSURE, "exposure", "Quality-weighted segments")
        logos = exposure.aggregate_logos(all_dets, settings.sample_fps)

        # 4b. Per-detection "exposure facts" — the raw Tier-1 factor components
        #     per (zone, brand). Persisted separately so the location breakdown's
        #     AI-percentage can be recomputed under any subset of enabled factors
        #     without re-running detection. Only zone-attributed (and team-kept,
        #     since all_dets is already filtered) detections are kept.
        sample_dt = 1.0 / max(0.1, settings.sample_fps)
        facts = [
            {
                "t": round(d.t, 3),
                "zone": d.body_zone,
                "brandKey": d.brand_key,
                "brandName": d.brand_name,
                "size": round(d.f_size, 4),
                "pos": round(d.f_pos, 4),
                "clarity": round(d.f_clarity, 4),
                "obb": round(d.f_obb, 4),
                "durSec": round(sample_dt, 3),
            }
            for d in all_dets
            if d.body_zone is not None
        ]

        # 5. Pricing (Tier 3).
        _update(P_PRICING, "pricing", "Computing EMV per brand")
        pricing.price_logos(
            logos,
            cpm_base=ctx["cpm_base"],
            audience_size=ctx["audience_size"],
            placement_type=ctx["placement_type"],
        )

        # 6. Render the smooth annotated preview — full-fps detection on every
        #    frame (like the reference notebook). Its detections also drive the
        #    timeline, so bars match the boxes exactly. Falls back to the 2fps
        #    analytics detections for the timeline if the preview is disabled.
        preview_key = None
        timeline_dets = all_dets
        timeline_fps = settings.sample_fps
        if settings.preview_enabled:
            _update(P_PRICING, "preview", "Rendering annotated video")
            from app.pipeline.annotate import render_preview

            preview_tmp = video_path.parent / f"{video_path.stem}_preview.mp4"
            preview_path, preview_dets = render_preview(
                video_path, meta.fps, meta.width, meta.height, detector.detect_boxes,
                preview_tmp, max_width=settings.preview_width,
                max_frames=settings.preview_max_frames, detect_imgsz=settings.preview_imgsz,
                stabilize=settings.preview_stabilize,
                coast=settings.preview_stab_coast,
                min_hits=settings.preview_stab_min_hits,
            )
            if preview_path is not None:
                # Restore the original upload's audio (OpenCV writes video-only).
                from app.pipeline.av import mux_audio

                muxed = mux_audio(
                    preview_path, video_path,
                    preview_path.with_name(f"{preview_path.stem}_audio.mp4"),
                )
                with muxed.open("rb") as fh:
                    preview_key = storage.save(fh, preview_path.name)
                preview_path.unlink(missing_ok=True)
                if muxed != preview_path:
                    muxed.unlink(missing_ok=True)
                # Use the smooth native-fps preview detections for the timeline
                # ONLY when the preview actually spanned the whole video. The
                # preview pass stops at preview_max_frames (~the first minute),
                # so for longer videos its detections would truncate the
                # timeline — there we keep the full-length 2fps analytics
                # detections instead, so the bars cover the entire video (the
                # preview clip itself stays a short annotated sample).
                preview_secs = (
                    settings.preview_max_frames / meta.fps if meta.fps > 0 else 0.0
                )
                preview_covers_all = meta.duration_seconds <= preview_secs + 1.0
                if preview_covers_all:
                    timeline_dets = preview_dets
                    timeline_fps = meta.fps

        # 6b. Body-part segmentation overlay video. Engine selectable: "yolo"
        #     (YOLO11-seg+pose, runs on MPS/GPU, every frame → smooth) or
        #     "densepose" (CUDA/CPU only, pixel-perfect). Optional + graceful.
        bodyseg_key = None
        bodyseg_groups: dict = {}
        if settings.enable_bodyseg:
            from app.models_zoo import registry as _reg

            seg_tmp = video_path.parent / f"{video_path.stem}_bodyseg.mp4"
            seg_path = None
            # DensePose needs detectron2 (CUDA, no MPS) and isn't importable in
            # every env (e.g. the rfdetr env). Rather than silently skip the whole
            # stage, fall back to the pure-torch YOLO-seg engine so a bodyseg
            # video is still produced wherever ultralytics runs.
            engine = settings.bodyseg_engine
            if engine == "densepose" and not _reg.densepose_available():
                log.warning("bodyseg: DensePose not importable in this env — "
                            "falling back to the YOLO-seg engine")
                engine = "yolo"

            if engine == "yolo":
                _update(P_PRICING, "bodyseg", "Body-part segmentation (YOLO-seg)")
                from app.pipeline.bodyseg_yolo import render_bodyseg_yolo_video

                seg_path, bodyseg_groups = render_bodyseg_yolo_video(
                    video_path, _reg.get_seg_model(), _reg.get_pose_model(), _reg.device(),
                    meta.fps, meta.width, meta.height, seg_tmp,
                    max_frames=settings.bodyseg_max_frames, max_width=settings.bodyseg_width,
                    alpha=settings.bodyseg_alpha, imgsz=min(settings.imgsz, 960), conf=0.4,
                )
            else:
                _update(P_PRICING, "bodyseg", "Body-part segmentation (DensePose)")
                from app.pipeline.bodyseg import render_bodyseg_video

                seg_path, bodyseg_groups = render_bodyseg_video(
                    video_path, _reg.get_densepose_predictor(), meta.fps, meta.width,
                    meta.height, seg_tmp, sample_fps=settings.bodyseg_fps,
                    max_frames=settings.bodyseg_max_frames, max_width=settings.bodyseg_width,
                    alpha=settings.bodyseg_alpha,
                )

            if seg_path is not None:
                from app.pipeline.av import mux_audio

                seg_muxed = mux_audio(
                    seg_path, video_path,
                    seg_path.with_name(f"{seg_path.stem}_audio.mp4"),
                )
                with seg_muxed.open("rb") as fh:
                    bodyseg_key = storage.save(fh, seg_path.name)
                seg_path.unlink(missing_ok=True)
                if seg_muxed != seg_path:
                    seg_muxed.unlink(missing_ok=True)

        # 6c. Team-detection overlay video — the team filter's own view
        #     (tracked persons boxed TARGET vs OTHER). Fresh tracker over the
        #     same refs so votes/track-state don't leak from the sampled pass.
        teamdet_key = None
        teamdet_stats: dict = {}
        if settings.teamdet_video_enabled and team_tracker is not None:
            try:
                _update(P_PRICING, "teamdet", "Rendering team-detection video")
                from app.pipeline.av import mux_audio
                from app.pipeline.teamdet_video import render_teamdet_video
                from app.pipeline.teamid.tracker import TeamTracker

                td_tmp = video_path.parent / f"{video_path.stem}_teamdet.mp4"
                td_path, teamdet_stats = render_teamdet_video(
                    video_path, TeamTracker(refs=team_refs), meta.fps,
                    meta.width, meta.height, td_tmp,
                    max_frames=settings.teamdet_max_frames,
                    max_width=settings.teamdet_width,
                )
                if td_path is not None:
                    td_muxed = mux_audio(
                        td_path, video_path,
                        td_path.with_name(f"{td_path.stem}_audio.mp4"),
                    )
                    with td_muxed.open("rb") as fh:
                        teamdet_key = storage.save(fh, td_path.name)
                    td_path.unlink(missing_ok=True)
                    if td_muxed != td_path:
                        td_muxed.unlink(missing_ok=True)
            except Exception as exc:
                log.warning("teamdet video skipped: %s", exc)

        # 7. Assemble + persist.
        analysis_id = AnalysisRepository.new_id()
        result = aggregate.build_analysis_result(
            analysis_id=analysis_id,
            event_name=ctx["event_name"],
            video_name=ctx["video_name"],
            video_duration_seconds=meta.duration_seconds,
            audience_size=ctx["audience_size"],
            placement_type=ctx["placement_type"],
            cpm_base=ctx["cpm_base"],
            logos=logos,
            body_zones=body.result(),
            detection_timeline=timeline.build_detection_timeline(timeline_dets, timeline_fps),
            frames_analyzed=n,
        )
        result["previewAvailable"] = preview_key is not None
        result["bodysegAvailable"] = bodyseg_key is not None
        result["bodysegGroups"] = bodyseg_groups
        result["teamdetAvailable"] = teamdet_key is not None
        result["teamdetStats"] = teamdet_stats
        if team_tracker is not None:
            total_seen = team_kept + team_dropped
            result["teamFilter"] = {
                "enabled": True,
                "kept": team_kept,
                "dropped": team_dropped,
                "dropRate": round(team_dropped / total_seen, 3) if total_seen else 0.0,
            }
            log.info("team filter: kept %d, dropped %d logo detections", team_kept, team_dropped)

        with session_scope() as s:
            AnalysisRepository(s).create(
                result, preview_key=preview_key, bodyseg_key=bodyseg_key,
                teamdet_key=teamdet_key, facts=facts,
            )
            JobRepository(s).mark_done(job_id, analysis_id)
        log.info("job %s done -> analysis %s (%d brands)", job_id, analysis_id, len(logos))

    except Exception as exc:  # report failure to the job so the UI can show it
        log.exception("job %s failed", job_id)
        with session_scope() as s:
            JobRepository(s).mark_error(job_id, str(exc))


def _write_progress(job_id: str, pct: int, stage: str, detail: str) -> None:
    with session_scope() as s:
        JobRepository(s).update_progress(job_id, progress=pct, stage=stage, detail=detail)
