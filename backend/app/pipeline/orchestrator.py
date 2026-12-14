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
from app.pipeline import (
    aggregate, brand_metrics, exposure, frames, ingest, pricing, scenes, sharpness, timeline,
    visibility,
)
from app.pipeline.bodyzones import BodyZoneAccumulator
from app.pipeline.structure import finish_structure, tag_preview_graphics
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
            "audience_source": getattr(job, "audience_source", "") or "",
            "currency": getattr(job, "currency", None) or settings.default_currency,
            "kit": getattr(job, "kit", None) or "away",
            "match_info": getattr(job, "match_info", None) or {},
            "team_refs_key": getattr(job, "team_refs_key", None),
        }

    def _update(pct: int, stage: str, detail: str) -> None:
        _write_progress(job_id, pct, stage, detail)
        if progress_cb is not None:
            progress_cb(pct, stage, detail)

    structure = None  # pass 0 thread, stopped if the job fails
    try:
        video_path = storage.local_path(ctx["storage_key"])

        # 2. Ingest / probe.
        _update(P_INGEST, "frames", "Reading video metadata")
        meta = ingest.probe(video_path)

        total = frames.expected_sample_count(meta, settings.sample_fps)

        # Pass 0 (doc 01): shot cuts + static-graphic masks, in a background
        # thread that stays ahead of the analytics loop below. Its model is
        # loaded here, on this thread, before any other model.
        if settings.structure_enabled:
            from app.pipeline.structure import StructurePass

            try:
                structure = StructurePass.create(video_path, meta, settings).start()
            except Exception as exc:  # pass 0 must never fail the job
                log.warning("structure pass disabled: %s", exc)
                structure = None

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
        # leaves the analysis unfiltered rather than breaking the job, and the
        # result says so (teamFilter.enabled=False + error), never silently.
        team_tracker = None
        team_error = None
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
                team_error = f"{type(exc).__name__}: {exc}"
                log.warning("team filter disabled: %s", team_error)

        all_dets = []
        # Tallest person box per sample, as a share of frame height (shot type,
        # design/12). Only filled when the team filter or pose runs.
        person_h: dict[float, float] = {}
        n = 0
        sampler = frames.FrameSampler(video_path, settings.sample_fps,
                                      deinterlace=settings.deinterlace and meta.interlaced,
                                      hole_seconds=settings.pts_hole_seconds,
                                      hole_formats=frozenset(settings.pts_hole_format_set),
                                      reset_seconds=settings.pts_reset_seconds)
        sample_times: list[float] = []
        dropped_dets = []  # team-filtered out, still checked for broadcast graphics
        for t, frame in sampler:
            cut = None
            if structure is not None and structure.cuts_enabled:
                structure.wait_for(t)
                cut = structure.cut_between(sample_times[-1] if sample_times else None, t)
                if cut:
                    detector.reset_tracker()  # no logo identity across a cut
            sample_times.append(t)
            dets = detector.infer(frame, t)
            visibility.annotate(dets)
            sharpness.annotate(dets, frame)
            if team_tracker is not None:
                tracked = team_tracker.process(frame, cut=cut)
                person_h[t] = _tallest(tracked, frame)
                team_tracker.annotate(dets, tracked)
                kept = [d for d in dets if d.on_target_team]
                dropped_dets.extend(d for d in dets if not d.on_target_team)
                dets = kept
            if poser is not None:
                shared = (team_tracker.pose_result(frame, poser.imgsz, poser.conf)
                          if team_tracker is not None else None)
                persons = poser.infer(frame, result=shared)  # no second pose pass
                if team_tracker is None:
                    person_h[t] = _tallest(persons, frame)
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

        # 3b. Real screen time per sample (PTS gaps), then broadcast context:
        #     static scorebug / watermark detections are reported apart from
        #     kit exposure (doc 01 §4.3).
        duration = round(sampler.end_time or meta.duration_seconds, 3)
        dts, long_holds = frames.sample_durations(
            sample_times, sampler.end_time, settings.sample_fps, sampler.holes,
            max_hold=settings.sample_max_hold_seconds)
        frames.assign_sample_durations(all_dets + dropped_dets, sample_times, dts)
        cuts, n_graphic, structure_summary = finish_structure(
            structure, all_dets + dropped_dets, duration)
        graphic_dets = [d for d in all_dets + dropped_dets if d.context == "graphic"]
        live_dets = [d for d in all_dets if d.context == "live"]
        body.remove([d for d in all_dets if d.context == "graphic"])

        # 4. Exposure aggregation (Tier 2).
        _update(P_EXPOSURE, "exposure", "Quality-weighted segments")
        logos = exposure.aggregate_logos(live_dets, settings.sample_fps, cuts=cuts)

        # 4b. Per-detection "exposure facts" — the raw Tier-1 factor components
        #     per (brand, zone). Persisted separately so the location breakdown's
        #     AI-percentage can be recomputed under any subset of enabled factors
        #     without re-running detection. Every team-kept live detection is kept:
        #     locations go by brand (design/05 Z1); zone may be None when pose
        #     found no body, and is only used to split a brand sold at 2+ places.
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
                "durSec": round(d.dt, 3),
                # Box geometry as shares of the frame (design/12): centre and area.
                "cx": round(d.cx / max(1, d.frame_w), 4),
                "cy": round(d.cy / max(1, d.frame_h), 4),
                # short side of the box / frame height: "clearly visible" (design/12, 18)
                "side": round(min(d.xyxy[2] - d.xyxy[0], d.xyxy[3] - d.xyxy[1]) / max(1, d.frame_h), 4),
                "area": round(d.area / max(1.0, d.frame_w * d.frame_h), 6),
                "sharp": None if d.f_sharp is None else round(d.f_sharp, 1),
            }
            for d in live_dets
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
        #    timeline, so bars match the boxes exactly. Otherwise the timeline
        #    uses the 2fps live detections: logos on broadcast graphics are not
        #    kit exposure and must not show as bars (doc 03 T9).
        preview_key = None
        timeline_dets = live_dets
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
                preview_covers_all = duration <= preview_secs + 1.0
                if preview_covers_all:
                    tag_preview_graphics(structure, preview_dets, meta.fps)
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
            video_duration_seconds=duration,
            audience_size=ctx["audience_size"],
            placement_type=ctx["placement_type"],
            cpm_base=ctx["cpm_base"],
            audience_source=ctx["audience_source"],
            currency=ctx["currency"],
            logos=logos,
            body_zones=body.result(),
            detection_timeline=timeline.build_detection_timeline(timeline_dets, timeline_fps),
            frames_analyzed=n,
        )
        result["matchInfo"] = ctx["match_info"]  # design/17: places the match in a season
        result["previewAvailable"] = preview_key is not None
        result["bodysegAvailable"] = bodyseg_key is not None
        result["bodysegGroups"] = bodyseg_groups
        result["teamdetAvailable"] = teamdet_key is not None
        result["teamdetStats"] = teamdet_stats
        result["sampling"] = {
            "sampleFps": settings.sample_fps,
            "effectiveFps": round(n / duration, 3) if duration else None,
            "sourceFps": meta.fps,
            "interlaced": meta.interlaced,
            "holeSeconds": round(sum(b - a for a, b in sampler.holes), 2),
            "longHolds": len(long_holds),
            "longHoldSecondsNotCredited": round(sum(x for _, x in long_holds), 2),
        }
        if structure_summary is not None:
            result["structure"] = {**structure_summary, "graphicDetections": n_graphic,
                                   "cutTimes": [round(c, 3) for c in cuts]}
        # Design/12: ExposureEngine-style brand metrics and scene clips.
        result["brandAnalytics"] = brand_metrics.brand_analytics(
            live_dets, duration, settings.sample_fps, cuts=cuts)
        result["scenes"] = scenes.build_scenes(
            live_dets, duration, cuts, person_h, settings.sample_fps)
        result["broadcastGraphics"] = exposure.graphics_summary(graphic_dets)
        result["screenSummary"] = exposure.screen_summary(live_dets, settings.sample_fps)
        result["detector"] = detector.provenance()
        if team_tracker is not None:
            from app.pipeline.teamid.tracker import team_summary

            result["teamFilter"] = team_summary(all_dets, dropped_dets)
            log.info("team filter: %s", result["teamFilter"]["byState"])
        elif settings.team_filter_enabled:  # asked for but failed: say so in the report
            result["teamFilter"] = {"enabled": False, "kept": len(all_dets), "dropped": 0,
                                    "dropRate": 0.0, "error": team_error}
        from app.pipeline import health  # design/09: label-free health card + run manifest

        result["runManifest"] = health.run_manifest(settings)
        result["health"] = health.health_flags(result, settings)

        with session_scope() as s:
            AnalysisRepository(s).create(
                result, preview_key=preview_key, bodyseg_key=bodyseg_key,
                teamdet_key=teamdet_key, facts=facts,
            )
            JobRepository(s).mark_done(job_id, analysis_id)
        log.info("job %s done -> analysis %s (%d brands)", job_id, analysis_id, len(logos))

    except Exception as exc:  # report failure to the job so the UI can show it
        log.exception("job %s failed", job_id)
        if structure is not None:
            structure.stop()
        with session_scope() as s:
            JobRepository(s).mark_error(job_id, str(exc))


def _tallest(persons, frame) -> float:
    """Height of the tallest person box as a share of the frame height."""
    h = frame.shape[0] if getattr(frame, "shape", None) is not None else 0
    if not h or not persons:
        return 0.0
    return round(max(p.xyxy[3] - p.xyxy[1] for p in persons) / h, 4)


def _write_progress(job_id: str, pct: int, stage: str, detail: str) -> None:
    with session_scope() as s:
        JobRepository(s).update_progress(job_id, progress=pct, stage=stage, detail=detail)
