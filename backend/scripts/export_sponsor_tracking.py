"""Sponsor-logo tracking workbook for a short verification clip.

The client's brief asks for a two-sheet book — one row per sponsor, then one row
per individual appearance — which is a different shape from the dashboard's
location breakdown (backend/app/api/xlsx_export.py). This builds that shape from
a finished analysis, so no detection is re-run.

    python backend/scripts/export_sponsor_tracking.py --analysis <ID> -o out.xlsx
    python backend/scripts/export_sponsor_tracking.py --latest -o out.xlsx

VQS note: `visibility` in this pipeline is size x position x confidence, each in
0..1, so a shirt logo filmed from the stand lands around 0.01-0.10. The raw value
is kept (VQS raw) and a 0-100 rescaling is shown beside it, because a bare
"0.03" reads as a failure to anyone who has not seen the formula.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

HEADER_FILL = PatternFill("solid", fgColor="1F2937")
HEADER_FONT = Font(bold=True, color="FFFFFF")
TITLE_FONT = Font(bold=True, size=14)
BOLD = Font(bold=True)

# VQS raw values are small by construction; this is the display scale only.
VQS_DISPLAY_SCALE = 100.0


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--analysis", help="analysis id to export")
    g.add_argument("--latest", action="store_true", help="export the newest analysis")
    p.add_argument("-o", "--out", type=Path, required=True, help="output .xlsx path")
    p.add_argument("--note", default="", help="free-text note for the cover block")
    return p.parse_args(argv)


def load_analysis(analysis_id: str | None, latest: bool):
    from app.db.base import init_db, session_scope
    from app.db.models import Analysis

    init_db()
    with session_scope() as session:
        if latest:
            a = session.query(Analysis).order_by(Analysis.analyzed_at.desc()).first()
        else:
            a = session.query(Analysis).filter(Analysis.id == analysis_id).first()
        if a is None:
            raise SystemExit(f"no analysis found ({analysis_id or 'latest'})")
        return a.result_json


def mmss(t: float) -> str:
    m, s = divmod(float(t), 60)
    return f"{int(m):02d}:{s:05.2f}"


def _header(ws, row: int, headers: list[str]) -> None:
    for c, h in enumerate(headers, start=1):
        cell = ws.cell(row=row, column=c, value=h)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.freeze_panes = ws.cell(row=row + 1, column=1)


def _autosize(ws, widths: list[int]) -> None:
    for i, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(i)].width = w


def _cover(ws, result: dict, note: str) -> int:
    ws["A1"] = "Sponsor Logo Tracking — Summary"
    ws["A1"].font = TITLE_FONT
    duration = float(result.get("videoDurationSeconds") or 0.0)
    meta = [
        ("Event", result.get("eventName", "")),
        ("Video", result.get("videoName", "")),
        ("Clip duration (s)", round(duration, 2)),
        ("Frames analysed", (result.get("metadata") or {}).get("framesAnalyzed", "")),
        ("Analysed at (UTC)", result.get("analyzedAt", "")),
    ]
    if note:
        meta.append(("Note", note))
    r = 2
    for k, v in meta:
        ws.cell(row=r, column=1, value=k).font = BOLD
        ws.cell(row=r, column=2, value=v)
        r += 1
    return r + 1


def _weighted_vqs(segments: list[dict]) -> float:
    """Duration-weighted mean of the segments' VQS."""
    num = den = 0.0
    for seg in segments:
        dur = max(0.0, float(seg["endTime"]) - float(seg["startTime"]))
        num += float(seg.get("avgVisibility") or 0.0) * dur
        den += dur
    return num / den if den else 0.0


# Two instances of the same brand closer than this are one on-screen appearance.
MERGE_GAP_S = 0.15


def _on_screen(segments: list[dict]) -> list[tuple[float, float]]:
    """Wall-clock intervals in which at least one instance of the brand is
    visible. Several players wear the same sponsor, so per-instance segments
    overlap; summing them counts the same second once per player."""
    spans = sorted((float(s["startTime"]), float(s["endTime"])) for s in segments)
    merged: list[list[float]] = []
    for a, b in spans:
        if merged and a <= merged[-1][1] + MERGE_GAP_S:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged]


def build_workbook(result: dict, note: str = "") -> Workbook:
    duration = float(result.get("videoDurationSeconds") or 0.0)
    logos = result.get("logos") or []

    wb = Workbook()

    # ── Sheet 1: Summary — one row per sponsor ────────────────────────────
    ws = wb.active
    ws.title = "Summary"
    head = _cover(ws, result, note)
    headers = [
        "Sponsor logo", "Appearances (count)", "Total on-screen time (s)",
        "Avg duration per appearance (s)", "Longest appearance (s)",
        "% of clip visible", "VQS (0-100)", "VQS raw", "Peak VQS raw",
        "Quality exposure (s)", "Avg detection confidence",
        "Avg logo size (% of frame)", "First seen", "Last seen",
        "Logo instances tracked", "Logo-seconds (all instances summed)",
    ]
    _header(ws, head, headers)

    r = head + 1
    for logo in logos:
        segs = logo.get("segments") or []
        logo_seconds = float(logo.get("totalExposureSeconds") or 0.0)
        spans = _on_screen(segs)
        total = sum(b - a for a, b in spans)
        # Recomputed from the segments rather than read off avgVisibilityScore:
        # that field is rounded to 2 dp upstream, which flattens a real 0.0043 to
        # 0.00. Weighted by duration so a long appearance counts for more than a
        # half-second glimpse.
        avg_vis = _weighted_vqs(segs)
        ws.cell(row=r, column=1, value=logo.get("name", ""))
        ws.cell(row=r, column=2, value=len(spans))
        ws.cell(row=r, column=3, value=round(total, 2))
        ws.cell(row=r, column=4, value=round(total / len(spans), 2) if spans else None)
        ws.cell(row=r, column=5, value=round(max((b - a for a, b in spans), default=0.0), 2))
        ws.cell(row=r, column=6,
                value=round(100.0 * total / duration, 1) if duration else None)
        ws.cell(row=r, column=7, value=round(avg_vis * VQS_DISPLAY_SCALE, 1))
        ws.cell(row=r, column=8, value=round(avg_vis, 4))
        ws.cell(row=r, column=9, value=logo.get("peakVisibilityScore"))
        ws.cell(row=r, column=10, value=logo.get("qualityExposureSeconds"))
        ws.cell(row=r, column=11, value=logo.get("avgConfidence"))
        ws.cell(row=r, column=12, value=logo.get("avgScreenAreaPct"))
        if segs:
            ws.cell(row=r, column=13, value=mmss(segs[0]["startTime"]))
            ws.cell(row=r, column=14, value=mmss(max(s["endTime"] for s in segs)))
        ws.cell(row=r, column=15, value=logo.get("segmentCount", len(segs)))
        ws.cell(row=r, column=16, value=round(logo_seconds, 2))
        r += 1

    ws.cell(row=r, column=1, value="Total / mean").font = BOLD
    if logos:
        # On-screen time is per brand and cannot be added across brands (two
        # sponsors on one shirt share the same seconds), so only counts total.
        ws.cell(row=r, column=10, value=result.get("totalQualityExposureSeconds")).font = BOLD
        ws.cell(row=r, column=15,
                value=sum(l.get("segmentCount", 0) for l in logos)).font = BOLD
        ws.cell(row=r, column=16, value=round(
            sum(float(l.get("totalExposureSeconds") or 0) for l in logos), 2)).font = BOLD
    _autosize(ws, [26, 13, 13, 16, 14, 12, 11, 10, 11, 14, 13, 14, 11, 11, 12, 16])

    # Method block, below the table — the numbers mean nothing without it.
    r += 2
    ws.cell(row=r, column=1, value="How these numbers are produced").font = BOLD
    for line in (
        "VQS raw = size x position x confidence, per detected frame, each factor in 0..1.",
        "  size     = sqrt(box area / frame area)  — a logo filling 1% of frame scores 0.10.",
        "  position = exp(-d^2/(0.3*W)^2) from frame centre — centre 1.0, corner ~0.1.",
        "  confidence = the detector's own score for that box.",
        "VQS (0-100) is VQS raw x 100, for readability only; it is not a percentage of anything.",
        "Appearance = a stretch of wall-clock time in which the brand is visible on at "
        "least one player; on-screen time and % of clip use these, so they never exceed "
        "the clip length.",
        "Logo instance = consecutive detections of one tracked logo on one player (a gap > "
        "~2 sample intervals starts a new one). Detailed Tracking lists every instance.",
        "Logo-seconds = instance durations summed: three players showing KLG for 10 s "
        "give 10 s on screen but 30 logo-seconds.",
        "Quality exposure (s) = sum over appearances of mean VQS x duration weight x duration.",
    ):
        r += 1
        ws.cell(row=r, column=1, value=line)

    # ── Sheet 2: Detailed Tracking — one row per appearance ───────────────
    ws2 = wb.create_sheet("Detailed Tracking")
    ws2["A1"] = "Sponsor Logo Tracking — every appearance"
    ws2["A1"].font = TITLE_FONT
    headers2 = [
        "#", "Sponsor logo", "Start (mm:ss)", "End (mm:ss)", "Start (s)", "End (s)",
        "Duration (s)", "VQS (0-100)", "VQS raw", "Peak VQS raw",
        "Detection confidence", "Logo size (% of frame)", "Screen position",
        "Centre X (% width)", "Centre Y (% height)", "Frames detected",
    ]
    _header(ws2, 3, headers2)

    rows = []
    for logo in logos:
        for seg in logo.get("segments") or []:
            rows.append((logo.get("name", ""), seg))
    rows.sort(key=lambda x: x[1]["startTime"])

    r = 4
    for i, (name, seg) in enumerate(rows, start=1):
        vis = float(seg.get("avgVisibility") or 0.0)
        dur = float(seg["endTime"]) - float(seg["startTime"])
        vals = [
            i, name, mmss(seg["startTime"]), mmss(seg["endTime"]),
            round(float(seg["startTime"]), 2), round(float(seg["endTime"]), 2),
            round(dur, 2), round(vis * VQS_DISPLAY_SCALE, 1), vis,
            seg.get("peakVisibility"), seg.get("avgConfidence"),
            seg.get("avgScreenAreaPct"), seg.get("screenPosition"),
            seg.get("avgCenterXPct"), seg.get("avgCenterYPct"), seg.get("frameHits"),
        ]
        for c, v in enumerate(vals, start=1):
            ws2.cell(row=r, column=c, value=v)
        r += 1

    _autosize(ws2, [5, 26, 12, 12, 10, 10, 11, 11, 10, 11, 13, 14, 15, 13, 13, 11])
    return wb


def main(argv=None) -> int:
    args = parse_args(argv)
    result = load_analysis(args.analysis, args.latest)
    wb = build_workbook(result, args.note)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(args.out)
    n_logos = len(result.get("logos") or [])
    n_segs = sum(len(l.get("segments") or []) for l in result.get("logos") or [])
    print(f"wrote {args.out}  ({n_logos} sponsors, {n_segs} logo instances)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
