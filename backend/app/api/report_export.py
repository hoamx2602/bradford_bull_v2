"""The Excel report of one match. Each sheet answers a different question, and a
figure appears on one sheet only:

  Summary   which match, what the value was computed from, headline figures
  Brands    how much each brand was seen and what it is worth
  Kit       where on the shirt, with the numbered kit picture
  Timeline  when in the video each brand was on screen
  Clips     the pieces of the video to go and look at
"""
from __future__ import annotations

import io
from collections.abc import Mapping, Sequence

from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.drawing.image import Image as SheetImage
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

_HEAD = PatternFill("solid", fgColor="1F2937")
_WHITE_BOLD = Font(bold=True, color="FFFFFF")
_TITLE = Font(bold=True, size=14)
_BOLD = Font(bold=True)
_NOTE = Font(italic=True, color="6B7280")
_LINE = Border(bottom=Side(style="thin", color="E5E7EB"))
_PCT, _SECS = "0.0%", "#,##0.0"
TIMELINE_BLOCK_SECONDS = 300


def _title(ws, text: str, note: str = "") -> None:
    ws["A1"] = text
    ws["A1"].font = _TITLE
    if note:
        ws["A2"] = note
        ws["A2"].font = _NOTE


def _table(ws, row: int, headers: Sequence[str], rows: Sequence[Sequence], formats: Mapping[int, str] | None = None) -> None:
    for c, text in enumerate(headers, start=1):
        cell = ws.cell(row=row, column=c, value=text)
        cell.fill, cell.font = _HEAD, _WHITE_BOLD
        cell.alignment = Alignment(vertical="center", wrap_text=True)
    for r, values in enumerate(rows, start=row + 1):
        for c, value in enumerate(values, start=1):
            cell = ws.cell(row=r, column=c, value=value)
            cell.border = _LINE
            if formats and c in formats and value is not None:
                cell.number_format = formats[c]


def _widths(ws, widths: Sequence[float]) -> None:
    for i, width in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(i)].width = width


def _clock(t: float) -> str:
    s = int(t)
    hours, rest = divmod(s, 3600)
    return f"{hours}:{rest // 60:02d}:{rest % 60:02d}" if hours else f"{rest // 60:02d}:{rest % 60:02d}"


def _share(value: float | None) -> float | None:
    return None if value is None else value / 100.0


def _summary(ws, result: Mapping, kit_name: str, detections: int | None) -> None:
    md, info = result.get("metadata") or {}, result.get("matchInfo") or {}
    logos = result.get("logos") or []
    top = max(logos, key=lambda x: x.get("qualityExposureSeconds", 0.0), default=None)
    audience = md.get("audienceSize") or None
    currency = md.get("currency") or "GBP"
    _title(ws, result.get("eventName") or "Match report")
    blocks = [
        ("Match", [
            ("Date", info.get("matchDate")), ("Competition", info.get("competition")), ("Opponent", info.get("opponent")),
            ("Venue", info.get("homeAway")), ("Kit", kit_name), ("Video file", result.get("videoName")),
            ("Video length", _clock(result.get("videoDurationSeconds") or 0)), ("Analysed", str(result.get("analyzedAt") or "")[:10]),
        ]),
        ("What the value is computed from", [
            ("Audience", audience), ("Audience source", md.get("audienceSource") or "not recorded"),
            ("CPM", md.get("cpmBase")), ("Currency", currency), ("Placement", md.get("placementType")),
            ("Valuation method", "QI (LogoLens)" if md.get("valuationMethod") == "qi" else "Visibility-weighted"),
            *([(f"100% media value ({currency})", md.get("fullMediaValue") if audience else None),
               ("QI score", f"{md.get('qiPct')}%")] if md.get("qiPct") is not None else []),
        ]),
        ("Headline figures", [
            ("Total detections", detections), ("Unique logos", len(logos)),
            ("Total exposure time (s)", round(sum(x.get("totalExposureSeconds", 0.0) for x in logos), 1)),
            ("Top logo", top["name"] if top else None),
            (f"EMV ({currency})", result.get("totalEmvUsd") if audience else "no audience entered"),
        ]),
    ]
    row = 3
    for heading, pairs in blocks:
        ws.cell(row=row, column=1, value=heading).font = _BOLD
        row += 1
        for label, value in pairs:
            ws.cell(row=row, column=1, value=label)
            cell = ws.cell(row=row, column=2, value=value if value not in (None, "") else "—")
            cell.alignment = Alignment(horizontal="left")
            if isinstance(value, (int, float)):
                cell.number_format = "#,##0.##" if isinstance(value, float) else "#,##0"
            ws.cell(row=row, column=1).border = cell.border = _LINE
            row += 1
        row += 1
    _widths(ws, [32, 52])


def _brands(ws, result: Mapping) -> None:
    logos = sorted(result.get("logos") or [], key=lambda x: -x.get("totalExposureSeconds", 0.0))
    total = sum(x.get("totalExposureSeconds", 0.0) for x in logos)
    md = result.get("metadata") or {}
    valued = bool(md.get("audienceSize"))
    qi = md.get("qiPct") is not None
    _title(ws, "Brands", "Exposure counts frames where the logo is visible enough; screen time counts every frame it was found.")
    _table(ws, 4, ["Brand", "Exposure (s)", "Share of exposure", "Screen time (s)", "Quality exposure (s)",
                   "Average visibility", "Appearances", "Longest appearance (s)", f"EMV ({md.get('currency') or 'GBP'})",
                   *(["QI score"] if qi else [])],
           [[x["name"], x.get("totalExposureSeconds"), x.get("totalExposureSeconds", 0.0) / total if total else None,
             x.get("screenSeconds"), x.get("qualityExposureSeconds"), x.get("avgVisibilityScore"), x.get("segmentCount"),
             x.get("longestSegmentSeconds"), x.get("emvUsd") if valued else None,
             *([_share(x.get("qiPct"))] if qi else [])] for x in logos],
           {2: _SECS, 3: _PCT, 4: _SECS, 5: "#,##0.00", 6: "0%", 8: _SECS, 9: "#,##0.00", 10: _PCT})
    _widths(ws, [24, 13, 14, 14, 17, 14, 13, 18, 14, 11])
    ws.freeze_panes = "B5"
    if logos:
        chart = BarChart()
        chart.type, chart.legend = "bar", None
        chart.add_data(Reference(ws, min_col=2, min_row=4, max_row=4 + len(logos)), titles_from_data=True)
        chart.set_categories(Reference(ws, min_col=1, min_row=5, max_row=4 + len(logos)))
        chart.x_axis.scaling.orientation = "maxMin"
        chart.y_axis.crosses = "max"                  # keeps the values under a reversed list
        chart.varyColors = False
        chart.x_axis.delete = chart.y_axis.delete = False
        chart.width, chart.height = 22, max(7, 0.6 * len(logos))
        ws.cell(row=len(logos) + 7, column=1, value="Exposure by brand (s)").font = _BOLD   # a chart title overlaps the bars
        ws.add_chart(chart, f"A{len(logos) + 8}")


def _kit(ws, kit_map: Mapping, picture: bytes | None) -> None:
    sections = kit_map.get("sections") or []
    _title(ws, f"{kit_map.get('name')} kit: where the logos were seen",
           "Share = this section's part of the exposure of all sponsors on the kit. # matches the number on the picture.")
    top = 4
    if picture:
        image = SheetImage(io.BytesIO(picture))
        ws.add_image(image, "A4")
        top = 4 + image.height // 20 + 2                # a default row is about 20 px high
    reference = any(s.get("changePct") is not None for s in sections)
    headers = ["#", "Section", "Sponsors", "Share", "On screen (% of video)", "Alone on screen", "Against league"]
    rows = []
    for number, s in enumerate(sections, start=1):
        rows.append([number, s["name"], ", ".join(b["name"] for b in s.get("brands", [])) or "none linked",
                     _share(s.get("sharePct")) if s.get("seen") else "not seen", _share(s.get("onScreenPct")),
                     _share(s.get("soloPct")), _share(s.get("leagueChangePct"))])
    formats = {4: '[=0]"<0.1%";0.0%', 5: _PCT, 6: _PCT, 7: "+0%;-0%;0%"}
    if reference:
        headers += ["Other matches (average)", "Against other matches"]
        for row, s in zip(rows, sections):
            row += [_share(s.get("averagePct")), _share(s.get("changePct"))]
        formats |= {8: _PCT, 9: "+0%;-0%;0%"}
    _table(ws, top, headers, rows, formats)
    _widths(ws, [5, 28, 38, 11, 20, 16, 15, 22, 22])


def _timeline(ws, result: Mapping) -> None:
    tracks = result.get("detectionTimeline") or []
    length = result.get("videoDurationSeconds") or 0.0
    blocks = max(1, -(-int(length) // TIMELINE_BLOCK_SECONDS))
    _title(ws, "Seconds on screen in each 5 minutes of video",
           "Darker = more. Every frame a logo was found counts here, so a faint brand can be missing from Brands. "
           "The colour beside a brand is the colour of its boxes on the video.")
    rows = []
    for track in tracks:
        seconds = [0.0] * blocks
        for iv in track["intervals"]:
            for n in range(int(iv["start"] // TIMELINE_BLOCK_SECONDS), blocks):
                a, b = n * TIMELINE_BLOCK_SECONDS, (n + 1) * TIMELINE_BLOCK_SECONDS
                if iv["start"] >= b or iv["end"] <= a:
                    break
                seconds[n] += min(iv["end"], b) - max(iv["start"], a)
        rows.append(["", track["name"], *[round(x, 1) or None for x in seconds]])
    headers = ["", "Brand", *[f"{n * 5}–{(n + 1) * 5} min" for n in range(blocks)]]
    _table(ws, 4, headers, rows, {c: _SECS for c in range(3, blocks + 3)})
    for r, track in enumerate(tracks, start=5):
        ws.cell(row=r, column=1).fill = PatternFill("solid", fgColor=track["color"].lstrip("#").upper())
    if rows:
        ws.conditional_formatting.add(f"C5:{get_column_letter(blocks + 2)}{4 + len(rows)}",
                                      ColorScaleRule(start_type="num", start_value=0, start_color="FFFFFF",
                                                     end_type="max", end_color="4F8F00"))
    _widths(ws, [3, 24, *[11] * blocks])
    ws.freeze_panes = "C5"


def _clips(ws, segments: Sequence[Mapping]) -> None:
    _title(ws, "Logo clips", "Every piece of the video with a detected logo. Play them on the dashboard.")
    _table(ws, 4, ["Clip", "From", "To", "Length (s)", "Detections", "Clearly visible logo", "Brands (seconds on screen)"],
           [[n, _clock(s["start"]), _clock(s["end"]), s["duration"], s["detections"],
             {True: "yes", False: "no"}.get(s.get("clear")),
             ", ".join(f"{b['name']} {b['screenSeconds']}" for b in s["brands"])] for n, s in enumerate(segments, start=1)],
           {4: _SECS})
    _widths(ws, [7, 9, 9, 11, 12, 19, 90])
    ws.freeze_panes = "A5"
    if segments:
        ws.auto_filter.ref = f"A4:G{4 + len(segments)}"


def build_report(result: Mapping, *, kit_map: Mapping, picture: bytes | None,
                 segments: Sequence[Mapping], detections: int | None) -> bytes:
    """`result`: the stored analysis; `kit_map`: the `kitMap` block of the commercial
    endpoint; `picture`: PNG of the numbered kit, if there is one."""
    wb = Workbook()
    ws = wb.active
    ws.title = "Summary"
    _summary(ws, result, f"{kit_map.get('name')} {kit_map.get('season') or ''}".strip(), detections)
    _brands(wb.create_sheet("Brands"), result)
    _kit(wb.create_sheet("Kit locations"), kit_map, picture)
    _timeline(wb.create_sheet("Timeline"), result)
    _clips(wb.create_sheet("Clips"), segments)
    for sheet in wb.worksheets:
        sheet.page_setup.orientation = "landscape"
        sheet.page_setup.fitToWidth, sheet.page_setup.fitToHeight = 1, 0
        sheet.sheet_properties.pageSetUpPr.fitToPage = True
    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()
