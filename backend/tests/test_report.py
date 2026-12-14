"""The Excel report and its kit picture, on made-up data."""
from __future__ import annotations

import io

from openpyxl import load_workbook
from PIL import Image

from app.api.report_export import build_report
from app.pipeline.kit_picture import MARK, numbered_picture

SECTIONS = [{"name": "Front", "box": [0.3, 0.4, 0.2, 0.2], "seen": True, "sharePct": 60.0, "onScreenPct": 10.0,
             "soloPct": 5.0, "leagueChangePct": -20, "changePct": None, "averagePct": None,
             "brands": [{"name": "Acme"}]},
            {"name": "Back", "box": [0.6, 0.4, 0.2, 0.2], "seen": False, "sharePct": None, "brands": []}]
KIT_MAP = {"name": "Home", "season": "2026", "sections": SECTIONS}


def _result(audience: int) -> dict:
    return {
        "eventName": "A v B", "videoDurationSeconds": 610.0, "totalEmvUsd": 50.0,
        "metadata": {"audienceSize": audience, "cpmBase": 20.0, "currency": "GBP"},
        "logos": [{"name": "Acme", "totalExposureSeconds": 30.0, "qualityExposureSeconds": 3.0,
                   "avgVisibilityScore": 0.1, "segmentCount": 4, "emvUsd": 50.0}],
        "detectionTimeline": [{"name": "Acme", "color": "#ff0000",
                               "intervals": [{"start": 290.0, "end": 310.0}, {"start": 600.0, "end": 601.0}]}],
    }


def _open(audience: int = 1000, picture: bytes | None = None):
    clips = [{"start": 290.0, "end": 310.0, "duration": 20.0, "detections": 7, "clear": True,
              "brands": [{"name": "Acme", "screenSeconds": 20.0}]}]
    return load_workbook(io.BytesIO(build_report(_result(audience), kit_map=KIT_MAP, picture=picture,
                                                 segments=clips, detections=12)))


def _cells(ws) -> list:
    return [c.value for row in ws.iter_rows() for c in row if c.value is not None]


def test_each_question_has_its_own_sheet_and_money_is_not_repeated():
    wb = _open()
    assert wb.sheetnames == ["Summary", "Brands", "Kit locations", "Timeline", "Clips"]
    assert "Total detections" in _cells(wb["Summary"]) and 12 in _cells(wb["Summary"])
    assert not any(str(v).startswith("EMV") for name in wb.sheetnames[2:] for v in _cells(wb[name]))
    assert "not seen" in _cells(wb["Kit locations"])


def test_an_interval_crossing_a_block_is_split_between_the_blocks():
    ws = _open()["Timeline"]
    assert [ws.cell(5, c).value for c in (3, 4, 5)] == [10.0, 10.0, 1.0]
    assert ws.cell(5, 1).fill.fgColor.rgb.endswith("FF0000")


def test_without_an_audience_there_is_no_money():
    wb = _open(audience=0)
    assert "no audience entered" in _cells(wb["Summary"])
    assert wb["Brands"].cell(5, 9).value is None


def test_picture_is_cropped_to_the_view_and_boxed_where_the_section_is(tmp_path):
    path = tmp_path / "kit.png"
    Image.new("RGB", (1000, 500), (0, 0, 0)).save(path)
    png = numbered_picture(path, [0.2, 0.2, 0.6, 0.6], SECTIONS, width=600)
    out = Image.open(io.BytesIO(png))
    assert out.size == (600, 300)
    assert out.getpixel((100, 130)) == MARK          # left edge of the first box
    assert out.getpixel((160, 130)) == (0, 0, 0)     # inside it: nothing painted
    assert len(_open(picture=png)["Kit locations"]._images) == 1
