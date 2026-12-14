"""Market benchmarks (kit media values, kit fees, audiences) for the
commercial insights (design/17).

The figures come from third-party reports the club received (some marked
confidential), so they are DATA: one YAML file in the data root
(`Settings.benchmarks_file`), never in git. Without the file every measured
number is still reported, only the comparisons are missing.

Everything is keyed by kit asset id (`app.pipeline.commercial.ASSETS`), so a new
report is added by editing the YAML, not the code.
"""
from __future__ import annotations

import logging
from pathlib import Path
from statistics import mean, median

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.config import DATA_ROOT, get_settings

log = logging.getLogger(__name__)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Source(_Strict):
    title: str
    date: str = ""
    note: str = ""


class MediaValue(_Strict):
    """Season media value of one kit asset across the clubs of the league."""

    average: float = Field(gt=0)
    max: float | None = Field(default=None, gt=0)
    change_pct: float | None = None      # vs the previous season, as printed


class MediaValues(_Strict):
    source: str
    period: str
    assets: dict[str, MediaValue] = Field(min_length=1)


class FeeRatio(_Strict):
    """Media value per unit of sponsorship fee: fee = value / ratio."""

    source: str
    low_fee: float = Field(gt=0)         # e.g. 4 -> the minimum fee is value / 4
    high_fee: float = Field(gt=0)


class FeePosition(_Strict):
    label: str = ""
    values: list[float] = Field(min_length=1)   # one per club, anonymous
    per_space: bool = False                     # fee of ONE space, not of the whole asset

    def stats(self) -> dict:
        return {"mean": round(mean(self.values)), "median": round(median(self.values)),
                "min": min(self.values), "max": max(self.values), "clubs": len(self.values),
                "values": sorted(self.values, reverse=True), "perSpace": self.per_space}


class Fees(_Strict):
    source: str
    period: str = ""
    positions: dict[str, FeePosition] = Field(min_length=1)
    # Sold, but not visible in match footage (training wear, women's kit, ...).
    off_camera: dict[str, FeePosition] = {}


class AudienceRef(_Strict):
    competition: str
    season: str
    average: float = Field(gt=0)
    channel: str = ""                    # "" = all channels of the report


class Benchmarks(_Strict):
    currency: str = "GBP"
    sources: dict[str, Source]
    media_values: MediaValues | None = None
    fee_ratio: FeeRatio | None = None
    fees: Fees | None = None
    audiences: list[AudienceRef] = []
    market: dict = {}                    # sectors, fans, other leagues: kept in the file, not shown

    def audience_for(self, competition: str, season: str, channel: str = "") -> AudienceRef | None:
        """Reference average for a match: same competition, on the same channel when
        the report has it, in the same season; else the newest season it has."""
        pool = [a for a in self.audiences if a.competition.lower() == competition.strip().lower()]
        on_channel = [a for a in pool if a.channel and channel.strip().lower().startswith(a.channel.lower())]
        pool = sorted(on_channel or [a for a in pool if not a.channel], key=lambda a: a.season, reverse=True)
        return next((a for a in pool if a.season == season), pool[0] if pool else None)


def benchmarks_path() -> Path:
    configured = get_settings().benchmarks_file
    return Path(configured).expanduser() if configured else DATA_ROOT / "benchmarks" / "kit_benchmarks.yaml"


def load_benchmarks(path: Path | None = None) -> tuple[Benchmarks | None, str | None]:
    """(benchmarks, error). A missing file is (None, None); an unusable one is
    (None, message) so the dashboard can say why the comparisons are missing."""
    path = path or benchmarks_path()
    if not path.is_file():
        return None, None
    try:
        return Benchmarks.model_validate(yaml.safe_load(path.read_text(encoding="utf-8"))), None
    except (yaml.YAMLError, ValidationError, OSError) as exc:
        log.warning("benchmark file unusable: %s", exc)
        return None, f"Benchmark file {path.name} could not be read: {exc}"[:500]
