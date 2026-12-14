"""API response models (camelCase, matching dashboard/lib/types.ts).

The heavy AnalysisResult is stored already-camelCased as a JSON blob and returned
as-is, so we only model the thin envelopes (job status, match list entry) here.
"""
from __future__ import annotations

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class JobCreated(BaseModel):
    jobId: str
    status: str


class JobStatusOut(BaseModel):
    id: str
    status: str                 # queued | processing | done | error
    progress: int               # 0..100
    stage: str
    stageDetail: str
    analysisId: str | None = None
    error: str | None = None


class MatchInfo(BaseModel):
    """Match details the video does not carry (design/17). All optional: they place
    the match in a season and explain its audience; detection never uses them."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    competition: str = Field(default="", max_length=64)
    season: str = Field(default="", max_length=16)
    round: str = Field(default="", max_length=32)
    opponent: str = Field(default="", max_length=64)
    matchDate: date | None = None
    channel: str = Field(default="", max_length=64)
    result: Literal["W", "L", "D"] | None = None     # for the target team

    def stored(self) -> dict:
        """JSON form without the blanks; the season defaults to the match year."""
        out = {k: v for k, v in self.model_dump(mode="json").items() if v}
        if "matchDate" in out:
            out.setdefault("season", out["matchDate"][:4])
        return out


class MatchEntryOut(BaseModel):
    """Matches the frontend MatchEntry shape for the dashboard match selector."""

    id: str
    eventName: str
    date: str
    videoName: str
    durationSeconds: float
    logoCount: int
    totalEmv: float
    # counted logo detections on the sampled frames; None = analysed before facts were stored
    detections: int | None = None
    result: dict[str, Any]
