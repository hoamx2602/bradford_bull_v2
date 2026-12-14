"""Which valuation method is in force, and a stored analysis valued by it."""
from __future__ import annotations

from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.models import Analysis
from app.db.repository import SettingsRepository
from app.pipeline.qi import QiParams, apply_qi


def qi_params() -> QiParams:
    s = get_settings()
    return QiParams(full_size=s.qi_full_size, location_floor=s.qi_location_floor, clutter_k=s.qi_clutter_k,
                    full_seconds=s.qi_full_seconds, short_factor=s.qi_short_factor,
                    gap_seconds=s.segment_gap_seconds)


class Valuer:
    """Reads the method once per request: `valuer(analysis)` is its result."""

    def __init__(self, session: Session):
        self.method = SettingsRepository(session).get_valuation_method()

    def __call__(self, a: Analysis) -> dict:
        result = a.result_json or {}
        return apply_qi(result, a.facts_json or [], qi_params()) if self.method == "qi" else result
