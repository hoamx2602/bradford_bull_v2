"""Pack formats for the generic registry (design/10 §4).

Three packs, each one document with its own effective date (`valid_from`), so a
mid-season kit or sponsor change is a new version, not an edit of the old one:

- LeaguePack: the kit regulation of one league season: which slots exist on
  shirt, shorts and socks, their size limits and the league's own mandatory logos.
- ClubPack: one club's kits (front and back pictures) and brands: logo files and
  the slots each brand occupies on each kit.
- FixturePack: which kit each team wears in each match.

Conventions:
- left/right are the WEARER's (pose keypoints use the same, see
  pipeline/bodyzones.ZONES), not the viewer's;
- file paths are relative to the YAML file that names them;
- unknown fields are rejected (`extra="forbid"`), so a typo in a pack is an
  error, not a silently ignored key.
"""
from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Garment = Literal["shirt", "shorts", "socks"]
View = Literal["front", "back"]
SlotKind = Literal["sponsor", "league_badge", "club_badge", "manufacturer", "charity"]
BrandKind = Literal["sponsor", "club_badge", "manufacturer", "charity"]
PlacementSource = Literal["kit_image", "club_confirmed"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Slot(_Strict):
    """One position where a logo may sit on a kit."""

    garment: Garment
    side: Literal["front", "back", "both"]
    # Pose zones (pipeline/bodyzones.ZONE_IDS) where a logo in this slot appears;
    # the slot lookup of design/05 K1 runs through these.
    anchors: list[str] = Field(min_length=1)
    kind: SlotKind = "sponsor"
    max_area_cm2: float | None = Field(default=None, gt=0)
    # Slots that share a limit (e.g. "up to 3 collar patches") name one group.
    group: str | None = None
    note: str = ""


class MandatoryLogo(_Strict):
    """A logo the league puts on every kit (e.g. the league sleeve patch)."""

    slot: str
    brand: str
    name: str = ""
    logos: list[str] = []


class LeaguePack(_Strict):
    league: str
    season: str
    sport: Literal["rugby_league", "football"]
    valid_from: date
    source: str                      # the regulation document the slots come from
    max_kits: int | None = Field(default=None, ge=1)
    slots: dict[str, Slot] = Field(min_length=1)
    group_limits: dict[str, int] = {}
    mandatory: list[MandatoryLogo] = []


class KitImage(_Strict):
    file: str
    views: list[View] = Field(min_length=1)   # one composite picture may show both


class Kit(_Strict):
    name: str = ""
    images: list[KitImage] = Field(min_length=1)


class Brand(_Strict):
    name: str
    kind: BrandKind = "sponsor"
    logos: list[str] = []            # every colour variant the club supplies
    # kit id -> slot ids this brand occupies on that kit
    slots: dict[str, list[str]] = {}


class ClubPack(_Strict):
    club: str
    name: str
    league: str
    season: str
    valid_from: date
    # Where the brand -> slot table came from: read off the kit pictures by us,
    # or confirmed by the club. Reports built on "kit_image" carry a warning.
    placements_source: PlacementSource = "kit_image"
    kits: dict[str, Kit] = Field(min_length=1)
    brands: dict[str, Brand] = {}
    # Positions this club uses that the league regulation does not draw
    # (declared on purpose, unlike a misspelt slot id, which is an error).
    extra_slots: dict[str, Slot] = {}


class TeamKit(_Strict):
    club: str
    kit: str


class Fixture(_Strict):
    id: str
    date: date
    league: str
    home: TeamKit
    away: TeamKit
    referee_kit: str | None = None
    video: str | None = None         # upload name or storage key, when known


class FixturePack(_Strict):
    league: str
    season: str
    fixtures: list[Fixture] = []
