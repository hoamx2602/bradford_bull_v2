"""Pack formats for the generic registry (design/10 §4).

Three packs, each one document with its own effective date (`valid_from`), so a
mid-season kit or sponsor change is a new version, not an edit of the old one:

- LeaguePack: the kit regulation of one league season: which slots exist on
  shirt, shorts and socks, their size limits and the league's own mandatory logos.
- ClubPack: one club's kits (front and back pictures) and brands: logo files and
  the slots each brand occupies on each kit.
- FixturePack: which kit each team wears in each match.

Conventions:
- slot ids name the WEARER's side (`chest_upper_r` = on the wearer's right);
- pose zones (pipeline/bodyzones.ZONES) are VIEWER-sided ("-l" = smaller image
  x), so a slot lists its anchors per view: a wearer-right slot is a "-l" zone
  seen from the front and a "-r" zone seen from the back;
- ids (league, club, kit, brand, slot, fixture) are lowercase `[a-z0-9_-]`:
  they become storage paths and DB keys;
- file paths are relative to the YAML file that names them and stay inside
  its folder (no absolute path, no `..`);
- unknown fields are rejected (`extra="forbid"`), so a typo in a pack is an
  error, not a silently ignored key.
"""
from __future__ import annotations

from datetime import date
from pathlib import PurePosixPath
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StringConstraints, model_validator

Garment = Literal["shirt", "shorts", "socks"]
View = Literal["front", "back"]
SlotKind = Literal["sponsor", "league_badge", "club_badge", "manufacturer", "charity"]
BrandKind = Literal["sponsor", "club_badge", "manufacturer", "charity"]
PlacementSource = Literal["kit_image", "club_confirmed"]
Id = Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9_-]*$", max_length=64)]


def _inside(path: str) -> str:
    p = PurePosixPath(path)
    if not path or p.is_absolute() or ".." in p.parts or "\\" in path or ":" in path:
        raise ValueError(f"'{path}' phải là đường dẫn tương đối nằm trong thư mục pack")
    return path


RelPath = Annotated[str, AfterValidator(_inside)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Slot(_Strict):
    """One position where a logo may sit on a kit."""

    garment: Garment
    side: Literal["front", "back", "both"]
    # Pose zones (pipeline/bodyzones.ZONE_IDS, viewer-sided) where a logo in this
    # slot appears, per view of the player; the slot lookup of design/05 K1 runs
    # through these.
    anchors: dict[View, list[str]]
    kind: SlotKind = "sponsor"
    max_area_cm2: float | None = Field(default=None, gt=0)
    # Slots that share a limit (e.g. "up to 3 collar patches") name one group.
    group: Id | None = None
    note: str = ""

    @model_validator(mode="after")
    def _views_match_side(self) -> Slot:
        if not any(self.anchors.values()):
            raise ValueError("slot cần ít nhất một anchor")
        allowed = {"front": {"front"}, "back": {"back"}, "both": {"front", "back"}}[self.side]
        if extra := set(self.anchors) - allowed:
            raise ValueError(f"slot side={self.side} không thể có anchor nhìn từ {sorted(extra)}")
        return self

    @property
    def all_anchors(self) -> list[str]:
        return [a for zs in self.anchors.values() for a in zs]


class MandatoryLogo(_Strict):
    """A logo the league puts on every kit (e.g. the league sleeve patch)."""

    slot: Id
    brand: Id
    name: str = ""
    logos: list[RelPath] = []


class LeaguePack(_Strict):
    league: Id
    season: str
    sport: Literal["rugby_league", "football"]
    valid_from: date
    source: str                      # the regulation document the slots come from
    max_kits: int | None = Field(default=None, ge=1)
    slots: dict[Id, Slot] = Field(min_length=1)
    group_limits: dict[Id, int] = {}
    mandatory: list[MandatoryLogo] = []


class KitImage(_Strict):
    file: RelPath
    views: list[View] = Field(min_length=1)   # one composite picture may show both


def _in_picture(box: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    x, y, w, h = box
    if not (x >= 0 and y >= 0 and w > 0 and h > 0 and x + w <= 1.0001 and y + h <= 1.0001):
        raise ValueError("box must be [x, y, width, height] in fractions of the picture")
    return box


PictureBox = Annotated[tuple[float, float, float, float], AfterValidator(_in_picture)]


class KitSection(_Strict):
    """A named box on the kit picture and the slots printed inside it (design/19)."""

    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=40)]
    box: PictureBox
    slots: list[Id] = []


class KitLayout(_Strict):
    """How reports show a kit: the visible part of its first picture, and its sections."""

    view: PictureBox = (0.0, 0.0, 1.0, 1.0)
    sections: list[KitSection] = Field(default=[], max_length=30)

    @model_validator(mode="after")
    def _no_overlap(self) -> KitLayout:
        names = [" ".join(s.name.split()).casefold() for s in self.sections]
        if twice := sorted({n for n in names if names.count(n) > 1}):
            raise ValueError(f"section names used twice: {', '.join(twice)}")
        slots = [x for s in self.sections for x in s.slots]
        if twice := sorted({x for x in slots if slots.count(x) > 1}):
            raise ValueError(f"positions in more than one section would be counted twice: {', '.join(twice)}")
        return self


class FabricWindow(_Strict):
    """A logo-free piece of a kit picture or of a photo of the real shirt."""

    file: RelPath
    box: PictureBox


class PrintSurface(_Strict):
    """What one brand's print sits on, for the synthetic samples (design/15)."""

    windows: list[FabricWindow] = Field(min_length=1)
    keyline: Annotated[str, StringConstraints(pattern=r"^#[0-9a-fA-F]{6}$")] | None = None
    # logo width as a share of the window (min, max)
    logo_width: tuple[float, float] = (0.6, 0.9)


class Kit(_Strict):
    name: str = ""
    images: list[KitImage] = Field(min_length=1)
    layout: KitLayout = KitLayout()
    # brand -> its surface, where the plain fabric of `images` is not what it is printed on
    print_on: dict[Id, PrintSurface] = {}


class Brand(_Strict):
    name: str
    kind: BrandKind = "sponsor"
    logos: list[RelPath] = []        # every colour variant the club supplies
    # kit id -> the variants printed on that kit, when not all of `logos` are
    kit_logos: dict[Id, list[RelPath]] = {}
    # kit id -> slot ids this brand occupies on that kit
    slots: dict[Id, list[Id]] = {}

    @model_validator(mode="after")
    def _kit_logos_are_listed(self) -> Brand:
        if extra := sorted({f for files in self.kit_logos.values() for f in files} - set(self.logos)):
            raise ValueError(f"kit_logos not listed in logos: {', '.join(extra)}")
        return self

    def logos_on(self, kit: str) -> list[str]:
        """The artwork files printed on `kit`."""
        return self.kit_logos.get(kit) or self.logos


class ClubPack(_Strict):
    club: Id
    name: str
    league: Id
    season: str
    valid_from: date
    # Where the brand -> slot table came from: read off the kit pictures by us,
    # or confirmed by the club. Reports built on "kit_image" carry a warning.
    placements_source: PlacementSource = "kit_image"
    kits: dict[Id, Kit] = Field(min_length=1)
    brands: dict[Id, Brand] = {}
    # Positions this club uses that the league regulation does not draw
    # (declared on purpose, unlike a misspelt slot id, which is an error).
    extra_slots: dict[Id, Slot] = {}

    @model_validator(mode="after")
    def _print_on_known_brands(self) -> ClubPack:
        for kit_id, kit in self.kits.items():
            if unknown := sorted(set(kit.print_on) - set(self.brands)):
                raise ValueError(f"kits.{kit_id}.print_on names unknown brands: {', '.join(unknown)}")
        return self

    def artwork_on(self, kit: str) -> dict[str, list[str]]:
        """Brand -> artwork files, for the brands worn on `kit` only. KeyError
        for a kit the club does not have."""
        if kit not in self.kits:
            raise KeyError(f"{self.club} has no kit {kit!r}")
        return {key: b.logos_on(kit) for key, b in self.brands.items() if b.slots.get(kit)}


class TeamKit(_Strict):
    club: Id
    kit: Id


class Fixture(_Strict):
    id: Id
    date: date
    league: Id
    home: TeamKit
    away: TeamKit
    referee_kit: str | None = None
    video: str | None = None         # upload name or storage key, when known


class FixturePack(_Strict):
    league: Id
    season: str
    fixtures: list[Fixture] = []
