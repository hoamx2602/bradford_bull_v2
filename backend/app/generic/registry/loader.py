"""Read packs from YAML and answer registry lookups.

Layout under REGISTRY_DIR (one file = one version; versions differ by valid_from):

    <league>/league*.yaml              LeaguePack
    <league>/clubs/<club>/club*.yaml   ClubPack (kits/, logos/ beside it)
    <league>/fixtures/*.yaml           FixturePack

A file that fails to parse is recorded in Registry.load_errors rather than
raised, so the validator can report every problem in one pass.

The lookup that matters downstream is `candidates`: the brands that may appear
on a club's kit, per slot. That is the prior of design/10 §3.2 and the slot
table of design/05 K1.
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import TypeVar

import yaml
from pydantic import BaseModel, ValidationError

from app.generic.registry.schema import ClubPack, Fixture, FixturePack, LeaguePack, Slot

P = TypeVar("P", bound=BaseModel)


@dataclass(frozen=True)
class Entry:
    """A pack plus the file it came from (None when it came from the DB/API)."""

    pack: BaseModel
    path: Path | None = None

    @property
    def base_dir(self) -> Path | None:
        return self.path.parent if self.path else None


@dataclass(frozen=True)
class LoadError:
    path: str
    message: str


def parse_pack(text: str, cls: type[P]) -> P:
    """Parse one YAML document into a pack; raises ValueError with a readable message."""
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise ValueError(f"YAML không đọc được: {e}") from e
    if not isinstance(data, dict):
        raise ValueError("pack phải là một mapping YAML")
    try:
        return cls.model_validate(data)
    except ValidationError as e:
        msgs = [f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in e.errors()]
        raise ValueError("; ".join(msgs)) from e


def dump_pack(pack: BaseModel) -> str:
    """Pack -> YAML text (dates as ISO strings, defaults left out)."""
    data = pack.model_dump(mode="json", exclude_defaults=True)
    return yaml.safe_dump(data, sort_keys=False, allow_unicode=True)


def _by_date(entries: list[Entry]) -> list[Entry]:
    return sorted(entries, key=lambda e: e.pack.valid_from)


def _version_on(entries: list[Entry], on: date | None) -> Entry | None:
    """Latest version whose valid_from <= on (latest overall when on is None)."""
    if not entries:
        return None
    if on is None:
        return entries[-1]
    i = bisect.bisect_right([e.pack.valid_from for e in entries], on)
    return entries[i - 1] if i else None


@dataclass
class Registry:
    leagues: dict[str, list[Entry]] = field(default_factory=dict)
    clubs: dict[str, list[Entry]] = field(default_factory=dict)
    fixture_packs: list[Entry] = field(default_factory=list)
    load_errors: list[LoadError] = field(default_factory=list)

    def add(self, pack: BaseModel, path: Path | None = None) -> None:
        entry = Entry(pack, path)
        if isinstance(pack, LeaguePack):
            self.leagues[pack.league] = _by_date([*self.leagues.get(pack.league, []), entry])
        elif isinstance(pack, ClubPack):
            self.clubs[pack.club] = _by_date([*self.clubs.get(pack.club, []), entry])
        elif isinstance(pack, FixturePack):
            self.fixture_packs.append(entry)
        else:
            raise TypeError(f"not a pack: {type(pack).__name__}")

    # ── versions ─────────────────────────────────────────────────────────
    def league_entry(self, league: str, on: date | None = None) -> Entry | None:
        return _version_on(self.leagues.get(league, []), on)

    def club_entry(self, club: str, on: date | None = None) -> Entry | None:
        return _version_on(self.clubs.get(club, []), on)

    def league(self, league: str, on: date | None = None) -> LeaguePack | None:
        e = self.league_entry(league, on)
        return e.pack if e else None

    def club(self, club: str, on: date | None = None) -> ClubPack | None:
        e = self.club_entry(club, on)
        return e.pack if e else None

    @property
    def fixtures(self) -> list[Fixture]:
        return [f for e in self.fixture_packs for f in e.pack.fixtures]

    # ── lookups ──────────────────────────────────────────────────────────
    def slots_for(self, club: ClubPack, on: date | None = None) -> dict[str, Slot]:
        """League slots (regulation in force `on`, default the club version's
        start) + the club's extra slots."""
        league = self.league(club.league, on or club.valid_from)
        return {**(league.slots if league else {}), **club.extra_slots}

    def club_span(self, entry: Entry) -> tuple[date, date | None]:
        """[start, end) of a club version: until the club's next version, if any."""
        start = entry.pack.valid_from
        later = [e.pack.valid_from for e in self.clubs.get(entry.pack.club, [])
                 if e.pack.valid_from > start]
        return start, min(later) if later else None

    def league_versions_between(self, league: str, start: date,
                                end: date | None) -> list[LeaguePack]:
        """League versions in force at some point of [start, end)."""
        entries = self.leagues.get(league, [])
        out = []
        for i, e in enumerate(entries):
            v_start = e.pack.valid_from
            v_end = entries[i + 1].pack.valid_from if i + 1 < len(entries) else None
            if (end is None or v_start < end) and (v_end is None or v_end > start):
                out.append(e.pack)
        return out

    def candidates(self, club_id: str, kit: str, slot: str | None = None,
                   on: date | None = None) -> dict[str, list[str]]:
        """Brands that may appear on `club_id`'s `kit`: brand -> slots it occupies.

        League mandatory logos (e.g. the league sleeve patch) are included: they
        are on every kit. With `slot`, only brands placed in that slot.
        """
        club = self.club(club_id, on)
        if club is None or kit not in club.kits:
            return {}
        out: dict[str, list[str]] = {}
        for key, brand in club.brands.items():
            slots = brand.slots.get(kit, [])
            if slots:
                out[key] = list(slots)
        league = self.league(club.league, on or club.valid_from)
        for m in league.mandatory if league else ():
            out.setdefault(m.brand, []).append(m.slot)
        if slot is not None:
            out = {b: [s for s in ss if s == slot] for b, ss in out.items() if slot in ss}
        return out

    def regions_of(self, club_id: str, kit: str, brand: str,
                   on: date | None = None) -> set[str]:
        """Coarse regions where `brand` sits on that kit."""
        club = self.club(club_id, on)
        if club is None:
            return set()
        slots = self.slots_for(club, on)
        return {coarse_region(slots[s]) for s in self.candidates(club_id, kit, on=on)
                .get(brand, []) if s in slots}

    def regions_for_zone(self, club_id: str, zone: str, on: date | None = None) -> set[str]:
        """Coarse regions of every slot that lists pose `zone` as an anchor (any
        view): what the pose step can say about a logo it placed on `zone`."""
        club = self.club(club_id, on)
        if club is None:
            return set()
        return {coarse_region(s) for s in self.slots_for(club, on).values()
                if zone in s.all_anchors}

    def region_candidates(self, club_id: str, kit: str, regions: set[str],
                          on: date | None = None) -> dict[str, list[str]]:
        """Candidates restricted to slots in the given coarse regions."""
        club = self.club(club_id, on)
        if club is None:
            return {}
        slots = self.slots_for(club, on)
        out = {}
        for b, ss in self.candidates(club_id, kit, on=on).items():
            keep = [s for s in ss if s in slots and coarse_region(slots[s]) in regions]
            if keep:
                out[b] = keep
        return out

    def match_candidates(self, fixture: Fixture) -> dict[str, dict[str, list[str]]]:
        """Per side ('home', 'away'): the candidate brands of the kit worn that day."""
        return {side: self.candidates(tk.club, tk.kit, on=fixture.date)
                for side, tk in (("home", fixture.home), ("away", fixture.away))}


def coarse_region(slot: Slot) -> str:
    """Region a camera can tell apart without exact pose: shirt front, shirt
    back, arms (shoulder + sleeve), shorts, socks. Doc 05 measured exact slots
    from pose at 50-60 %; a coarse region is the realistic prior."""
    if slot.garment != "shirt":
        return slot.garment
    if any(a.startswith(("shoulder", "sleeve")) for a in slot.all_anchors):
        return "shirt_arm"
    return "shirt_back" if slot.side == "back" else "shirt_front"


_PATTERNS: tuple[tuple[str, type[BaseModel]], ...] = (
    ("*/league*.y*ml", LeaguePack),
    ("*/clubs/*/club*.y*ml", ClubPack),
    ("*/fixtures/*.y*ml", FixturePack),
)


def load_registry(root: Path) -> Registry:
    """Load every pack under `root` (REGISTRY_DIR in production)."""
    reg = Registry()
    for pattern, cls in _PATTERNS:
        for path in sorted(root.glob(pattern)):
            try:
                reg.add(parse_pack(path.read_text(encoding="utf-8"), cls), path)
            except (ValueError, OSError) as e:
                reg.load_errors.append(LoadError(str(path.relative_to(root)), str(e)))
    return reg
