"""Onboarding checks for registry packs (design/10 §4 "Validator lúc onboard").

A data-entry mistake in a pack is cheap to catch here and expensive once it is
in a sponsor report: a misspelt slot drops a brand from the candidate set, two
brands in one slot make the prior ambiguous, a sponsor under two keys splits its
exposure. Every rule returns an Issue instead of raising, so one run lists all of
them.

Levels: "error" = the pack must not be used (API rejects it); "warning" = usable,
but a report built on it should say so.
"""
from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from app.config import normalize_class
from app.generic.registry.loader import Entry, Registry
from app.generic.registry.schema import ClubPack, FixturePack, LeaguePack, Slot
from app.pipeline.bodyzones import ZONE_IDS

Level = Literal["error", "warning"]
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".svg"}


@dataclass(frozen=True)
class Issue:
    level: Level
    code: str
    where: str
    message: str

    def to_dict(self) -> dict:
        return asdict(self)


def _err(code: str, where: str, msg: str) -> Issue:
    return Issue("error", code, where, msg)


def _warn(code: str, where: str, msg: str) -> Issue:
    return Issue("warning", code, where, msg)


def image_problem(path: Path) -> str | None:
    """None when `path` is a readable image; otherwise why not."""
    if not path.is_file():
        return "không có file"
    if path.stat().st_size == 0:
        return "file rỗng (0 byte)"
    if path.suffix.lower() == ".svg":
        return None                     # vector artwork; rasterised when the gallery is built
    try:
        from PIL import Image

        with Image.open(path) as im:
            im.verify()
    except Exception as e:              # PIL raises many types for broken files
        return f"không mở được ảnh ({type(e).__name__})"
    return None


def duplicate_versions(entries: list[Entry], kind: str, key: str) -> list[Issue]:
    dates = Counter(e.pack.valid_from for e in entries)
    return [_err("duplicate_version", f"{kind}/{key}",
                 f"{n} bản cùng valid_from {d.isoformat()}; không biết bản nào đúng")
            for d, n in dates.items() if n > 1]


# ── slots ────────────────────────────────────────────────────────────────
def lateral_mismatches(slot_id: str, slot: Slot) -> list[str]:
    """Anchors whose viewer side contradicts the wearer side in the slot id.

    `x_r` (wearer's right) must be a "-l" zone seen from the front and a "-r"
    zone seen from the back (bodyzones sides are the viewer's). Writing the
    wearer side into a zone is the mistake this catches."""
    if not slot_id.endswith(("_l", "_r")):
        return []
    wearer = slot_id[-1]
    bad = []
    for view, zones in slot.anchors.items():
        want = wearer if view == "back" else {"l": "r", "r": "l"}[wearer]
        bad += [f"{view}:{z}" for z in zones if z.endswith(("-l", "-r")) and z[-1] != want]
    return bad


def _check_slots(where: str, slots: dict[str, Slot], label: str) -> list[Issue]:
    out = []
    for sid, slot in slots.items():
        sw = f"{where}: {label}.{sid}"
        for a in slot.all_anchors:
            if a not in ZONE_IDS:
                out.append(_err("anchor_unknown", sw, f"anchor '{a}' không có trong bodyzones.ZONE_IDS"))
        if bad := lateral_mismatches(sid, slot):
            out.append(_err("anchor_side_mismatch", sw,
                            f"anchor {', '.join(bad)} ngược bên: zone '-l/-r' là bên người XEM "
                            "(mặt trước: phải người mặc = '-l')"))
    return out


# ── league ───────────────────────────────────────────────────────────────
def validate_league(pack: LeaguePack) -> list[Issue]:
    where = f"leagues/{pack.league}@{pack.valid_from}"
    out = _check_slots(where, pack.slots, "slots")
    for sid, slot in pack.slots.items():
        if slot.group is not None and slot.group not in pack.group_limits:
            out.append(_err("group_unknown", f"{where}: slots.{sid}",
                            f"group '{slot.group}' không có trong group_limits"))
    for i, m in enumerate(pack.mandatory):
        if m.slot not in pack.slots:
            out.append(_err("slot_unknown", f"{where}: mandatory[{i}]",
                            f"slot '{m.slot}' không có trong slots"))
    no_size = [sid for sid, s in pack.slots.items() if s.max_area_cm2 is None]
    if no_size:
        out.append(_warn("area_unknown", where,
                         "chưa có giới hạn kích thước, bỏ qua kiểm tra kích thước vật lý: "
                         + ", ".join(no_size)))
    return out


# ── club ─────────────────────────────────────────────────────────────────
def _check_files(where: str, base: Path | None, files: list[str], code: str) -> list[Issue]:
    if base is None:
        return []
    out = []
    for f in files:
        why = image_problem(base / f)
        if why:
            out.append(_err(code, where, f"'{f}': {why}"))
    return out


def _file_digest(path: Path) -> str | None:
    try:
        return hashlib.sha1(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _club_files(pack: ClubPack, where: str, base: Path | None) -> list[Issue]:
    """Checks that do not depend on the league: pictures, logo files, keys."""
    out: list[Issue] = []
    for kid, kit in pack.kits.items():
        kw = f"{where}: kits.{kid}"
        views = {v for img in kit.images for v in img.views}
        for v in ("front", "back"):
            if v not in views:
                out.append(_err("kit_view_missing", kw, f"thiếu ảnh mặt {v}"))
        pictures = [img.file for img in kit.images]
        pictures += sorted({w.file for s in kit.print_on.values() for w in s.windows})
        out += _check_files(kw, base, pictures, "kit_image_bad")

    owner: dict[str, str] = {}          # logo file digest -> brand
    names: dict[str, str] = {}          # normalised name -> brand
    for key, brand in pack.brands.items():
        bw = f"{where}: brands.{key}"
        if normalize_class(key) != key:
            out.append(_err("brand_key_alias", bw,
                            f"key là alias của '{normalize_class(key)}'; một sponsor phải có một key"))
        if not brand.logos:
            level = _warn if brand.kind == "club_badge" else _err
            out.append(level("logo_missing", bw, "chưa có file logo nào; không dựng được gallery"))
        out += _check_files(bw, base, brand.logos, "logo_bad")
        for f in brand.logos if base is not None else ():
            d = _file_digest(base / f)
            if d and d in owner and owner[d] != key:
                out.append(_err("brand_duplicate", bw,
                                f"'{f}' cũng là file logo của '{owner[d]}': một sponsor dưới hai key"))
            elif d:
                owner[d] = key
        n = re.sub(r"[^a-z0-9]", "", brand.name.lower())
        if n and n in names:
            out.append(_warn("brand_same_name", bw, f"trùng tên với '{names[n]}'"))
        names.setdefault(n, key)
        if not any(brand.slots.values()):
            out.append(_warn("brand_unplaced", bw, "không nằm ở slot nào trên kit nào"))
        for kid in brand.slots:
            if kid not in pack.kits:
                out.append(_err("kit_unknown", bw, f"kit '{kid}' không có trong kits"))

    if base is not None and (base / "logos").is_dir():
        used = {Path(f).name for b in pack.brands.values() for f in b.logos}
        for f in sorted((base / "logos").iterdir()):
            if f.suffix.lower() in IMAGE_SUFFIXES and f.name not in used:
                out.append(_warn("logo_unused", where, f"logos/{f.name} không brand nào dùng"))
    return out


def _club_placements(pack: ClubPack, league: LeaguePack, where: str) -> list[Issue]:
    """Checks of the brand -> slot table against one league regulation version."""
    out: list[Issue] = []
    for sid in pack.extra_slots:
        if sid in league.slots:
            out.append(_err("extra_slot_shadows", f"{where}: extra_slots.{sid}",
                            "trùng id với slot của giải; đặt tên khác"))
    slots = {**league.slots, **pack.extra_slots}
    if league.max_kits and len(pack.kits) > league.max_kits:
        out.append(_warn("too_many_kits", where,
                         f"{len(pack.kits)} kit, quy định giải tối đa {league.max_kits}"))
    for kid, kit in pack.kits.items():
        for sec in kit.layout.sections:
            if unknown := [s for s in sec.slots if s not in slots]:
                out.append(_err("slot_unknown", f"{where}: kits.{kid}.layout '{sec.name}'",
                                f"slot {', '.join(unknown)} không có trong quy định giải hay extra_slots"))
    occupied: dict[tuple[str, str], list[str]] = defaultdict(list)
    for key, brand in pack.brands.items():
        bw = f"{where}: brands.{key}"
        for sid in sorted({s for ss in brand.slots.values() for s in ss if s in pack.extra_slots}):
            out.append(_warn("extra_slot_used", bw,
                             f"slot '{sid}' không có trong quy định giải; cần giải chấp thuận"))
        mismatched: set[str] = set()
        for kid, sids in brand.slots.items():
            if kid not in pack.kits:
                continue
            for sid in sids:
                if sid not in slots:
                    out.append(_err("slot_unknown", bw,
                                    f"slot '{sid}' (kit {kid}) không có trong quy định giải "
                                    "hay extra_slots"))
                    continue
                if key not in occupied[(kid, sid)]:
                    occupied[(kid, sid)].append(key)
                if slots[sid].kind != brand.kind:
                    mismatched.add(sid)
        for sid in sorted(mismatched):
            out.append(_warn("kind_mismatch", bw,
                             f"brand loại {brand.kind} ở slot {sid} (loại {slots[sid].kind})"))

    mandatory = {m.slot: m.brand for m in league.mandatory}
    groups: Counter[tuple[str, str]] = Counter()
    for (kid, sid), keys in sorted(occupied.items()):
        if len(keys) > 1:
            out.append(_err("slot_conflict", f"{where}: kits.{kid}",
                            f"slot '{sid}' có {len(keys)} brand: {', '.join(keys)}"))
        if sid in mandatory:
            out.append(_err("mandatory_slot_taken", f"{where}: kits.{kid}",
                            f"slot '{sid}' dành cho logo bắt buộc '{mandatory[sid]}' "
                            f"của giải, nhưng có {', '.join(keys)}"))
        if g := slots[sid].group:
            groups[(kid, g)] += len(keys)
    for (kid, g), n in sorted(groups.items()):
        limit = league.group_limits.get(g)
        if limit is not None and n > limit:
            out.append(_err("group_over", f"{where}: kits.{kid}",
                            f"nhóm '{g}' có {n} logo, quy định tối đa {limit}"))
    return out


def validate_club(entry: Entry, reg: Registry, base_dir: Path | None = None) -> list[Issue]:
    """All checks of one club version, against EVERY league regulation version in
    force while this club version is (a new regulation mid-season can make an
    old placement illegal; candidates() uses the regulation of the match date)."""
    pack: ClubPack = entry.pack
    base = base_dir or entry.base_dir
    where = f"clubs/{pack.club}@{pack.valid_from}"
    out = _check_slots(where, pack.extra_slots, "extra_slots")
    out += _club_files(pack, where, base)

    start, end = reg.club_span(entry)
    leagues = reg.league_versions_between(pack.league, start, end)
    if reg.league(pack.league, start) is None:
        out.append(_err("league_missing", where,
                        f"không có League Pack '{pack.league}' hiệu lực từ {start}"))
    for league in leagues:
        lw = where if len(leagues) == 1 else f"{where} (quy định giải @{league.valid_from})"
        out += _club_placements(pack, league, lw)

    if pack.placements_source != "club_confirmed":
        out.append(_warn("placements_unconfirmed", where,
                         "bảng brand→slot đọc từ ảnh kit, CLB chưa xác nhận"))
    return out


# ── fixtures ─────────────────────────────────────────────────────────────
def validate_fixtures(entry: Entry, reg: Registry) -> list[Issue]:
    pack: FixturePack = entry.pack
    where = f"fixtures/{pack.league}-{pack.season}"
    out: list[Issue] = []
    ids = Counter(f.id for f in pack.fixtures)
    out += [_err("fixture_duplicate", where, f"id '{i}' xuất hiện {n} lần")
            for i, n in ids.items() if n > 1]
    for f in pack.fixtures:
        fw = f"{where}: {f.id}"
        if f.league != pack.league:
            out.append(_warn("league_mismatch", fw, f"league '{f.league}' khác pack '{pack.league}'"))
        if f.home.club == f.away.club:
            out.append(_err("same_club", fw, "đội nhà và đội khách là một CLB"))
        for side, tk in (("home", f.home), ("away", f.away)):
            club = reg.club(tk.club, f.date)
            if club is None:
                out.append(_err("club_unknown", fw,
                                f"{side}: không có Club Pack '{tk.club}' hiệu lực ngày {f.date}"))
            elif tk.kit not in club.kits:
                out.append(_err("kit_unknown", fw,
                                f"{side}: CLB '{tk.club}' không có kit '{tk.kit}'"))
    return out


def validate_registry(reg: Registry) -> list[Issue]:
    """Every check over every pack; parse failures come first."""
    out = [_err("parse", e.path, e.message) for e in reg.load_errors]
    for key, entries in sorted(reg.leagues.items()):
        out += duplicate_versions(entries, "leagues", key)
        for e in entries:
            out += validate_league(e.pack)
    for key, entries in sorted(reg.clubs.items()):
        out += duplicate_versions(entries, "clubs", key)
        for e in entries:
            out += validate_club(e, reg)
    for e in reg.fixture_packs:
        out += validate_fixtures(e, reg)
    ids = Counter(f.id for f in reg.fixtures)
    per_pack = [Counter(f.id for f in e.pack.fixtures) for e in reg.fixture_packs]
    for i, n in sorted(ids.items()):
        if n > 1 and all(c[i] < n for c in per_pack):     # duplicated ACROSS packs
            out.append(_err("fixture_duplicate", "fixtures", f"id '{i}' có ở {n} chỗ, trong nhiều pack"))
    return out
