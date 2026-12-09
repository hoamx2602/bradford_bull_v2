"""Onboard one uploaded pack: unpack it safely and check it against the registry.

A Club Pack arrives as a zip holding `club.yaml` plus the kit pictures and logo
files it names (at the zip root, or inside one top-level folder, as when a
folder is zipped). It is checked in a trial registry = existing packs + this one,
so cross-pack rules (league exists, no duplicate version) apply too. Nothing is
stored here; the caller keeps the unpacked folder only when there is no error.
"""
from __future__ import annotations

import zipfile
from pathlib import Path, PurePosixPath

from app.generic.registry.loader import Entry, Registry, parse_pack
from app.generic.registry.schema import ClubPack, FixturePack
from app.generic.registry.validator import (
    Issue,
    duplicate_versions,
    validate_club,
    validate_fixtures,
)


class PackRejected(ValueError):
    """The upload is not a usable pack (bad zip, unsafe paths, no club.yaml...)."""


def unpack_zip(zip_path: Path, dest: Path, max_bytes: int, max_files: int) -> Path:
    """Extract `zip_path` into `dest`; return the folder holding club*.yaml.

    Rejected before writing anything: absolute paths or `..` (zip-slip),
    symlinks, more than `max_files` entries, more than `max_bytes` uncompressed.
    """
    try:
        zf = zipfile.ZipFile(zip_path)
    except zipfile.BadZipFile as e:
        raise PackRejected("file tải lên không phải zip") from e
    with zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
        infos = [i for i in infos if not _junk(i.filename)]
        if len(infos) > max_files:
            raise PackRejected(f"zip có {len(infos)} file, giới hạn {max_files}")
        if sum(i.file_size for i in infos) > max_bytes:
            raise PackRejected(f"zip giải nén lớn hơn {max_bytes // 2**20} MB")
        for i in infos:
            p = PurePosixPath(i.filename)
            if p.is_absolute() or ".." in p.parts or "\\" in i.filename:
                raise PackRejected(f"đường dẫn không an toàn trong zip: {i.filename}")
            if (i.external_attr >> 16) & 0o170000 == 0o120000:
                raise PackRejected(f"zip chứa symlink: {i.filename}")
        dest.mkdir(parents=True, exist_ok=True)
        root = dest.resolve()
        for i in infos:
            target = dest / i.filename
            if not target.resolve().is_relative_to(root):
                raise PackRejected(f"đường dẫn không an toàn trong zip: {i.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(i) as src, target.open("wb") as out:
                out.write(src.read())
    found = sorted(p for p in dest.rglob("club*") if p.suffix in (".yaml", ".yml"))
    if len(found) != 1:
        raise PackRejected(f"zip phải có đúng một club.yaml (thấy {len(found)})")
    return found[0]


def _junk(name: str) -> bool:
    parts = PurePosixPath(name).parts
    return any(p == "__MACOSX" or p.startswith("._") or p == ".DS_Store" for p in parts)


def check_club(reg: Registry, yaml_path: Path) -> tuple[ClubPack, list[Issue]]:
    """Parse `yaml_path` and validate it as a new version in `reg` (reg unchanged)."""
    try:
        pack = parse_pack(yaml_path.read_text(encoding="utf-8"), ClubPack)
    except ValueError as e:
        raise PackRejected(str(e)) from e
    trial = Registry(leagues=reg.leagues, clubs=dict(reg.clubs),
                     fixture_packs=reg.fixture_packs)
    trial.add(pack, yaml_path)
    entry = next(e for e in trial.clubs[pack.club] if e.path == yaml_path)
    issues = duplicate_versions(trial.clubs[pack.club], "clubs", pack.club)
    issues += validate_club(entry, trial)
    return pack, issues


def check_fixtures(reg: Registry, pack: FixturePack) -> list[Issue]:
    return validate_fixtures(Entry(pack), reg)


def has_error(issues: list[Issue]) -> bool:
    return any(i.level == "error" for i in issues)
