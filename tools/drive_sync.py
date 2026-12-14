#!/usr/bin/env python3
"""One-way backup of the workspace folders that git does not hold to Google Drive.

Uses `rclone copy`, which never deletes on the destination, so losing a file
here does not lose it there. Videos stay out, except what the dashboard plays:
the overlay videos the database points to and the stored segment clips. The
match uploads themselves are not copied. Neither is the live database, only a
consistent snapshot of it (the backend may be writing while this runs).

    rclone config create gdrive drive scope=drive.file     # once, signs in
    python tools/drive_sync.py --data <data root> --dry-run
    python tools/drive_sync.py --data <data root>
    python tools/drive_sync.py --data <data root> schedule --at 18:00
"""
from __future__ import annotations

import argparse
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent.parent.parent     # <workspace>/<repo>/tools/
DB = "backend/app.db"
UPLOADS = "backend/uploads"
TASK = "LogoLens Drive sync"
EXCLUDE = [
    "*.{mp4,mov,mkv,avi,webm,m4v,ts,mts}",      # videos, wherever they are
    "/backend/uploads/**",                      # match videos; what the dashboard needs is copied below
    ".env*", "__pycache__/**", "__MACOSX/**", ".git/**", "node_modules/**", ".DS_Store",
]


def find_rclone() -> str:
    local = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "rclone" / "rclone.exe"
    if found := shutil.which("rclone"):
        return found
    if local.is_file():
        return str(local)
    raise SystemExit("rclone not found: https://rclone.org/install/")


def log_file() -> Path:
    path = Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".cache") / "LogoLens" / "drive_sync.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def snapshot_db(db: Path, dest: Path) -> None:
    """A consistent copy of a SQLite database that may be in use."""
    src = sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True)
    out = sqlite3.connect(dest)
    try:
        src.backup(out)
    finally:
        out.close()
        src.close()


def dashboard_files(db: Path) -> list[str]:
    """Names in `backend/uploads` the database points the dashboard at: overlay
    videos with the detection boxes, and team references. Not the uploads."""
    wanted = {"analyses": ("preview_key", "bodyseg_key", "teamdet_key"), "jobs": ("team_refs_key",)}
    names: set[str] = set()
    con = sqlite3.connect(db)
    try:
        for table, columns in wanted.items():
            have = {row[1] for row in con.execute(f"pragma table_info({table})")}
            for column in (c for c in columns if c in have):
                names.update(v for (v,) in con.execute(f"select {column} from {table}") if v)
    finally:
        con.close()
    return sorted(names)


def copy_commands(data: Path, workspace: Path, remote: str, snapshot: Path, listing: Path) -> list[list[str]]:
    """The rclone arguments of one run: the data root, its database snapshot,
    the files of `listing` and the clips from uploads, then the deliverables and
    research folders that exist."""
    base = remote.rstrip("/")
    filters = [a for pattern in EXCLUDE for a in ("--exclude", pattern)]
    data_filters = filters + ["--exclude", f"/{DB}*", "--ignore-case"]
    out = [["copy", str(data), f"{base}/data", *data_filters],
           ["copyto", str(snapshot), f"{base}/data/{DB}"],
           ["copy", str(data / UPLOADS), f"{base}/data/{UPLOADS}", "--files-from", str(listing)]]
    if (data / UPLOADS / "clips").is_dir():
        out.append(["copy", str(data / UPLOADS / "clips"), f"{base}/data/{UPLOADS}/clips"])
    for name, folder in (("deliverables", "bradford_bulls_deliverables"), ("research", "bradford_bulls_research")):
        if (workspace / folder).is_dir():
            out.append(["copy", str(workspace / folder), f"{base}/{name}", *filters, "--ignore-case"])
    return out


def sync(args: argparse.Namespace) -> int:
    rclone, log = find_rclone(), log_file()
    hidden = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.stdout is None else 0     # run by pythonw
    name = args.remote.split(":", 1)[0]
    if ":" in args.remote and len(name) > 1:                  # a remote, not a local path or C:\
        known = subprocess.run([rclone, "listremotes"], capture_output=True, text=True, creationflags=hidden).stdout
        if f"{name}:" not in known.split():
            raise SystemExit(f"remote '{name}' is not set up: rclone config create {name} drive scope=drive.file")
    with tempfile.TemporaryDirectory() as tmp:
        snapshot = Path(tmp) / "app.db"
        snapshot_db(args.data / DB, snapshot)
        listing = Path(tmp) / "uploads.txt"
        listing.write_text("".join(f"{n}\n" for n in dashboard_files(snapshot)), encoding="utf-8")
        for command in copy_commands(args.data, args.workspace, args.remote, snapshot, listing):
            extra = ["--transfers", "8", "--log-file", str(log), "--log-level", "INFO", "--stats-one-line"]
            if args.dry_run:
                extra.append("--dry-run")
            print(f"{command[0]} {command[1]} -> {command[2]}")
            if code := subprocess.run([rclone, *command, *extra], creationflags=hidden).returncode:
                print(f"rclone failed ({code}), see {log}")
                return code
    print(f"done, log: {log}")
    return 0


def schedule(args: argparse.Namespace) -> int:
    script = Path(__file__).resolve()
    arguments = f'"{script}" --data "{args.data.resolve()}" --remote "{args.remote}"'
    if os.name != "nt":
        hour, minute = args.at.split(":")
        print(f"add with `crontab -e`:\n{int(minute)} {int(hour)} * * * {sys.executable} {arguments}")
        return 0
    windowless = Path(sys.executable).with_name("pythonw.exe")
    exe = windowless if windowless.is_file() else Path(sys.executable)
    q = lambda s: str(s).replace("'", "''")                                    # noqa: E731
    ps = (f"$a = New-ScheduledTaskAction -Execute '{q(exe)}' -Argument '{q(arguments)}';"
          f"$t = New-ScheduledTaskTrigger -Daily -At '{q(args.at)}';"
          "$s = New-ScheduledTaskSettingsSet -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Hours 6);"
          f"Register-ScheduledTask -TaskName '{TASK}' -Action $a -Trigger $t -Settings $s -Force | Out-Null")
    code = subprocess.run(["powershell", "-NoProfile", "-Command", ps]).returncode
    if code == 0:
        print(f"task '{TASK}' runs daily at {args.at} while you are signed in (a missed run starts later)")
    return code


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", nargs="?", choices=["run", "schedule"], default="run")
    ap.add_argument("--data", type=Path,
                    default=Path(os.environ.get("LOGOLENS_DATA_DIR") or WORKSPACE / "bradford_bulls_data"))
    ap.add_argument("--workspace", type=Path, default=WORKSPACE, help="holds the deliverables and research folders")
    ap.add_argument("--remote", default="gdrive:LogoLens", help="rclone remote and folder")
    ap.add_argument("--at", default="18:00", help="time of the daily run (schedule)")
    ap.add_argument("--dry-run", action="store_true", help="list what would be copied")
    args = ap.parse_args(argv)
    if not (args.data / DB).is_file():
        raise SystemExit(f"{args.data} is not the data root: no {DB} in it (--data or LOGOLENS_DATA_DIR)")
    return schedule(args) if args.command == "schedule" else sync(args)


if __name__ == "__main__":
    sys.exit(main())
