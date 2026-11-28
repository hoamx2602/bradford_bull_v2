"""Copy production code into the notebooks so they never drift from it.

Each notebook cell that starts with `%%module app.x.y` gets, as its body, the
exact text of backend/app/x/y.py. Each cell whose first line is
`# nbcode: <file>` gets notebooks/<file> (shared setup / drawing / measuring
code). Markdown and run cells are left alone.

Run from the repo root:
  python notebooks/sync_code.py          # rewrite cells that differ
  python notebooks/sync_code.py --check  # exit 1 and list cells that differ
backend/tests/test_notebooks_sync.py calls sync(REPO_ROOT, check=True).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

NBCODE = "# nbcode: "


def expected_body(src: str, repo: Path) -> tuple[str, str] | None:
    """(header line, expected full cell source) for a synced cell, else None."""
    first = src.split("\n", 1)[0].strip()
    if first.startswith("%%module "):
        name = first.split(None, 1)[1].strip()
        path = repo / "backend" / (name.replace(".", "/") + ".py")
        return first, first + "\n" + path.read_text(encoding="utf-8").rstrip("\n")
    if first.startswith(NBCODE):
        path = repo / "notebooks" / first[len(NBCODE):].strip()
        return first, path.read_text(encoding="utf-8").rstrip("\n")
    return None


def sync(repo: Path, check: bool = False) -> list[str]:
    """Return 'notebook: cell header' for every synced cell that differs (and fix it unless check)."""
    stale = []
    for nb_path in sorted((repo / "notebooks").glob("*.ipynb")):
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        changed = False
        for cell in nb["cells"]:
            if cell["cell_type"] != "code":
                continue
            src = "".join(cell["source"])
            exp = expected_body(src, repo)
            if exp is None or src == exp[1]:
                continue
            stale.append(f"{nb_path.name}: {exp[0]}")
            if not check:
                cell["source"] = exp[1].splitlines(keepends=True)
                changed = True
        if changed:
            nb_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return stale


if __name__ == "__main__":
    repo = Path.cwd()
    if not (repo / "notebooks").is_dir() or not (repo / "backend" / "app").is_dir():
        sys.exit("Chạy từ thư mục gốc repo bradford_bulls/")
    check = "--check" in sys.argv
    stale = sync(repo, check=check)
    for s in stale:
        print(("lệch: " if check else "đã cập nhật: ") + s)
    if check and stale:
        print("Chạy: python notebooks/sync_code.py")
        sys.exit(1)
