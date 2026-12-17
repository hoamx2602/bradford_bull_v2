"""tools/repo_guard.py reads git's output as UTF-8, whatever the console code page."""
from __future__ import annotations

import importlib.util
import subprocess
import sys

from app.config import REPO_ROOT

_spec = importlib.util.spec_from_file_location("repo_guard", REPO_ROOT / "tools" / "repo_guard.py")
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)


def test_staged_diff_with_non_ascii_text_is_read(tmp_path, monkeypatch):
    # on Windows the default decoding is cp1252, which cannot read these bytes
    # (0x8d is undefined there) and left stdout None
    run = subprocess.run
    monkeypatch.setattr(R.subprocess, "run", lambda cmd, **kw: run(
        [sys.executable, "-c", "import sys; sys.stdout.buffer.write("
         "'+++ b/a.md\\n+Tiếng Việt, đã sửa\\n'.encode())"], **kw))
    assert R.added_lines(["a.md"]) == [("a.md", "Tiếng Việt, đã sửa")]
