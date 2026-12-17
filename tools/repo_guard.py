#!/usr/bin/env python3
"""Repo guard — commit-time hygiene rules for the Bradford_Bulls_Project workspace.

Shared by the three git repos (source, deliverables, research) through
tools/git-hooks/ (wired by tools/setup_workspace.sh). Also runnable by hand:

    python3 tools/repo_guard.py audit               # this repo
    python3 tools/repo_guard.py audit --workspace   # every repo in the workspace
    python3 tools/repo_guard.py audit --fix         # also .gitignore stray big/data files
    python3 tools/repo_guard.py pre-commit          # what the pre-commit hook runs
    python3 tools/repo_guard.py commit-msg FILE     # what the commit-msg hook runs

Rules (CLAUDE.md §2):
  R1 big file    NEW staged file > max MB  -> unstaged + added to .gitignore, commit stopped
                 TRACKED file grown > max  -> commit blocked (move it to the data root)
  R2 data file   weights/video/archive/DB/office/pdf -> handled exactly like R1
  R3 secret      token/key patterns or a .env file in the staged change -> blocked
  R4 leftover    conflict markers, breakpoint()/pdb in staged lines -> blocked
  R5 lint        ruff on staged .py (only in repos with ruff.toml, if ruff is installed)
  R6 message     Conventional Commits subject (feat|fix|refactor|...: text)

Config: max size = $REPO_GUARD_MAX_MB, else `git config repoguard.maxMB`, else 5.
Exceptions: glob patterns in <repo>/.repo-guard-allow (one per line) skip R1/R2.
Stdlib only, Python 3.8+.
"""
from __future__ import annotations

import fnmatch
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

DEFAULT_MAX_MB = 5.0
AUTO_IGNORE_HEADER = "# --- auto-ignored by tools/repo_guard.py (big/data files; move them to the data root) ---"

DATA_EXTS = {
    # model weights / arrays
    ".pt", ".pth", ".ckpt", ".onnx", ".safetensors", ".engine", ".tflite", ".h5",
    ".pkl", ".pickle", ".joblib", ".npz", ".parquet", ".tfrecord",
    # databases
    ".db", ".sqlite", ".sqlite3",
    # video / audio
    ".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".wav", ".mp3",
    # archives
    ".zip", ".tar", ".tgz", ".gz", ".7z", ".rar",
    # office / print
    ".pptx", ".docx", ".xlsx", ".pdf",
}

SECRET_PATTERNS = [
    ("Hugging Face token", re.compile(r"hf_[A-Za-z0-9]{30,}")),
    ("OpenAI/Anthropic key", re.compile(r"sk-(?:ant-|proj-)?[A-Za-z0-9_\-]{20,}")),
    ("GitHub token", re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}")),
    ("AWS access key", re.compile(r"AKIA[0-9A-Z]{16}")),
    ("private key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("W&B key", re.compile(r"(?i)wandb_api_key\s*[=:]\s*['\"]?[0-9a-f]{40}")),
    ("hard-coded credential", re.compile(
        r"(?i)\b(api[_-]?key|secret|token|passw(?:or)?d)\b\s*[:=]\s*['\"]([^'\"\s]{12,})['\"]")),
]
PLACEHOLDER = re.compile(r"(?i)(xxx|<|your|example|changeme|dummy|removed|placeholder|\$\{)")

CONFLICT = re.compile(r"^(<{7}|>{7}) ")
DEBUG_PY = re.compile(r"^\s*(breakpoint\(\)|import pdb\b|pdb\.set_trace\(\)|import ipdb\b)")

COMMIT_TYPES = "feat|fix|refactor|perf|test|docs|build|ci|chore|style|revert"
COMMIT_RE = re.compile(r"^(%s)(\([\w\-./ ,]+\))?!?: \S.{2,}$" % COMMIT_TYPES)
COMMIT_PASS = re.compile(r"^(Merge |Revert \"|fixup! |squash! |amend! )")
MAX_SUBJECT = 100


# ── git helpers ──────────────────────────────────────────────────────────────
def git(*args: str, check: bool = True) -> str:
    r = subprocess.run(["git", *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if check and r.returncode != 0:
        raise SystemExit(f"repo-guard: git {' '.join(args)} failed: {r.stderr.strip()}")
    return r.stdout


def repo_root() -> Path:
    return Path(git("rev-parse", "--show-toplevel").strip())


def max_mb() -> float:
    env = os.environ.get("REPO_GUARD_MAX_MB")
    if env:
        return float(env)
    cfg = git("config", "--get", "repoguard.maxMB", check=False).strip()
    return float(cfg) if cfg else DEFAULT_MAX_MB


def allow_patterns(root: Path) -> list:
    f = root / ".repo-guard-allow"
    if not f.exists():
        return []
    return [l.strip() for l in f.read_text().splitlines() if l.strip() and not l.startswith("#")]


def allowed(path: str, patterns: list) -> bool:
    return any(fnmatch.fnmatch(path, p) for p in patterns)


def is_data_file(path: str) -> bool:
    name = path.lower()
    return any(name.endswith(ext) for ext in DATA_EXTS)


def gitignore_line(path: str) -> str:
    """Anchored, escaped .gitignore entry for one exact path."""
    esc = re.sub(r"([\[\]*?!#\\])", r"\\\1", path)
    if esc.endswith(" "):
        esc = esc[:-1] + "\\ "
    return "/" + esc


def append_gitignore(root: Path, paths: list) -> bool:
    """Append exact paths under the auto-ignore header. Returns True if staged."""
    gi = root / ".gitignore"
    had_unstaged = gi.exists() and git("diff", "--name-only", "--", ".gitignore").strip() != ""
    text = gi.read_text() if gi.exists() else ""
    lines = text.splitlines()
    new = [gitignore_line(p) for p in paths if gitignore_line(p) not in lines]
    if not new:
        return False
    if AUTO_IGNORE_HEADER not in lines:
        text = text.rstrip("\n") + ("\n\n" if text.strip() else "") + AUTO_IGNORE_HEADER + "\n"
    elif not text.endswith("\n"):
        text += "\n"
    gi.write_text(text + "\n".join(new) + "\n")
    if not had_unstaged:
        git("add", "--", ".gitignore")
        return True
    return False


def human(n: int) -> str:
    return f"{n / 1048576:.1f} MB"


def say(msg: str = "") -> None:
    print(msg, file=sys.stderr)


# ── pre-commit ───────────────────────────────────────────────────────────────
def staged_entries() -> list:
    """[(status, path)] for staged additions/modifications/copies/renames."""
    out = git("diff", "--cached", "--name-status", "-z", "--diff-filter=ACMR")
    parts = [p for p in out.split("\0") if p]
    entries, i = [], 0
    while i < len(parts):
        st = parts[i]
        if st[0] in "RC":
            entries.append((st[0], parts[i + 2]))
            i += 3
        else:
            entries.append((st[0], parts[i + 1]))
            i += 2
    return entries


def staged_size(path: str) -> int:
    return int(git("cat-file", "-s", f":{path}").strip())


def added_lines(paths: list) -> list:
    """[(path, line)] for '+' lines of the staged diff (text files only)."""
    if not paths:
        return []
    out = git("-c", "core.quotePath=false", "diff", "--cached", "-U0", "--no-color", "--no-ext-diff", "--", *paths)
    res, cur = [], None
    for line in out.splitlines():
        if line.startswith("+++ "):
            cur = line[6:] if line.startswith("+++ b/") else None
        elif line.startswith("+") and cur is not None:
            res.append((cur, line[1:]))
    return res


def find_secrets(lines: list) -> list:
    hits = []
    for path, text in lines:
        for label, pat in SECRET_PATTERNS:
            m = pat.search(text)
            if not m:
                continue
            value = m.group(m.lastindex) if m.lastindex else m.group(0)
            if PLACEHOLDER.search(value):
                continue
            hits.append((path, label))
            break
    return hits


def is_env_file(path: str) -> bool:
    name = Path(path).name
    if name.endswith((".example", ".sample", ".template")):
        return False
    return name == ".env" or name.endswith(".env") or name.startswith(".env.")


def run_ruff(root: Path, py_files: list) -> str:
    if not py_files or not (root / "ruff.toml").exists():
        return ""
    ruff = shutil.which("ruff")
    if not ruff:
        say("repo-guard: (R5) ruff chưa cài nên bỏ qua lint. Cài: brew install ruff")
        return ""
    r = subprocess.run([ruff, "check", "--force-exclude", "--quiet", "--output-format", "concise", *py_files],
                       capture_output=True, text=True, cwd=root)
    return (r.stdout + r.stderr).strip() if r.returncode != 0 else ""


def pre_commit() -> int:
    root = repo_root()
    os.chdir(root)
    limit = max_mb()
    allow = allow_patterns(root)
    entries = staged_entries()

    auto_ignored, blocked_big, problems = [], [], []
    for status, path in entries:
        if allowed(path, allow):
            continue
        size = staged_size(path)
        too_big = size > limit * 1048576
        data = is_data_file(path)
        if not (too_big or data):
            continue
        why = human(size) + (", file data/nhị phân" if data else "")
        if status == "A":
            git("rm", "--cached", "-q", "--", path)
            auto_ignored.append((path, why))
        else:
            blocked_big.append((path, why))

    if auto_ignored:
        staged = append_gitignore(root, [p for p, _ in auto_ignored])
        say("repo-guard: (R1/R2) đã GỠ khỏi commit và thêm vào .gitignore:")
        for p, why in auto_ignored:
            say(f"    - {p}  ({why})")
        say("  File vẫn còn trên đĩa. Chỗ đúng của nó là data root (../bradford_bulls_data)"
            " hoặc deliverables/research.")
        if not staged:
            say("  .gitignore đang có thay đổi chưa stage nên chưa tự stage, hãy kiểm tra rồi `git add .gitignore`.")
        problems.append("auto-ignore")

    if blocked_big:
        say(f"repo-guard: (R1/R2) CHẶN. File đã track nhưng giờ quá {limit:g} MB hoặc là file data:")
        for p, why in blocked_big:
            say(f"    - {p}  ({why})")
        say("  Chuyển file sang data root rồi `git rm --cached <file>`, hoặc thêm pattern"
            " vào .repo-guard-allow nếu thật sự phải version file này.")
        problems.append("big-tracked")

    # Content checks (R3-R5) only on normal-sized text files: never scan a file
    # that was just unstaged or blocked for size (an 8 MB blob would stall the hook).
    skip = {p for p, _ in auto_ignored} | {p for p, _ in blocked_big}
    text_paths = [p for _, p in entries if p not in skip and not is_data_file(p)
                  and os.path.exists(p) and os.path.getsize(p) <= limit * 1048576]
    env_files = [p for _, p in entries if is_env_file(p)]
    if env_files:
        say("repo-guard: (R3) CHẶN. File .env không được commit: " + ", ".join(env_files))
        say("  Gỡ ra: git rm --cached <file>. Tên biến thì ghi vào .env.example (không ghi giá trị).")
        problems.append("env")

    lines = added_lines(text_paths)
    secrets = find_secrets(lines)
    if secrets:
        say("repo-guard: (R3) CHẶN. Có vẻ là secret trong thay đổi đã stage:")
        for p, label in secrets:
            say(f"    - {p}: {label}")
        say("  Chuyển giá trị vào .env và đọc qua app/config.py. Nếu đó là secret thật đã lộ, hãy đổi key.")
        problems.append("secret")

    leftovers = [(p, "conflict marker") for p, t in lines if CONFLICT.match(t)]
    leftovers += [(p, "debugger") for p, t in lines if p.endswith(".py") and DEBUG_PY.match(t)]
    if leftovers:
        say("repo-guard: (R4) CHẶN. Còn sót conflict marker hoặc lệnh debug:")
        for p, what in sorted(set(leftovers)):
            say(f"    - {p}: {what}")
        problems.append("leftover")

    lint = run_ruff(root, [p for p in text_paths if p.endswith(".py")])
    if lint:
        say("repo-guard: (R5) CHẶN. ruff báo lỗi (sửa nhanh: ruff check --fix <file>):")
        for l in lint.splitlines()[:30]:
            say("    " + l)
        problems.append("lint")

    if problems:
        say("repo-guard: commit DỪNG. Sửa các mục trên rồi chạy lại đúng lệnh commit."
            " Không dùng --no-verify.")
        return 1
    return 0


# ── commit-msg ───────────────────────────────────────────────────────────────
def commit_msg(path: str) -> int:
    lines = [l for l in Path(path).read_text().splitlines() if not l.startswith("#")]
    subject = next((l for l in lines if l.strip()), "")
    if COMMIT_PASS.match(subject):
        return 0
    errs = []
    if not COMMIT_RE.match(subject):
        errs.append(f"subject phải dạng `<type>(scope)?: mô tả`, type ∈ {{{COMMIT_TYPES.replace('|', ', ')}}}")
    if len(subject) > MAX_SUBJECT:
        errs.append(f"subject dài {len(subject)} ký tự (tối đa {MAX_SUBJECT})")
    if errs:
        say("repo-guard: (R6) commit message không hợp lệ:")
        say(f"    \"{subject}\"")
        for e in errs:
            say("    - " + e)
        say("  Ví dụ: feat(generic): add constrained brand resolver")
        return 1
    return 0


# ── audit ────────────────────────────────────────────────────────────────────
def audit_repo(root: Path, fix: bool) -> int:
    os.chdir(root)
    limit = max_mb() * 1048576
    allow = allow_patterns(root)
    issues = 0
    print(f"\n== {root.name}")

    tracked = [p for p in git("ls-files", "-z").split("\0") if p and os.path.isfile(p)]
    bad_tracked = [(p, os.path.getsize(p)) for p in tracked if not allowed(p, allow)
                   and (os.path.getsize(p) > limit or is_data_file(p))]
    for p, s in bad_tracked:
        print(f"  [R1/R2] đang track file lớn/data: {p} ({human(s)})")
    issues += len(bad_tracked)

    untracked = [p for p in git("ls-files", "--others", "--exclude-standard", "-z").split("\0")
                 if p and os.path.isfile(p)]
    stray = [p for p in untracked if not allowed(p, allow)
             and (os.path.getsize(p) > limit or is_data_file(p))]
    for p in stray:
        print(f"  [R1/R2] file chưa ignore, dễ bị add nhầm: {p} ({human(os.path.getsize(p))})")
    if stray and fix:
        gi = root / ".gitignore"
        text = gi.read_text() if gi.exists() else ""
        if AUTO_IGNORE_HEADER not in text:
            text = text.rstrip("\n") + "\n\n" + AUTO_IGNORE_HEADER + "\n"
        gi.write_text(text + "\n".join(gitignore_line(p) for p in stray) + "\n")
        print(f"  -> đã thêm {len(stray)} dòng vào .gitignore (chưa stage)")
    elif stray:
        issues += len(stray)

    text_files = [p for p in tracked if not is_data_file(p) and os.path.getsize(p) < limit]
    hits = []
    for p in text_files:
        try:
            content = Path(p).read_text(errors="ignore")
        except OSError:
            continue
        hits += find_secrets([(p, l) for l in content.splitlines()])
    for p, label in sorted(set(hits)):
        print(f"  [R3] có thể là secret: {p} ({label})")
    issues += len(set(hits))

    envs = [p for p in tracked if is_env_file(p)]
    for p in envs:
        print(f"  [R3] .env đang bị track: {p}")
    issues += len(envs)

    crlf = [l.split()[-1] for l in git("ls-files", "--eol").splitlines() if "i/crlf" in l]
    if crlf:
        print(f"  [EOL] {len(crlf)} file dùng CRLF trong git, ví dụ {crlf[0]}."
              " Chạy: git add --renormalize . (cần .gitattributes)")
        issues += 1

    if not issues:
        print("  OK")
    return issues


def audit(args: list) -> int:
    fix = "--fix" in args
    root = repo_root()
    roots = [root]
    if "--workspace" in args:
        roots = sorted(p for p in root.parent.iterdir() if (p / ".git").exists())
    total = sum(audit_repo(r, fix) for r in roots)
    print(f"\nrepo-guard audit: {total} vấn đề" + ("" if total else " — sạch"))
    return 1 if total else 0


def main(argv: list) -> int:
    if not argv:
        print(__doc__)
        return 2
    cmd, rest = argv[0], argv[1:]
    if cmd == "pre-commit":
        return pre_commit()
    if cmd == "commit-msg":
        return commit_msg(rest[0])
    if cmd == "audit":
        return audit(rest)
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
