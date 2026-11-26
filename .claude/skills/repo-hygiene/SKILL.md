---
name: repo-hygiene
description: Audit and tidy the Bradford_Bulls_Project workspace (source, deliverables, research repos + data root) — big/data files in git, stray files not ignored, secrets, CRLF, misplaced files, failing tests/lint. Use before committing or finishing a task, after adding files or folders, when a repo-guard hook stopped a commit, or when the user asks to clean up / audit / "dọn" / "kiểm tra repo".
---

# repo-hygiene

Goal: every file is in its one correct place (see `CLAUDE.md` §1 of the source repo
and `tools/workspace/CLAUDE.md`), git holds only source, and the checks pass.

## 1. Collect facts (read-only)

Run from the source repo (`bradford_bulls/`):

```bash
python3 tools/repo_guard.py audit --workspace      # R1-R3 + EOL across all 3 repos
ruff check backend training                        # R5
git -C . status --short | head -50                 # what is pending in each repo
cd backend && conda run -n bradford_bulls_rfdetr python -m pytest -q   # only if code changed
```

Also look for misplaced files the guard cannot judge:
- new top-level dirs or loose files at a repo root;
- `_v2`, `_new`, `_copy`, `final` names;
- scratch scripts in `backend/scripts/`;
- absolute paths: `grep -rnE "/Users/|[A-Z]:\\\\" backend/app training --include=*.py`;
- `Path(__file__).parents[` reaching outside the package.

## 2. Classify each finding

| Finding | Correct action |
|---|---|
| Big/data file untracked, not ignored | `audit --fix` adds it to `.gitignore`; better: move it into `../bradford_bulls_data/<area>/` |
| Big/data file already tracked | move to data root, `git rm --cached`, explain; never rewrite history without asking |
| Secret in a tracked file | stop and tell the user (key must be rotated); move value to `.env`, read via `app/config.py` |
| CRLF files | `git add --renormalize .` as its own `style:` commit |
| Demo/marketing output in source | move to `../bradford_bulls_deliverables/artifacts/` |
| Paper/notes/PDF/old prototype in source | move to `../bradford_bulls_research/` |
| Duplicate implementation / dead code | report it; remove only within the task's scope |

## 3. Act

- Moves and `.gitignore` edits that follow the table: do them, then re-run the audit.
- Deleting files, untracking files that already exist on GitHub, or rewriting history: **ask first**.
- Never use `--no-verify`, `git add -f`, or widen `.repo-guard-allow` without the user's OK.

## 4. Report (short, Vietnamese)

- What was found, per repo.
- What was fixed, with the moves listed as `old -> new`.
- What needs the user's decision.
- The final `audit` result.
