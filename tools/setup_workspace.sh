#!/bin/sh
# One-time setup per machine/clone. Safe to re-run.
#  1. Points every workspace repo at the shared git hooks in tools/git-hooks/.
#  2. Links the workspace-level CLAUDE.md and Claude skills into the workspace root.
set -e
MAIN="$(cd "$(dirname "$0")/.." && pwd)"
WS="$(dirname "$MAIN")"
NAME="$(basename "$MAIN")"

chmod +x "$MAIN"/tools/git-hooks/* "$MAIN"/tools/repo_guard.py
git -C "$MAIN" config core.hooksPath tools/git-hooks
echo "hooks: $NAME -> tools/git-hooks"
for r in bradford_bulls_deliverables bradford_bulls_research; do
  if [ -d "$WS/$r/.git" ]; then
    git -C "$WS/$r" config core.hooksPath "../$NAME/tools/git-hooks"
    echo "hooks: $r -> ../$NAME/tools/git-hooks"
  fi
done

link() {  # link <target-relative-to-WS> <link-in-WS>; copies when symlinks are unavailable
  [ -e "$WS/$2" ] && [ ! -L "$WS/$2" ] && { echo "skip: $2 exists and is not a link"; return; }
  rm -f "$WS/$2"
  ln -s "$1" "$WS/$2" 2>/dev/null || cp -R "$WS/$1" "$WS/$2"
  echo "link: $2 -> $1"
}
link "$NAME/tools/workspace/CLAUDE.md" CLAUDE.md
mkdir -p "$WS/.claude/skills"
link "../../$NAME/.claude/skills/repo-hygiene" .claude/skills/repo-hygiene
