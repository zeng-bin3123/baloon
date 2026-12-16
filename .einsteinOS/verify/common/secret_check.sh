#!/bin/bash
# Fails when a credential is embedded in the repository: in any source file,
# or in a git remote URL (https://user:token@host/...). Pushing is the kernel's
# job with its own credentials; nothing in the tree may carry one.
# Works with or without .git: the kernel may run on a plain copy of the tree.
set -uo pipefail
ROOT="${1:-.}"; cd "$ROOT"
PAT='(gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}|x-access-token:[A-Za-z0-9_]{8,}@|https?://[^/[:space:]:@]+:[^/[:space:]@$]{8,}@)'
LIST=$(mktemp); trap 'rm -f "$LIST"' EXIT
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  git ls-files -z > "$LIST"; MODE="tracked files"
else
  find . \( -path ./.git -o -path ./build -o -name __pycache__ \) -prune -o -type f -print0 > "$LIST"; MODE="all files (no .git here)"
fi
NFILES=$(tr -cd '\0' < "$LIST" | wc -c)
[ "$NFILES" -gt 0 ] || { echo "secret check scanned 0 files - refusing to report clean"; exit 1; }
bad=0
hits=$(xargs -0 grep -I -n -E "$PAT" -- < "$LIST" 2>/dev/null | grep -v -E '^(\./)?\.einsteinOS/theory\.md:' | cut -c1-160)
if [ -n "$hits" ]; then echo "credential-like strings in $MODE:"; echo "$hits" | sed -E 's/(gh[pousr]_|github_pat_)[A-Za-z0-9_]+/\1<redacted>/g; s#://[^:/@]+:[^@]+@#://<redacted>@#g'; bad=1; fi
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  while read -r name url _; do
    if echo "$url" | grep -q -E '://[^/@]+@'; then echo "remote '$name' embeds credentials in its URL"; bad=1; fi
  done < <(git remote -v)
fi
[ $bad -eq 0 ] && echo "no embedded credentials ($NFILES $MODE scanned)"
exit $bad
