#!/usr/bin/env python3
"""Reject Lean modules that are copied from the theory instead of written.

usage: copy_check.py THEORY.md MAX_FRACTION file.lean [...]
Counts the substantive lines of each module (not blank, not a comment, not a
bare keyword like 'end X' / 'namespace X' / 'by') that appear verbatim in the
theory. Shared theorem statements are expected; a module above MAX_FRACTION
copied lines fails.
"""
import re, sys

TRIVIAL = re.compile(r"^(end|namespace|section|open|variable|by|import|set_option)\b|^[-/*\s]*$")

def main(theory, maxf, files):
    t = {l.strip() for l in open(theory).read().splitlines()}
    bad = 0
    for p in files:
        src = re.sub(r"/-.*?-/", "", open(p).read(), flags=re.S)
        lines = [l.strip() for l in src.splitlines()]
        lines = [l for l in lines if l and not l.startswith("--") and not TRIVIAL.match(l)]
        if not lines:
            print(f"FAIL {p}: empty"); bad += 1; continue
        hit = sum(1 for l in lines if l in t)
        f = hit / len(lines)
        tag = "FAIL" if f > maxf else "ok"
        print(f"{tag} {p}: {hit}/{len(lines)} substantive lines verbatim in theory ({f:.0%}, limit {maxf:.0%})")
        bad += f > maxf
    return 1 if bad else 0

if __name__ == "__main__":
    sys.exit(main(sys.argv[1], float(sys.argv[2]), sys.argv[3:]))
