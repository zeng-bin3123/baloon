#!/usr/bin/env python3
"""Check a unit's port table: every row maps a reference name to the SAME name, really defined.

usage: port_check.py .einsteinOS/port/<unit>.tsv
A row fails when the local name differs from the reference name (an alias),
when the file does not exist, or when the name is not defined in the file:
functions/methods need a body ('name(...) ... {' or '= default'), macros a
#define, constants a declaration with an initializer.
"""
import re, sys

def defined(src, name, kind_hint):
    cls, _, base = name.rpartition("::")
    q = (re.escape(cls) + r"\s*::\s*" if cls else r"(?<![\w:])") + re.escape(base)
    if re.search(r"^\s*#\s*define\s+" + re.escape(base) + r"\b", src, re.M):
        return True
    if re.search(q + r"\s*\([^;{]*\)[^;{]*(\{|=\s*default)", src, re.S):
        return True
    if not cls and re.search(r"(?<![\w:])" + re.escape(base) + r"\s*(\[[^\]]*\])?\s*(=|\{)", src):
        return True
    return False

def main(path):
    bad = rows = 0
    for n, line in enumerate(open(path), 1):
        line = line.rstrip("\n")
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) != 4:
            print(f"{path}:{n}: expected 4 tab-separated columns"); bad += 1; continue
        rows += 1
        rfile, rname, lfile, lname = parts
        if rname != lname:
            print(f"{path}:{n}: alias {rname} -> {lname}"); bad += 1; continue
        try:
            src = open(lfile, errors="replace").read()
        except OSError:
            print(f"{path}:{n}: {lfile} missing"); bad += 1; continue
        if not defined(src, lname, None):
            print(f"{path}:{n}: {lname} not defined in {lfile}"); bad += 1
    print(f"port table {path}: {rows} rows, {bad} bad")
    return 1 if bad or rows == 0 else 0

if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
