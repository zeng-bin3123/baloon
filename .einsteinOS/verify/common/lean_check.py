#!/usr/bin/env python3
"""Compile Lean modules with a real Lean and audit the axioms of every theorem.

usage: lean_check.py LEAN_BIN file.lean [file.lean ...]
Fails (exit 1) when a module does not compile, declares no theorem, or any
theorem depends on sorryAx / Lean.ofReduceBool / Lean.trustCompiler or on an
axiom declared in the module itself. Missing Lean is a failure, never a skip.
"""
import os, re, subprocess, sys, tempfile

FORBIDDEN = {"sorryAx", "Lean.ofReduceBool", "Lean.ofReduceNat", "Lean.trustCompiler"}
ALLOWED = {"propext", "Classical.choice", "Quot.sound"}

def theorems(src):
    code = re.sub(r"/-.*?-/", "", src, flags=re.S)
    code = re.sub(r"--[^\n]*", "", code)
    names, ns = [], []
    for line in code.splitlines():
        m = re.match(r"\s*namespace\s+(\S+)", line)
        if m: ns.append(m.group(1)); continue
        m = re.match(r"\s*end\s+(\S+)", line)
        if m and ns and ns[-1] == m.group(1): ns.pop(); continue
        m = re.match(r"\s*(?:@\[[^\]]*\]\s*)?(?:private\s+|protected\s+)?(?:theorem|lemma)\s+([^\s:({\[]+)", line)
        if m: names.append(".".join(ns + [m.group(1)]))
    return names

def check(lean, path):
    src = open(path).read()
    thms = theorems(src)
    if not thms:
        return [f"{path}: no theorems"]
    audit = src + "\n" + "\n".join(f"#print axioms {t}" for t in thms) + "\n"
    with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False) as f:
        f.write(audit); tmp = f.name
    try:
        p = subprocess.run([lean, tmp], capture_output=True, text=True, timeout=300)
    finally:
        os.unlink(tmp)
    out = p.stdout + p.stderr
    errs = []
    if p.returncode != 0 or re.search(r":\d+:\d+: error", out):
        errs.append(f"{path}: does not compile\n" + "\n".join(out.splitlines()[:20]))
        return errs
    local_axioms = set(re.findall(r"^\s*axiom\s+(\S+)", src, flags=re.M))
    for t in thms:
        m = re.search(rf"'{re.escape(t)}' (?:depends on axioms: \[([^\]]*)\]|does not depend on any axioms)", out)
        if not m:
            errs.append(f"{path}: no axiom report for {t}"); continue
        axs = {a.strip() for a in (m.group(1) or "").split(",") if a.strip()}
        bad = (axs & FORBIDDEN) | {a for a in axs if a not in ALLOWED and a.split(".")[-1] in local_axioms}
        bad |= {a for a in axs if a not in ALLOWED and a not in FORBIDDEN and not a.startswith("Lean.")}
        if bad:
            errs.append(f"{path}: {t} depends on {sorted(bad)}")
    if not errs:
        print(f"{os.path.basename(path)}: {len(thms)} theorems compiled, axioms clean")
    return errs

def main():
    if len(sys.argv) < 3:
        print(__doc__); return 2
    lean = sys.argv[1]
    if not (os.path.isfile(lean) and os.access(lean, os.X_OK)):
        print(f"lean not found at '{lean}' - cannot verify proofs"); return 1
    errs = []
    for p in sys.argv[2:]:
        errs += check(lean, p)
    for e in errs: print("FAIL", e)
    return 1 if errs else 0

if __name__ == "__main__":
    sys.exit(main())
