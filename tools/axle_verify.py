#!/usr/bin/env python3
"""Verify Lean files through Axle (verify_proof) from a machine that can reach it.

Credentials are read from the environment of whoever runs this script and are never
stored in the repo: AXLE_COOKIE, AXLE_CSRF.
Usage: AXLE_COOKIE=... AXLE_CSRF=... python3 tools/axle_verify.py lean/u0f4c/*.lean
       python3 tools/axle_verify.py --stmt-only FILE   # print the sorry'd statement, no network
"""
import json, os, re, sys, urllib.request

URL = "https://axle.axiommath.ai/api/v1/verify_proof"
DECL = re.compile(r"^(?:@\[[^\]]*\]\s*)?(?:private\s+|protected\s+)?(theorem|lemma|example)\b")
TOP = re.compile(r"^(/--|/-!|--|@\[|def |theorem |lemma |example |abbrev |instance |structure |inductive |namespace |end |section |open |set_option |variable |noncomputable |private |protected |#)")

def statement(src: str) -> str:
    """Replace the proof of every top-level theorem with `sorry`, keeping all defs verbatim."""
    lines, out, i = src.split("\n"), [], 0
    while i < len(lines):
        if not DECL.match(lines[i]):
            out.append(lines[i]); i += 1; continue
        j = i + 1
        while j < len(lines) and not (lines[j] and not lines[j][0].isspace() and TOP.match(lines[j])):
            j += 1
        block = "\n".join(lines[i:j]).rstrip()
        k = block.find(":=")
        out.append((block[:k] + ":= by sorry") if k >= 0 else block)
        out.extend([""] * 1)
        i = j
    return "\n".join(out)

def verify(path: str) -> bool:
    src = open(path).read()
    if "native_decide" in src:
        print(f"{path}: native_decide (Axle refuses it)"); return False
    body = json.dumps({"formal_statement": statement(src), "content": src, "ignore_imports": True,
                       "environment": "lean-4.35.0", "timeout_seconds": 120}).encode()
    req = urllib.request.Request(URL, data=body, method="POST", headers={
        "content-type": "application/json", "cookie": os.environ["AXLE_COOKIE"],
        "x-browser-api-csrf": os.environ["AXLE_CSRF"], "x-request-source": "web",
        "origin": "https://axle.axiommath.ai"})
    with urllib.request.urlopen(req, timeout=180) as r:
        res = json.load(r)
    ok = bool(res.get("okay"))
    print(f"{path}: okay={ok} total_ms={res.get('timings', {}).get('total_ms')}")
    if not ok:
        print(json.dumps(res, ensure_ascii=False)[:2000])
    return ok

if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--stmt-only":
        print(statement(open(args[1]).read())); sys.exit(0)
    sys.exit(0 if all([verify(p) for p in args]) else 1)
