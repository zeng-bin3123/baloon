#!/bin/bash
# Unit pfd5ae1e7e0: platform implementation invariants + mutation self-tests (port table checked by kernel).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="${BALOON_TEST_DIR:-/tmp/baloon_unit_pfd5a_test}"
rm -rf "$OUT"; mkdir -p "$OUT"
CXX=""
for c in /usr/local/corex/bin/clang++ g++ clang++ c++; do
  if [ -x "$c" ] || command -v "$c" >/dev/null 2>&1; then CXX="$c"; break; fi
done
[ -n "$CXX" ] || { echo "no C++ compiler"; exit 2; }
F="-std=c++17 -O1 -Wall -Wextra -ffp-contract=off -pthread"
rc=0

build_run() {  # build_run <root> <outdir>
  mkdir -p "$2/run"
  $CXX $F -I"$1/include" "$1/tests/k34_platform_impl/test_platform_impl.cpp" "$1/src/platform/direct_file.cpp" "$1/src/platform/memory.cpp" \
      -o "$2/t34" 2>"$OUT/cc.log" || return 2
  (cd "$2/run" && timeout 120 "$2/t34" >"$OUT/run.log" 2>&1)
}
echo "== unit 34 test =="
mkdir -p "$OUT/base"
build_run "$ROOT" "$OUT/base" || { cat "$OUT/cc.log"; tail -30 "$OUT/run.log"; rc=1; }
tail -2 "$OUT/run.log"
grep -q "UNIT 34 TESTS PASSED" "$OUT/run.log" || rc=1

echo "== mutation self-tests (each mutant must be caught) =="
mutant() {  # mutant <name> <file> <old> <new>
  local name="$1" file="$2" old="$3" new="$4"
  rm -rf "$OUT/m"; mkdir -p "$OUT/m/o"; cp -r include src tests "$OUT/m/"
  python3 - "$OUT/m/$file" "$old" "$new" <<'PY' || { echo "mutant $name: pattern not found"; rc=1; return; }
import sys
p, old, new = sys.argv[1:4]
s = open(p).read()
if old not in s: sys.exit(1)
open(p, "w").write(s.replace(old, new, 1))
PY
  if build_run "$OUT/m" "$OUT/m/o"; then echo "mutant $name SURVIVED"; rc=1; else echo "mutant $name killed"; fi
}
D=src/platform/direct_file.cpp
M=src/platform/memory.cpp
mutant nullok    $M "if (!resident::valid_range(p, n)) { r.err = EINVAL; return r; }" "if (false) { r.err = EINVAL; return r; }"
mutant zerofail  $M "if (n == 0) { r.ok = true; return r; }" "if (n == 0) { r.ok = false; return r; }"
mutant lockbytes $M "r.ok = true; r.bytes = n;" "r.ok = true; r.bytes = 0;"
mutant unlockswap $M "const int rc = lock ? ::mlock(p, (size_t)n) : ::munlock(p, (size_t)n);" "const int rc = ::mlock(p, (size_t)n);"

[ "$rc" = 0 ] && echo "ALL TESTS PASSED" || echo "TESTS FAILED"
exit $rc
