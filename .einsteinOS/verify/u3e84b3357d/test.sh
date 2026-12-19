#!/bin/bash
# Unit u3e84b3357d tests: port table (11 rows, each name defined in the file it names),
# the GgufHeaderParsing host test, and mutation self-tests proving the test catches regressions.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
COREX=/usr/local/corex
CLANG="$COREX/bin/clang++"
HOSTCXX=""
for c in "$CLANG" g++ clang++ c++; do
  if [ -x "$c" ] || command -v "$c" >/dev/null 2>&1; then HOSTCXX="$c"; break; fi
done
[ -n "$HOSTCXX" ] || { echo "no C++ compiler found"; exit 2; }
# HFLAGS: for the canonical host-test build (include/ first, as in production).
HFLAGS="-std=c++17 -O2 -Wall -Wextra -ffp-contract=off -pthread -Iinclude -Itests"
# MUTFLAGS: for mutant builds — deliberately no -Iinclude so -I"$m/include" wins.
MUTFLAGS="-std=c++17 -O2 -ffp-contract=off -pthread"
OUT="${BALOON_TEST_DIR:-/tmp/baloon_unit_u3e84_test}"
rm -rf "$OUT"; mkdir -p "$OUT"
rc=0

echo "== port table =="
python3 - <<'PY' || rc=1
import re, sys
tsv = [l.rstrip('\n').split('\t') for l in open('.einsteinOS/port/u3e84b3357d.tsv') if l.strip()]
if len(tsv) != 11:
    print('expected 11 rows, got', len(tsv)); sys.exit(1)
bad = 0
for r in tsv:
    if len(r) != 4:
        print('bad row', r); bad += 1; continue
    try:
        t = open(r[2]).read()
    except OSError:
        print('missing file', r[2]); bad += 1; continue
    if not re.search(r'(?<![A-Za-z0-9_])' + re.escape(r[3]) + r'(?![A-Za-z0-9_])', t):
        print('name not defined', r); bad += 1
print('port rows checked:', len(tsv), 'bad:', bad)
sys.exit(1 if bad else 0)
PY

echo "== host test (GgufHeaderParsing theory invariants) =="
$HOSTCXX $HFLAGS tests/u3e84_gguf_header/test_gguf_header.cpp -o "$OUT/test_u3e84_gguf_header" 2>"$OUT/hcc.log" || { cat "$OUT/hcc.log"; rc=1; }
timeout 300 "$OUT/test_u3e84_gguf_header" > "$OUT/host.log" 2>&1; r=$?
tail -5 "$OUT/host.log"
grep -q "U3E84 GGUF HEADER TESTS PASSED" "$OUT/host.log" || { echo "host test failed (exit $r)"; rc=1; }

echo "== mutation self-tests =="
# IMPORTANT: mutant() compiles with -I"$m/include" FIRST (using MUTFLAGS which has no -Iinclude),
# so the mutated header is guaranteed to be picked up instead of the original.
mutant() {
  local name="$1" file="$2" old="$3" new="$4"
  local m="$OUT/m_$name"
  rm -rf "$m"; mkdir -p "$m"; cp -r include "$m/"
  python3 - "$m/$file" "$old" "$new" <<'PY' || { echo "mutant $name: pattern not found"; rc=1; return; }
import sys
p, old, new = sys.argv[1:4]
s = open(p).read()
if old not in s: sys.exit(1)
open(p, "w").write(s.replace(old, new, 1))
PY
  $HOSTCXX $MUTFLAGS -I"$m/include" -Itests tests/u3e84_gguf_header/test_gguf_header.cpp -o "$m/t" 2>/dev/null \
    || { echo "mutant $name: compile fail (ok)"; return; }
  if timeout 60 "$m/t" >/dev/null 2>&1; then echo "mutant $name SURVIVED"; rc=1; else echo "mutant $name killed"; fi
}
# 1. Q2_0 block geometry: 18 bytes → 16 bytes; test checks .by == 18
mutant q2_geom    "include/baloon/gguf_reader.hpp" \
  "case 42: return {64, 18};" \
  "case 42: return {64, 16};"
# 2. architecture guard string: "qwen4exp" → "qwen4ex";
#    test checks std::string(kGuardArch) == "qwen4exp" and that exact-arch match works
mutant guard_arch "include/baloon/gguf_reader.hpp" \
  'constexpr const char* kGuardArch = "qwen4exp";' \
  'constexpr const char* kGuardArch = "qwen4ex";'
# 3. expert count constant: 512 → 256; test checks kGuardExperts == 512
mutant guard_exp  "include/baloon/gguf_reader.hpp" \
  "kGuardExperts = 512, kGuardTopK = 10" \
  "kGuardExperts = 256, kGuardTopK = 10"
# 4. sign extension: remove sign-extend; I8(0xFF) should give i==-1, without it gives i==255
mutant sign_ext   "include/baloon/gguf_reader.hpp" \
  "(int64_t)((raw ^ sign) - sign)" \
  "(int64_t)raw"
# 5. bool check: remove c.ok=false; bool value 2 should set ok=false
mutant bool_check "include/baloon/gguf_reader.hpp" \
  "if (r > 1) c.ok = false;" \
  "if (false) c.ok = false;"

[ "$rc" = 0 ] && echo "ALL TESTS PASSED" || echo "TESTS FAILED"
exit $rc
