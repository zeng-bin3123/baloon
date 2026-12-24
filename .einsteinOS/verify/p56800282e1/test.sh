#!/bin/bash
# Unit p56800282e1: the PLE reader against the reference contract, in io_thread and caller-thread modes:
# max_inflight 1..1024, table-fits-file check, page dedup counted in dedup_rows, 2-page reads for straddling rows,
# out-of-range rows as 90 zero bytes, unknown/collected tickets refused, 8-way round-robin row cache in whole sets,
# injected read delay (late_injected), 65536-sample latency ring, percentile = sorted[min(n-1, (size_t)(q(n-1)+0.5))];
# plus stress (prefill chunk, out-of-order collect, close with reads in flight) and mutation self-tests of the port.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="$ROOT/build_p568"
rc=0
run() {
  local b="$1" pat="$2" BIN="$OUT/$1" log
  [ -x "$BIN" ] || { echo "missing $BIN: run build.sh first"; rc=1; return; }
  log="$(mktemp)"
  (cd "$OUT" && timeout 600 "$BIN") >"$log" 2>&1; local r=$?
  echo "== $b =="; tail -5 "$log"
  if [ $r -ne 0 ] || grep -q "FAIL " "$log" || ! grep -q "$pat" "$log"; then echo "$b FAILED (exit $r)"; rc=1; fi
  rm -f "$log"
}
run test_k21_ple_reader "UNIT 21 TESTS PASSED"
run test_pk3_ple_reader "PLE READER TESTS PASSED"
run test_ud77 "UD77 TESTS PASSED"
run test_k39_ple "ple_reader_test: PASSED"
run test_k60_ple "port layer PASS"

echo "== mutation self-tests =="
HOSTCXX=""
for c in /usr/local/corex/bin/clang++ g++ clang++ c++; do
  if [ -x "$c" ] || command -v "$c" >/dev/null 2>&1; then HOSTCXX="$c"; break; fi
done
HF="-std=c++17 -O2 -w -pthread -Iinclude"
mutate() {
  local name="$1" expr="$2" M; M="$(mktemp -d)"
  cp -r include src tests "$M/"
  sed -i "$expr" "$M/src/ngram/ple_reader.cpp"
  if cmp -s src/ngram/ple_reader.cpp "$M/src/ngram/ple_reader.cpp"; then echo "mutation $name did not apply"; rc=1; rm -rf "$M"; return; fi
  if ! (cd "$M" && $HOSTCXX $HF tests/k21_ple_reader/test_ple_reader_theory.cpp src/ngram/ple_reader.cpp src/platform/direct_file.cpp src/platform/memory.cpp -o t) >/dev/null 2>&1; then
    echo "mutant $name failed to build"; rc=1; rm -rf "$M"; return; fi
  if (cd "$M" && timeout 120 ./t) >/dev/null 2>&1; then echo "MUTANT SURVIVED: $name"; rc=1; else echo "mutant $name detected"; fi
  rm -rf "$M"
}
mutate ring      's|LATENCY_RING = 65536;|LATENCY_RING = 32768;|'
mutate ways      's|WAYS = 8;|WAYS = 4;|'
mutate pct       's|(v.size() - 1) + 0.5)|(v.size() - 1))|'
mutate maxinfl   's|max_inflight > 1024|max_inflight > 2048|'
mutate fit       's|table_offset + n_rows \* (uint64_t) ROW_BYTES > impl_->file.size()|false|'
mutate zerofill  's|std::memset(dst, 0, ROW_BYTES);|std::memset(dst, 1, ROW_BYTES);|'
mutate dedup     's|++m.stats.dedup_rows;||'
mutate straddle  's|(at + ROW_BYTES - 1) / PAGE \* PAGE - first + PAGE|PAGE|'
mutate rr        's|next\[s\] = (uint8_t) ((w + 1) % WAYS);|next[s] = 0;|'
mutate delay     's|now_us() - inflight\[(uint32_t) got\[i\].tag\].issued_us < delay_us|false|'
mutate collect1  's|m.tickets.erase(t.id);||'
mutate used      's|if (keys\[s \* WAYS + w\] == EMPTY) ++used;|++used;|'
[ $rc -eq 0 ] && echo "ALL UNIT TESTS PASSED" || echo "UNIT TESTS FAILED"
exit $rc
