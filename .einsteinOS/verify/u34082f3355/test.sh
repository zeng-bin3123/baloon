#!/bin/bash
# Unit u34082f3355: port table (51 rows, each name defined in the file it names), HalfPrecisionBitConversion +
# BlockDequantization host test, the GPU test (opens /dev/iluvatar*: device conversions, kv_q8 append/gather,
# shared expert, moe_combine), and mutation self-tests proving both tests can fail.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
OUT="${BALOON_TEST_DIR:-/tmp/baloon_unit_u3408_test}"
rm -rf "$OUT"; mkdir -p "$OUT"
COREX=/usr/local/corex
CLANG="$COREX/bin/clang++"
[ -x "$CLANG" ] || { echo "corex toolchain missing at $CLANG"; exit 2; }
HOSTCXX="$CLANG"
HFLAGS="-std=c++17 -O2 -Wall -Wextra -ffp-contract=off -pthread"
CUFLAGS="-x cuda --cuda-gpu-arch=ivcore10 --cuda-path=$COREX -std=c++17 -D__ILUVATAR__ -I$COREX/include -Isrc -Itests -O2"
rc=0

echo "== port table =="
python3 - <<'PY' || rc=1
import re, sys
rows = [l.rstrip("\n").split("\t") for l in open(".einsteinOS/port/u34082f3355.tsv") if l.strip()]
bad = 0
for r in rows:
    if len(r) != 4: print("bad row", r); bad += 1; continue
    ref, name, f, m = r
    s = open(f).read()
    short = re.escape(m.split("::")[-1])
    ok = re.search(r"(#\s*define\s+%s\b|\b%s\s*[\(\[=;{]|using\s+%s\b)" % (short, short, short), s) is not None
    if "::" in m: ok = ok and m in s
    if not ok: print("not defined:", ref, name, "->", f, m); bad += 1
print(len(rows), "rows,", bad, "missing")
sys.exit(1 if bad or len(rows) != 51 else 0)
PY

host_run() {  # host_run <root> <dir>
  mkdir -p "$2"
  $HOSTCXX $HFLAGS -I"$1/include" tests/u3408_halfdeq/test_u3408.cpp -o "$2/th" 2>"$OUT/hcc.log" || return 2
  timeout 300 "$2/th" >"$OUT/host.log" 2>&1
}
gpu_run() {   # gpu_run <root> <dir>
  mkdir -p "$2"
  "$CLANG" $CUFLAGS -I"$1/include" -c "$1/src/kernels/cuda/kv_q8.cu" -o "$2/kv.o" 2>"$OUT/gcc.log" || return 2
  "$CLANG" $CUFLAGS -I"$1/include" -I"$1/src/kernels/gpu" -c "$1/src/kernels/gpu/shared_expert_k.cu" -o "$2/se.o" 2>>"$OUT/gcc.log" || return 2
  "$CLANG" $CUFLAGS -I"$1/include" -c tests/u3408_gpu/test_u3408_gpu.cu -o "$2/t.o" 2>>"$OUT/gcc.log" || return 2
  "$CLANG" "$2/t.o" "$2/kv.o" "$2/se.o" -o "$2/tg" -L"$COREX/lib64" -lcudart -lpthread 2>>"$OUT/gcc.log" || return 2
  timeout 300 "$2/tg" >"$OUT/gpu.log" 2>&1
}

echo "== host test (HalfPrecisionBitConversion + BlockDequantization) =="
host_run "$ROOT" "$OUT/base" || { cat "$OUT/hcc.log"; rc=1; }
tail -5 "$OUT/host.log"; grep -q "U3408 HOST TESTS PASSED" "$OUT/host.log" || rc=1

echo "== GPU test =="
ls /dev | grep -E '^(iluvatar|nvidia)[0-9]+$' || { echo "no GPU device node"; rc=1; }
gpu_run "$ROOT" "$OUT/gbase" || { cat "$OUT/gcc.log"; rc=1; }
tail -5 "$OUT/gpu.log"; grep -q "U3408 GPU TESTS PASSED" "$OUT/gpu.log" || rc=1

echo "== mutation self-tests (each mutant must be caught) =="
mutant() {  # mutant <host|gpu> <name> <file> <old> <new>
  local kind="$1" name="$2" file="$3" old="$4" new="$5" m="$OUT/m"
  rm -rf "$m"; mkdir -p "$m"; cp -r include src "$m/"
  python3 - "$m/$file" "$old" "$new" <<'PY' || { echo "mutant $name: pattern not found"; rc=1; return; }
import sys
p, old, new = sys.argv[1:4]
s = open(p).read()
if old not in s: sys.exit(1)
open(p, "w").write(s.replace(old, new, 1))
PY
  if [ "$kind" = host ]; then r=host_run; else r=gpu_run; fi
  if $r "$m" "$m/o"; then echo "mutant $name SURVIVED"; rc=1; else echo "mutant $name killed"; fi
}
mutant host f16tie   include/baloon/f16_bits.hpp "return rne_round(h, rem, 4096u);" "return h + (rem >= 4096u ? 1u : 0u);"
mutant host bf16bit  include/baloon/f16_bits.hpp "(i + ((i >> 16) & 1u) + 0x7FFFu) >> 16" "(i + ((i >> 15) & 1u) + 0x7FFFu) >> 16"
mutant host subnorm  include/baloon/f16_bits.hpp "((113u - s) << 23)" "((112u - s) << 23)"
mutant host overflow include/baloon/f16_bits.hpp "if (e >= 31) return (uint16_t)(sign + 31744u);" "if (e >= 32) return (uint16_t)(sign + 31744u);"
mutant host readu16  include/baloon/artifact_dequant.hpp "(uint16_t)(p[0] | (p[1] << 8))" "(uint16_t)(p[1] | (p[0] << 8))"
mutant host iq4tbl   include/baloon/artifact_dequant.hpp "-10, 1, 13" "-10, 2, 13"
mutant host iq4hi    include/baloon/artifact_dequant.hpp "kvalues_iq4nl[b[2 + j] >> 4]" "kvalues_iq4nl[b[2 + j] & 0xF]"
mutant host q8sign   include/baloon/artifact_dequant.hpp "(float)(int8_t)b[2 + j]" "(float)b[2 + j]"
mutant host bf16f    include/baloon/artifact_dequant.hpp "y[i] = bf16_to_fp32(read_u16(src + 2 * i));" "y[i] = fp16_to_fp32(read_u16(src + 2 * i));"
mutant gpu  kvscale  src/kernels/cuda/kv_q8.cu "amax / 127.f" "amax / 128.f"
mutant gpu  kvclamp  src/kernels/cuda/kv_q8.cu "q = q < -127 ? -127" "q = q < -128 ? -128"
mutant gpu  kvunmap  src/kernels/cuda/kv_q8.cu "o[0] = o[1] = o[2] = o[3] = 0.f; return;" "return;"
mutant gpu  sef16    src/kernels/gpu/shared_expert_k.cu "if (i < n) x[i] = kgc::f16_to_f(kgc::f_to_f16(x[i]));" "if (i < n) x[i] = x[i];"
mutant gpu  segate   src/kernels/gpu/shared_expert_k.cu "g[blockIdx.x] = 1.0f / (1.0f + expf(-t));" "g[blockIdx.x] = 1.0f;"
mutant gpu  combine  src/kernels/gpu/shared_expert_k.cu "if (has_shared) acc += shared[j];" ""

[ "$rc" = 0 ] && echo "ALL TESTS PASSED" || echo "TESTS FAILED"
exit $rc
