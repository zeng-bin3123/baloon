#!/bin/bash
# Unit u71db141952 (RefTokenizerBpe, VisionBuildConfig, VisionEncoderProtocol):
# compiles the vision tool and header checks to verify port definitions.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
COREX=/usr/local/corex
CLANG="$COREX/bin/clang++"
[ -x "$CLANG" ] || { echo "corex clang++ not found at $CLANG"; exit 2; }
OUT="$ROOT/build"; mkdir -p "$OUT"
OBJ="$(mktemp -d)"; trap 'rm -rf "$OBJ"' EXIT
HF="-std=c++17 -O2 -Wall -Wextra -Iinclude"
echo "== unit u71db141952 build =="
printf '#include "baloon/vision_encoder_protocol.hpp"\nint main(){baloon::vision_enc::Command c=baloon::vision_enc::parse_enc("a b");return c.ok?0:1;}\n' > "$OBJ/proto.cpp"
"$CLANG" $HF -o "$OBJ/proto" "$OBJ/proto.cpp"
printf '#include "baloon/vision_build_config.hpp"\nint main(){baloon::vision_cfg::Options o;auto s=baloon::vision_cfg::configure(o);return s.native?0:1;}\n' > "$OBJ/cfg.cpp"
"$CLANG" $HF -o "$OBJ/cfg" "$OBJ/cfg.cpp"
printf '#include "baloon/byte_level_bpe_tokenizer.hpp"\nint main(){return baloon::bpe::printable(65)?0:1;}\n' > "$OBJ/bpe.cpp"
"$CLANG" $HF -o "$OBJ/bpe" "$OBJ/bpe.cpp"
"$CLANG" $HF -o "$OUT/vision_tool_u71db" src/tools/vision_tool.cpp
echo "build ok"
