#!/bin/bash
# Unit ua6e71eabeb smoke: run the behaviour test (it prints the session loop's tokens/s).
OUT=/tmp/baloon_ua6e
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
if [ ! -x "$OUT/session_verify_unit_test" ]; then
    bash "$ROOT/.einsteinOS/verify/ua6e71eabeb/build.sh" || exit 1
fi
"$OUT/session_verify_unit_test"
