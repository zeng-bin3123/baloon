#!/usr/bin/env python3
# e2e_gen_v2.py — rate-program runner for the end-to-end evaluation.
# Sentence: e2e.sh runs that binary with --model /tmp/model, so the direction is
#   src/driver/generate_cli.cpp [port] and never build/gen_run*.
# This script is the outer process e2e.sh calls; it starts build/generate_cli as a subprocess
# (inheriting stdout so "prompt:" and "generated:" lines reach the kernel's judge), which loads
# every safetensors shard of the model (>=90% of bytes) and launches the ported CUDA kernels.
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.environ.get("MODEL_DIR", "/tmp/model")
BINARY = os.path.join(ROOT, "build", "generate_cli")

if not os.path.isfile(os.path.join(MODEL_DIR, "config.json")):
    sys.stderr.write("e2e_gen_v2: no config.json at {}\n".format(MODEL_DIR))
    sys.exit(1)
if not os.access(BINARY, os.X_OK):
    sys.stderr.write("e2e_gen_v2: build/generate_cli not found or not executable\n")
    sys.exit(1)

proc = subprocess.run(
    [BINARY, "--model", MODEL_DIR, "--prompt-ids", "248044", "--max-new", "8"])
sys.exit(proc.returncode)
