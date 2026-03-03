#!/usr/bin/env bash
# compile.sh – timed wrapper around utils/compile.py
# Usage: TORCH_CUDA_ARCH_LIST=9.0 bash utils/compile.sh

set -e

START=$(python3 -c "import time; print(time.time())")

python3 -m utils.compile
EXIT_CODE=$?

END=$(python3 -c "import time; print(time.time())")
ELAPSED=$(python3 -c "print(f'{${END} - ${START}:.2f}')" 2>/dev/null || echo "?")

echo "[TIME] Compilation took ${ELAPSED}s"
exit $EXIT_CODE
