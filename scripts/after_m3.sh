#!/usr/bin/env bash
# Runs after encore-m23 finishes: replay+SASRec blend, then the combined report.
set -euo pipefail
cd "$(dirname "$0")/.."
while systemctl --user is-active --quiet encore-m23; do sleep 60; done
export POLARS_MAX_THREADS=6 PYTHONUNBUFFERED=1 MALLOC_ARENA_MAX=2
exec >> logs/m3b.log 2>&1
[ -f reports/m3/listens/test_sasrec_s0.json ] || { echo "M3 did not finish; not blending"; exit 1; }
.venv-gpu/bin/python scripts/run_m3_blend.py
.venv-gpu/bin/python scripts/report.py > /dev/null
echo "$(date +%T) after_m3 done"
