#!/usr/bin/env bash
# Milestones 2 and 3 in sequence (every step resumable; rerun the same command after a crash).
#   systemd-run --user --unit=encore-m23 -p MemoryHigh=5G -p MemoryMax=6G -p MemorySwapMax=0 \
#     --working-directory=$HOME/encore scripts/queue_m2_m3.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export POLARS_MAX_THREADS=6 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2 PYTHONUNBUFFERED=1
exec >> logs/m23.log 2>&1
echo "$(date +%T) start"
.venv/bin/python scripts/run_m2.py --part als
.venv-gpu/bin/python scripts/run_m2.py --part ease
.venv-gpu/bin/python scripts/run_m2.py --part blend
.venv-gpu/bin/python scripts/run_m3.py --tasks listens likes
.venv-gpu/bin/python scripts/report.py > /dev/null
echo "$(date +%T) all done"
