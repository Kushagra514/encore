#!/usr/bin/env bash
# Wait until no other heavy job is running on this laptop, then run milestone 1 (resumable).
# Launch with:
#   systemd-run --user --unit=encore-m1 -p MemoryHigh=5G -p MemoryMax=6G -p MemorySwapMax=0 \
#     --working-directory=$HOME/encore scripts/queue_m1.sh
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
while systemctl --user is-active --quiet downshift-pipeline; do
  echo "$(date +%T) waiting for downshift-pipeline to finish" >> logs/m1.log
  sleep 120
done
export POLARS_MAX_THREADS=6 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=2 PYTHONUNBUFFERED=1
echo "$(date +%T) starting milestone 1" >> logs/m1.log
exec .venv/bin/python scripts/run_m1.py >> logs/m1.log 2>&1
