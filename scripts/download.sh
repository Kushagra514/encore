#!/usr/bin/env bash
# Download the Yambda-50M flat event files (~380 MB) into data/raw/yambda/.
set -euo pipefail
cd "$(dirname "$0")/.."
BASE=https://huggingface.co/datasets/yandex/yambda/resolve/main
OUT=data/raw/yambda/flat/50m
mkdir -p "$OUT"
for f in listens likes dislikes unlikes undislikes; do
  if [ -s "$OUT/$f.parquet" ]; then echo "have $f"; continue; fi
  curl -fSL --retry 3 -o "$OUT/$f.parquet.part" "$BASE/flat/50m/$f.parquet"
  mv "$OUT/$f.parquet.part" "$OUT/$f.parquet"
done
ls -la "$OUT"
