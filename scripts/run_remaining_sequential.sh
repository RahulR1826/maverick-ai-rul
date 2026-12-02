#!/usr/bin/env bash
# All remaining revision runs in ONE sequential process (memory-safe on this laptop:
# two workers exhausted the Windows commit limit and crashed the machine).
# Resumable: complete runs are skipped. Then tuning selection, tuned baseline,
# the dedicated idle-GPU timing benchmark and the revision outputs.
set -u
cd "$(dirname "$0")/.."
P1=configs/fd001_protocol.json
P2=configs/fd002_protocol.json
PY=${PYTHON:-python}
LOG=results/v2/logs/sequential_$(date +%Y%m%d_%H%M%S).out
{
  $PY -m research.run --protocol $P1 $P2 --suite all_revision
  $PY -m research.tuning --protocol $P1
  $PY -m research.run --protocol $P1 --suite pooled_tuning_final
  $PY -m research.run --protocol $P1 --suite fixed_compute --seeds 42 --out results/v2_timing_revision
  $PY -m research.revision
  echo "SEQUENTIAL DRIVER DONE $(date)"
} > "$LOG" 2>&1
