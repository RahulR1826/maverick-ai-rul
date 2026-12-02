#!/usr/bin/env bash
# Phases 2-6 of the revision experiments, parallelised by SEED in TWO lanes (each
# lane owns disjoint seeds, so no two processes ever execute the same run).
# Five concurrent processes exhausted the 16 GB RAM / 8 GB GPU on 2026-12-02
# (MemoryError / CUDA OOM; those runs failed cleanly, wrote no metrics.json, and
# are simply re-run here).  Two lanes fit.  Accuracy results are identical to a
# sequential execution (deterministic runs); only per-run wall times of these
# phases are affected by GPU sharing, and they are not used for any timing claim
# (the timed fixed-compute sweep ran alone in phase 1).  The runner is resumable:
# completed runs (metrics.json present) are skipped.
# Optional first argument: PID of a phase-1 process to wait for.
set -u
cd "$(dirname "$0")/.."
P1=configs/fd001_protocol.json
P2=configs/fd002_protocol.json
PY=${PYTHON:-python}
LANE_A="42 2026 9001"
LANE_B="123 3407"
LOG=results/v2/logs
mkdir -p $LOG
TS=$(date +%Y%m%d_%H%M%S)

if [ "${1:-}" != "" ]; then
  echo "waiting for phase-1 process $1"
  while tasklist //FI "PID eq $1" 2>/dev/null | grep -q " $1 "; do sleep 30; done
fi
echo "start $(date)"

lanes() {  # $1 = label, rest = command (seeds appended per lane)
  local label=$1; shift
  "$@" --seeds $LANE_A > $LOG/par_${label}_A_$TS.out 2>&1 &
  sleep 3
  "$@" --seeds $LANE_B > $LOG/par_${label}_B_$TS.out 2>&1 &
  wait
}

# 2. validation-only tuning grid
lanes tuning $PY -m research.run --protocol $P1 --suite pooled_tuning
echo "phase 2 finished $(date)"

# 3. selection (validation only) and the tuned pooled baseline
$PY -m research.tuning --protocol $P1 || { echo "tuning selection refused; stopping"; exit 1; }
lanes tuned $PY -m research.run --protocol $P1 --suite pooled_tuning_final
echo "phase 3 finished $(date)"

# 4. FD001 heterogeneity
lanes het $PY -m research.run --protocol $P1 --suite heterogeneity
echo "phase 4 finished $(date)"

# 5. FD001+FD002 regime and FD002 baselines
lanes fd002 $PY -m research.run --protocol $P2 --suite operating_condition fd002_baseline
echo "phase 5 finished $(date)"

# 6. sequential sweep over everything (catches any run that failed) + outputs
$PY -m research.run --protocol $P1 $P2 --suite all_revision
$PY -m research.revision
echo "ALL DONE $(date)"
