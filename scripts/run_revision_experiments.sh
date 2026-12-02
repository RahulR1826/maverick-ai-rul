#!/usr/bin/env bash
# Full reviewer-revision experiment sequence (sequential on one GPU, resumable:
# completed runs are skipped, so the script can simply be re-launched).
# Usage (from the repository root):  bash scripts/run_revision_experiments.sh
set -u
P1=configs/fd001_protocol.json
P2=configs/fd002_protocol.json
PY=${PYTHON:-python}

# 1. K=1 interpretation controls and the fixed-compute communication sweep (TCP loopback)
$PY -m research.run --protocol $P1 --suite ablations fixed_compute
# 2. validation-only tuning grid of the pooled baseline, then the selection (no test data)
$PY -m research.run --protocol $P1 --suite pooled_tuning
$PY -m research.tuning --protocol $P1
# 3. the tuned pooled baseline (test set evaluated once, 5 seeds)
$PY -m research.run --protocol $P1 --suite pooled_tuning_final
# 4. FD001 label / quantity heterogeneity (FedAvg and local-only)
$PY -m research.run --protocol $P1 --suite heterogeneity
# 5. FD001+FD002 operating-regime heterogeneity and FD002 baselines
$PY -m research.run --protocol $P2 --suite operating_condition fd002_baseline
# 6. tables, figures and reports
$PY -m research.revision
