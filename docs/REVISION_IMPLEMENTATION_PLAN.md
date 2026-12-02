# NICEDT-2027 reviewer revision: implementation plan (Phase 1 audit)

Paper 429, *Federated Learning for Aircraft Engine Prognostics: An Analysis of Accuracy, Communication, and Data
Heterogeneity Trade-offs*. Audit date 2026-12-02. This plan was written before any change to the code. The
status of each item after implementation is in [`REVIEWER_REVISION_STATUS.md`](REVIEWER_REVISION_STATUS.md).

## 1. Architecture as found

| Layer | Files | Role |
|---|---|---|
| Protocol | `configs/fd001_protocol.json` | base config + 13 experiments, grids, suites, seed lists (primary `[42, 123, 2026, 3407, 9001]`) |
| Config expansion | `research/config.py` | experiment x grid x seed; content-addressed run id `<method>-<sha1(resolved config)[:10]>-s<seed>`; de-duplication of identical configs |
| Data | `research/data.py` | FD001 loading, piece-wise RUL (cap 125), engine-level 90/10 split (seed 42), MinMax fitted on training engines, 30-cycle windows, last-window test set |
| Partitions | `research/partition.py` | `iid_window`, `dirichlet_window` (label + quantity skew), `engine` (whole-engine ownership); completeness asserted |
| Training | `research/trainer.py` | centralized / local-only (`train_single`) and FedAvg (`run_fedavg`, sequential in-process, fresh Adam per client per round) |
| Communication | `research/comm.py` | serialized-payload ESTIMATE `2 K R S` (Flower `ndarray_to_bytes` format); no network |
| Runner | `research/run.py` | resumable (`metrics.json` = done), `--force` renames, `--dry-run`, `--smoke`, failures.jsonl, environment + git commit |
| Outputs | `research/aggregate.py`, `plots.py`, `report.py`, `paper_tables.py`, `verify_phase2.py` | tables / figures / report for `results/v2` |
| Results | `results/v2/runs/` (100 run directories), `results/v2/tables`, `figures`, `paper_tables` | manuscript v1 numbers; git-tracked |
| Legacy | `run_experiments.py`, `main.py`, `training/`, `federated/`, `datasets/`, `results/*` outside `v2/` | pre-v2 Flower pipeline; NOT the source of the manuscript numbers; left untouched |

Entry points that produced the manuscript: `python -m research.run --suite essential|sweeps|ablation`, then
`research.aggregate` -> `plots` -> `report` -> `paper_tables`.

Tests: `tests/test_data_partition.py`, `test_config_comm_aggregate.py`, `test_metrics.py`, `test_conformal.py`,
`test_api.py` (49 tests, all passing before the revision).

Provenance snapshot taken before any change (`docs/provenance/`): SHA-256 of all 639 files under `results/v2`,
the content hashes of all 27 original resolved configurations, and the SHA-256 of the preprocessed FD001 arrays.
Three historical runs (seed 42: centralized, FedAvg-IID, K=1) were re-executed with the modified code into a scratch
directory and reproduced bit-for-bit.

## 2. Reviewer requests vs existing support

| Request (source) | Existing support | Missing |
|---|---|---|
| Tuned / step-matched pooled baseline (R1.1) | budget-matched untuned baseline; legacy ES reference | validation-only tuning grid, selection, tuned retraining |
| Consistent K=1 interpretation (R1.1) | K=1 FedAvg (reset each round) | pooled+reset control, K=1 persist, K=5 persist (2x2 design) |
| Genuinely heterogeneous setting (R1.2, R3.3-4) | FD001 only; Dirichlet confounds label + quantity | FD002 preprocessing (condition-aware), operating-regime clients, label-only and quantity-only partitions, local-only for every heterogeneous setting, client-level metrics |
| More seeds / paired statistics (R1.3, R3.3) | 5 seeds, paired sign-flip p, wins | t-intervals, a single statistics report; **the authors keep 5 seeds (decision): power limitation documented, not fixed** |
| Fixed-compute communication sweep (R1.4) | round sweep changes total compute | R x E = 100 sweep; optimizer-reset confound control |
| Minor: checkpoint-policy mixing, 1.3 MB, "original protocol", repo link (R1.5) | selected and final both stored | consistent tables with both columns; corrected raw-data size; documented legacy ES protocol |
| Measured communication (R3.4-5) | analytical payload estimate | real TCP loopback transport with byte counting at socket boundaries |
| Advanced FL algorithms (R3.5) | none | **out of scope by decision C**: documented as future work |

Key audit findings that shaped the design:

1. **FD002 condition structure.** Every FD002 engine visits all six operating conditions (7-31 % of its cycles each,
   checked on the data). Client-level operating-condition skew is therefore impossible between FD002 clients that
   own whole engines. The scientifically valid alternative is clients owning whole engines from FD001 (one condition)
   and FD002 (six conditions); both subsets have the same single fault mode (HPC degradation).
2. **The 1.3 MB statement.** `run.py` computed `raw_train_rows x (features + 1) x 4 = 18,240 x 18 x 4 =
   1,313,280 B`: the un-windowed per-cycle table, not the 15,630 windows (31,885,200 B of features + 62,520 B of
   labels).
3. **Config-hash stability.** Any new key in the protocol `base` would change the hash of every original run and
   orphan the historical results; all new options are therefore opt-in via experiment overrides only.
4. **Checkpoint directory.** `run.py` wrote checkpoints to `checkpoints/v2` even with `--out` pointing elsewhere;
   a scratch run could overwrite historical checkpoints. Fixed.

## 3. Files

Modified: `research/config.py`, `research/data.py`, `research/partition.py`, `research/trainer.py`,
`research/run.py`, `research/aggregate.py` (skips validation-only / unresolved experiments),
`configs/fd001_protocol.json` (new experiments and suites appended; original entries unchanged except suite labels
and the legacy description), `requirements.txt`, `README.md`.

Created: `configs/fd002_protocol.json`, `research/transport.py`, `research/tuning.py`, `research/stats.py`,
`research/revision.py`, `scripts/run_revision_experiments.sh`, `tests/test_revision.py`, `docs/provenance/*`,
this file, `docs/REVIEWER_REVISION_STATUS.md`.

## 4. Experiment matrix (5 seeds each)

| Suite | Experiment | Grid | Runs |
|---|---|---|---|
| `pooled_tuning` | `pooled_tuning_grid` (validation only) | lr {3e-4, 1e-3, 3e-3} x wd {1e-5, 1e-4, 1e-3} x batch {128, 256} x schedule {constant, cosine} | 180 |
| `pooled_tuning_final` | `centralized_tuned` | selected point | 5 |
| `ablations` | `centralized_optreset`, `ablation_fedavg_k1_persist` (+ existing `ablation_fedavg_k1`) | - | 10 |
| `fixed_compute`, `communication` | `fixed_compute_reset`, `fixed_compute_persist` (TCP loopback) | (R, E) in (5,20) (10,10) (20,5) (25,4) (50,2) (100,1) | 60 |
| `heterogeneity` (FD001) | `fedavg/local_quantity_matched`, `fedavg/local_dirichlet_balanced`, `local_dirichlet` (+ existing `fedavg_dirichlet`) | alpha {1.0, 0.5, 0.1} | 75 |
| `operating_condition` | `regime_centralized`, `regime_fedavg`, `regime_local` (FD001+FD002, K=6, 30 engines per client) | purity {0.5, 0.8, 1.0} | 35 |
| `fd002_baseline` | `fd002_centralized`, `fd002_fedavg_engine`, `fd002_local_engine` | - | 15 |
| | | **total new** | **380** |

Controlled comparisons: label-only vs quantity-only vs label+quantity at equal alpha (same seed); regime purity
varies the operating-regime mix with engine ownership and engines per client fixed; persist vs reset at each R of
the fixed-compute sweep; {K=1, K=5} x {reset, persist}.

## 5. Risks and dependencies

- GPU time: about 50-100 s per run, about 8 h in total on one RTX 4060 laptop GPU, run sequentially and resumably.
- `centralized_tuned` depends on the complete tuning grid; `research.tuning` refuses to select on a partial grid.
- Validation set is 10 engines (FD001): tuning noise; mitigated by averaging the selection metric over 5 seeds.
- The tuned pooled baseline receives 36 x more validation-based configuration choices than FedAvg (untuned): this
  favours the pooled baseline, which is the conservative direction for any FedAvg claim.
- Loopback timings are a software benchmark only.
- FD001 vs FD002 clients differ in operating regime AND in any other difference between the two simulated subsets
  (e.g. initial-wear distribution); this confound is documented.
