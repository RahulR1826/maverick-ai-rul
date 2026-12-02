<div align="center">

# Maverick AI: federated learning for aircraft engine prognostics

**Centralized, federated (FedAvg) and local-only LSTM training for remaining-useful-life (RUL) prediction on NASA
C-MAPSS. Accuracy, communication and client-heterogeneity trade-offs under a matched, seeded protocol.**

[![CI](https://github.com/RahulR1826/maverick-ai-rul/actions/workflows/ci.yml/badge.svg)](https://github.com/RahulR1826/maverick-ai-rul/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.7-EE4C2C?logo=pytorch&logoColor=white)
![Data](https://img.shields.io/badge/NASA-C--MAPSS_FD001%20%7C%20FD002-0B3D91)
![Seeds](https://img.shields.io/badge/seeds-42%2C123%2C2026%2C3407%2C9001-success)

</div>

This repository holds the reproducible experiment pipeline (`research/`) behind the NICEDT-2027 paper *Federated
Learning for Aircraft Engine Prognostics: An Analysis of Accuracy, Communication, and Data Heterogeneity
Trade-offs* (paper 429), including the experiments added for the reviewer revision. It also contains a dashboard
and API that serve the trained models (section 18); they are not part of the experiments.

> [!IMPORTANT]
> **Which code produced which numbers.** Every manuscript number, original and revised, comes from the
> `research/` package driven by `configs/fd001_protocol.json` and `configs/fd002_protocol.json`, with results in
> `results/v2/`. The older Flower-based scripts (`run_experiments.py`, `main.py`, `training/`, `federated/`,
> `datasets/`) and the files in `results/` outside `v2/` are a **historical, non-budget-matched pipeline** kept for
> reference only ([`docs/legacy-pipeline.md`](docs/legacy-pipeline.md)).

---

## Contents

1. [Abstract](#1-project-title-and-research-abstract) · 2. [Objectives and questions](#2-research-objectives-and-research-questions) ·
3. [Contributions and scope](#3-research-contributions-and-scope) · 4. [Methodology](#4-experimental-methodology) ·
5. [Dataset](#5-nasa-c-mapss-dataset) · 6. [Preprocessing](#6-dataset-preparation-and-preprocessing) ·
7. [LSTM](#7-lstm-architecture) · 8. [Centralized](#8-centralized-training) · 9. [FedAvg](#9-fedavg-methodology) ·
10. [K=1 ablation](#10-k1-ablation) · 11. [Partitions](#11-client-partitioning-and-heterogeneity) ·
12. [Tuned baseline](#12-fine-tuned-centralized-baseline) · 13. [Fixed-compute sweep](#13-fixed-compute-communication-sweep) ·
14. [Communication measurement](#14-communication-measurement-methodology) · 15. [Seeds](#15-five-seed-experimental-protocol) ·
16. [Metrics](#16-evaluation-metrics) · 17. [Statistics](#17-statistical-methodology-and-limitations) ·
18. [Repository](#18-repository-structure) · 19. [Installation](#19-installation) · 20. [Data](#20-dataset-placement) ·
21. [Configuration](#21-configuration) · 22. [Commands](#22-commands-to-execute-each-experiment) ·
23. [Tests](#23-tests) · 24. [Outputs](#24-result-directories-and-outputs) · 25. [Reproduce the paper](#25-reproducing-the-manuscript-tables-and-figures) ·
26. [Environment](#26-hardware-and-software-environment) · 27. [Limitations](#27-known-limitations) ·
28. [Future work](#28-future-work) · 29. [Citation](#29-research-paper-and-citation)

---

## 1. Project title and research abstract

Engine operators own sensor histories they are often unwilling or unable to pool. Federated learning (FL) trains
one model without moving the raw data. We train a two-layer LSTM RUL predictor on NASA C-MAPSS with federated
averaging (FedAvg) and compare it with pooled (centralized) and local-only training under a matched training budget
and five matched seeds. The revision adds a validation-tuned pooled baseline, a controlled decomposition of the K = 1
ablation, label-only / quantity-only / operating-regime heterogeneity (FD001 and FD001+FD002), a fixed-compute
communication-frequency sweep and communication measured on a real (loopback) TCP transport.

<!-- RESULTS-SUMMARY:BEGIN -->
**Revision results (all 500 planned runs complete, 5 matched seeds, test RMSE in cycles at the
validation-selected checkpoint unless stated; no comparison is statistically significant, see section 17):**

- *Pooled vs FedAvg.* The validation-tuned pooled baseline (lr 3e-3, wd 1e-5, batch 128, cosine) improves on the
  original pooled baseline (13.65 ± 0.31 vs 14.46 ± 0.44, lower in 5/5 seeds) and narrows the gap to FedAvg-IID
  (13.24 ± 0.32) to 0.41 cycles, with FedAvg lower in 4/5 seeds (95 % CI of the difference -0.91 to +0.09). At the
  final checkpoint the gap remains 1.24 cycles (FedAvg lower in 5/5). FedAvg itself was not tuned.
- *K = 1 decomposition.* Resetting Adam alone does not help pooled training (14.34 ± 0.55) and K = 1 FedAvg with a
  persistent optimizer equals pooled training (14.41 ± 0.62). K = 5 FedAvg with persistent client optimizers
  (13.78 ± 0.51) is worse than FedAvg with per-round reset (13.24 ± 0.32) in 5/5 seeds. FedAvg's advantage on IID
  windows therefore depends on the combination of averaging across clients and the per-round optimizer reset;
  whether averaging acts as a regulariser remains untested.
- *Federation vs local-only* is the robust benefit: whole-engine FD001 13.87 vs 16.28 (5/5 seeds), FD001+FD002
  15.6-16.0 vs 18.7-19.5 at every regime purity (5/5), and per client FedAvg is better for 24/25 FD001 whole-engine
  client-seed pairs. On FD002 alone the gain is small at the selected checkpoint (15.93 vs 16.53, 4/5).
- *Heterogeneity.* FedAvg degrades only mildly: label skew alone (alpha = 0.1, equal sizes) +0.23, quantity skew
  alone +0.45 (5/5), label + quantity +0.82 vs IID. Local-only training is hit far harder (up to 20.6). Operating-
  regime purity (FD001-only vs FD002-only clients) did not change FedAvg's error (purity 1.0 vs 0.5: +0.08, 2/5).
- *Negative result.* On FD002 alone the pooled model (14.69 ± 0.31) beats whole-engine FedAvg (15.93 ± 0.81) at the
  selected checkpoint (pooled lower in 4/5); at the final checkpoint the order reverses because pooled training
  overfits.
- *Fixed compute (R x E = 100).* With FedAvg's reset policy RMSE is flat from R = 10 to 100 (13.10-13.42) and
  worst at R = 5 (13.79); with persistent optimizers it is 13.8-14.6. Measured socket traffic grows linearly from
  43.2 MB (R = 5) to 864.4 MB (R = 100); on loopback the communication software cost is 0.2-5.2 s per run
  against about 60-85 s of training.
- *Communication.* The measured serialized payload equals the analytical 2 K R S exactly; framing adds 129 B per
  message. Raw FD001 training windows are 31.95 MB, not 1.3 MB.
<!-- RESULTS-SUMMARY:END -->

## 2. Research objectives and research questions

- **RQ1:** Under a matched budget, how does FedAvg compare with pooled training, and does the comparison survive a
  pooled baseline tuned on validation data?
- **RQ2:** What does an operator gain from federating instead of training on its own data only (local-only),
  especially when it owns whole engines?
- **RQ3:** How do label skew, quantity skew, engine ownership and operating-regime differences between clients
  affect FedAvg and local-only training, *separately*?
- **RQ4:** At a fixed amount of local computation, how does the communication frequency (rounds R vs local epochs E)
  trade accuracy against measured traffic, and how much of that is due to FedAvg's optimizer reset?

## 3. Research contributions and scope

- A seeded, content-addressed, resumable experiment pipeline in which every reported number is traceable to a run
  directory (`results/v2/runs/<run_id>/`).
- Matched comparisons of pooled, FedAvg and local-only training on FD001 (five seeds), with selected and final
  checkpoints reported separately.
- Revision: tuned pooled baseline, a 2 x 2 {K = 1, K = 5} x {optimizer reset, persistent optimizer} ablation, a
  2 x 2 label x quantity heterogeneity design, an FD001+FD002 operating-regime design, a fixed-compute sweep
  (R x E = 100), and socket-level communication measurements.

**Out of scope (decision C).** FedAvg is the only FL algorithm studied. FedProx, SCAFFOLD, FedAvgM and personalised
FL were **not** evaluated, and nothing here says FedAvg is better than those methods. No differential privacy or
secure aggregation is used: keeping raw data on the clients is **not** a formal privacy guarantee. Client
partitions are synthetic splits of simulated fleets, not real airline data.

## 4. Experimental methodology

Every run = protocol base configuration + experiment overrides + one grid point + one seed. Its id is
`<method>-<sha1(resolved config)[:10]>-s<seed>`, so different configurations can never share an output directory and
identical configurations reached through two experiments are trained once. Methods share the model, optimizer
(Adam), loss (MSE), batch size, gradient clipping (norm 1.0), validation engines, test engines and a budget of
100 passes over each training shard. Clients are simulated sequentially in one process on one GPU; with the
`tcp_loopback` transport the model and updates really travel through sockets (section 14).

## 5. NASA C-MAPSS dataset

| Subset | Operating conditions | Fault modes | Train engines | Test engines | Used for |
|---|---|---|---|---|---|
| FD001 | 1 (sea level) | 1 (HPC) | 100 | 100 | all original experiments, tuning, ablations, sweeps, label/quantity heterogeneity |
| FD002 | 6 | 1 (HPC) | 260 | 259 | FD002 baselines; FD001+FD002 operating-regime heterogeneity |

Saxena et al. (2008); NASA Ames Prognostics Center of Excellence. Each engine is a run-to-failure multivariate
series of 3 operational settings and 21 sensors. Test series stop before failure; `RUL_FD00x.txt` gives the true RUL.
In FD002 **every engine visits all six operating conditions** (7-31 % of its cycles each), so condition skew between
FD002 clients that own whole engines cannot be created; section 11 explains the design used instead.

## 6. Dataset preparation and preprocessing

FD001 (`research/data.py::prepare_data`, unchanged; its arrays are verified byte-identical to the pre-revision
pipeline by `tests/test_revision.py::test_fd001_arrays_unchanged_by_revision`):

1. Training label `RUL = min(T_engine - t, 125)`; test truth capped at 125 (uncapped kept as well).
2. Features: 3 operational settings + 14 sensors (sensors 1, 5, 6, 10, 16, 18, 19 dropped a priori) = **17**.
3. Engine-level split: 10 of the 100 training engines, drawn once with `np.random.default_rng(42)`, form the
   validation set for every method and seed.
4. `MinMaxScaler(0, 1)` fitted on the 90 training engines only.
5. Windows of 30 cycles, stride 1, label = RUL at the last cycle: 15,630 training and 2,101 validation windows;
   each test engine contributes its last 30 cycles.

FD002 and FD001+FD002 (`research/data.py::prepare_multi`, revision):

- Operating condition of every cycle from its **measured** settings `(round(os_1), round(os_3))` matched to the six
  C-MAPSS conditions (rows further than 0.05 from every condition raise an error). Never inferred from RUL.
- **Condition-wise normalisation:** each sensor is z-scored with the mean / SD of its operating condition computed on
  training-engine rows only; the 3 settings are min-max scaled on training engines (so the model still sees the
  regime). Same 17 features, same LSTM input.
- Engine ids are namespaced (`1000 + unit` for FD001, `2000 + unit` for FD002); train/validation split per subset with
  the FD001 rule (FD002: 234 / 26 engines).
- FD001+FD002: 90 FD001 + 90 FD002 training engines (the FD002 engines drawn once with a fixed seed from its 234
  non-validation engines; the other 144 are unused and listed in `metrics.json`), 10 + 26 validation engines and
  100 + 259 test engines. Six FD002 test engines are shorter than 30 cycles and are front-padded by repeating their
  first cycle.

## 7. LSTM architecture

`models/lstm_model.py`: input `(B, 30, 17)` -> 2 stacked LSTM layers of 128 units (dropout 0.2 between layers) ->
dropout -> fully connected 64 + ReLU -> linear output. 215,681 trainable parameters. Identical in every experiment;
no experiment gives any method a different architecture.

## 8. Centralized training

`method: centralized` trains on all pooled training windows for 100 epochs (= R x E of FedAvg) with Adam
(lr 1e-3, weight decay 1e-5), batch 256, constant learning rate and one optimizer state for the whole run. Validation
RMSE is computed every epoch; **checkpoint candidates are every 5th epoch** (20 candidates, as FedAvg has 20 rounds).

**Checkpoint policy (all experiments).** *Selected* = the candidate with the lowest validation RMSE;
*final* = the model after the full budget. Both are evaluated once on the test set after training, recorded
separately (`test_selected`, `test_final`, selected and final epoch/round), and every table has separate columns.
No table compares a selected checkpoint of one method with a final checkpoint of another.

**`centralized_legacy_es`** (reference only, the protocol of the pre-v2 code that manuscript v1 loosely called "the
original protocol"): at most 50 epochs; validation every epoch; early stopping when validation MSE has not improved
by at least 1e-4 for 10 consecutive epochs; `ReduceLROnPlateau(factor 0.5, patience 5, min_lr 1e-6)` on validation
MSE; one Adam state; selected checkpoint = lowest validation RMSE over **all** evaluated epochs; final checkpoint =
the model at the epoch training stopped. It is not budget-matched to FedAvg.

## 9. FedAvg methodology

K clients, R rounds, E local epochs, full participation. Each round every client downloads the global model, trains
E epochs on its shard and uploads its weights; the server forms the sample-weighted average
`w = sum_k (n_k / n) w_k` and evaluates it on the validation engines (one checkpoint candidate per round). Primary
setting K = 5, R = 20, E = 5.

**Optimizer-state policy** (`fed.optimizer_state`):
- `reset_each_round` (default; the manuscript protocol): each client starts every round with a fresh Adam state.
- `persist_per_client` (revision): each client keeps its own Adam state across rounds (valid because every client
  trains in every round); only the weights are replaced at each download. Optimizer state is never communicated.

## 10. K=1 ablation

FedAvg with K = 1 is pooled training in which Adam is re-created every E = 5 epochs. Manuscript v1 compared only K = 1
(reset) with pooled training. The revision runs the full decomposition (table T3): pooled with one Adam state
(`centralized`), pooled with Adam reset every 5 epochs (`centralized_optreset`), K = 1 with a persistent optimizer
(`ablation_fedavg_k1_persist`), K = 1 with reset (`ablation_fedavg_k1`), K = 5 with persistent client optimizers and
K = 5 with reset (`fedavg_iid`). Same data, initial weights, budget and 20 checkpoint candidates throughout. Whether
model averaging acts as a regulariser is a **hypothesis** that these runs do not test directly.

## 11. Client partitioning and heterogeneity

Every partition assigns every training window to exactly one client (asserted), so total training data is constant.

| Partition | Varies | Held fixed | Experiments |
|---|---|---|---|
| `iid_window` | nothing (random windows) | sizes equal, labels IID | `fedavg_iid`, `local_iid` |
| `quantity_matched` (alpha) | **quantity only**: sizes copied from `dirichlet_window` with the same seed and alpha | labels IID | `fedavg/local_quantity_matched` |
| `dirichlet_balanced` (alpha) | **label only**: Dirichlet RUL-bin preferences, Sinkhorn allocation | sizes equal (+/- 10 windows) | `fedavg/local_dirichlet_balanced` |
| `dirichlet_window` (alpha) | **label + quantity** (original) | - | `fedavg_dirichlet`, `local_dirichlet` |
| `engine` | **whole-engine ownership** (also mild quantity differences) | engines per client equal | `fedavg_engine`, `local_engine` |
| `regime_engine` (purity) | **operating regime**: share of a client's 30 engines from its dominant subset (FD001 or FD002) | whole-engine ownership, 30 engines per client, K = 6 | `regime_fedavg`, `regime_local` |
| `quantity_window` (alpha) | quantity only, Dirichlet sizes | labels IID | implemented and tested, not used in tables |

Alpha in {1.0, 0.5, 0.1}; purity in {0.5, 0.8, 1.0} (0.5 = every client mixes both regimes; 1.0 = three clients run
only at the FD001 sea-level condition, three only in the six FD002 conditions). Label skew is measured, not assumed:
`rul_bin_tv_vs_pool` is the total-variation distance between a client's 10-bin RUL histogram and the pooled one.

Per client, `clients.csv` records: client id, windows, engines (exclusive engines), engine ids
(`client_engines.json`), operating-condition distribution and entropy, windows / engines per sub-dataset, RUL mean,
SD, min, quartiles, max, 10-bin histogram, fraction at the RUL cap, size relative to the mean.

**Confounding, stated plainly.** IID-window and whole-engine partitions also differ in cross-client window overlap.
FD001 and FD002 clients differ in operating regime *and* in anything else that differs between the two simulated
subsets (for example the initial-wear distribution). The heterogeneity is synthetic and is not real airline data.

FedAvg and local-only share the same partition, initial weights and budget per seed. Local-only metrics are the mean
over the K client models, each evaluated on all test engines; client-level tables also evaluate each client's local
model and the FedAvg global model on the client's **own regime** (test engines of each sub-dataset weighted by the
client's share of training windows from it).

## 12. Fine-tuned centralized baseline

`pooled_tuning_grid`: 3 learning rates (3e-4, 1e-3, 3e-3) x 3 weight decays (1e-5, 1e-4, 1e-3) x 2 batch sizes (128,
256) x 2 schedules (constant, cosine annealing over 100 epochs) = 36 configurations x 5 seeds, same architecture,
data, budget and checkpoint rule. These runs **never evaluate the test set** (`eval.skip_test`; asserted by
`research.tuning` and by the validation report). Pre-registered rule: lowest mean over the 5 seeds of the
selected-checkpoint validation RMSE; ties broken by grid order; selection refused unless all 180 runs are complete.
`python -m research.tuning` writes `results/v2/tuning/pooled_tuning_grid.selection.json` and the full ranking; only
then does `centralized_tuned` resolve, retrain the selected configuration with the 5 seeds and evaluate the test set
once. The original `centralized` baseline is unchanged and reported next to it. The tuned baseline had 36 validation-
based configuration choices; FedAvg had none, which favours the pooled baseline.

## 13. Fixed-compute communication sweep

R x E = 100 local epochs per client, K = 5, IID windows, same model, data, seeds, batch size, learning rate, weight
decay, clipping and validation/test engines: (R, E) = (5, 20), (10, 10), (20, 5), (25, 4), (50, 2), (100, 1).
Because FedAvg resets Adam every round, changing R also changes the number of optimizer resets. The sweep is
therefore run twice: `fixed_compute_reset` (manuscript optimizer policy; measures the **joint** effect of
communication frequency and reset frequency) and `fixed_compute_persist` (persistent client optimizers; no resets,
so only the averaging/communication frequency varies). Both use the TCP loopback transport and record per-round
validation RMSE, selected/final test RMSE, MAE, NASA score, rounds, upload/download/total socket bytes, serialization
and transfer times, client training compute and wall-clock time.

## 14. Communication measurement methodology

`research/transport.py` implements a real client-server path: one TCP connection per client over the **local
loopback interface (127.0.0.1)**. The server serializes the global model, sends it, and the client trains on the
tensors it **received**; the client serializes its update and sample count, and the server averages the **received**
tensors with the **received** counts. Message = 29-byte header (type, round, client, n_k, length) + tensor count +
per-tensor length + `np.save` blobs (byte-identical to Flower's `ndarray_to_bytes`).

Three quantities are kept separate and never merged:

| Field | Meaning |
|---|---|
| `comm.analytical_estimate_bytes` | formula `2 K R S` (manuscript v1 Eq. 5), S = 864,260 B |
| `comm.measured.total_payload_bytes` | serialized application payload actually sent (tensor blobs) |
| `comm.measured.total_socket_bytes` | bytes accepted by `socket.send` and returned by `socket.recv_into` (counted at both ends, asserted equal) = payload + framing |

Also recorded: server-sent / client-received model bytes, client-sent / server-received update bytes, per-round
upload/download, serialization, deserialization and one-way transfer times (`time.perf_counter`), and total
communication time. **TCP/IP headers, ACKs and retransmissions are not measured** (packet capture would be needed).
This is a **local network benchmark**: loopback has no bandwidth limit, delay or loss, so the timings do not represent
airline or ground-station links. The transport is numerically transparent: FedAvg through TCP gives bit-identical
models to the in-memory path (tested, and checked at full scale in the validation report).

**Raw data size (correction of manuscript v1).** From the actual arrays: 15,630 x 30 x 17 float32 features =
31,885,200 B plus 62,520 B of labels = 31.95 MB (30.47 MiB). The manuscript's "about 1.3 MB" is the un-windowed
per-cycle table (18,240 rows x 18 float32 = 1,313,280 B), a different representation from which the windows can be
rebuilt. A one-off bulk transfer of privately owned raw data and repeated exchange of model parameters are different
data-transfer scenarios; FedAvg's motivation here is data ownership, not bandwidth.

## 15. Five-seed experimental protocol

Seeds **42, 123, 2026, 3407, 9001** for every experiment (no other seed is used; checked by the validation report).
A seed fixes initial weights (identical for every method and client with that seed), the client partition (shared by
FedAvg and local-only), mini-batch order and dropout. The validation engines, test engines and data split are fixed
across seeds. Runs are deterministic (`torch.use_deterministic_algorithms`, fixed cuBLAS workspace): the revision
re-ran historical runs with the modified code and reproduced them bit-for-bit.

## 16. Evaluation metrics

On the official test engines (100 for FD001, 259 for FD002, 359 for FD001+FD002, also reported per sub-dataset):
RMSE, MAE and the NASA/PHM08 score `S = sum_i s_i`, `s_i = exp(-d_i/13) - 1` if `d_i < 0` else `exp(d_i/10) - 1`,
`d_i = predicted - true` (late predictions penalised more; S is a sum and only comparable for the same test engines).

## 17. Statistical methodology and limitations

Unit of replication = one training run (seed). For each comparison: mean and sample SD (ddof = 1) per method; per-seed
paired differences; their mean, SD and 95 % t-interval; the number of seeds in which each method is lower; and the
exact two-sided sign-flip p-value over all 2^5 sign patterns (`research/stats.py`). **With five seeds the smallest
attainable two-sided p is 0.0625, so no comparison in this repository is, or can be, called statistically
significant.** The test engines are evaluation points, not independent training runs, and are never used as the
sample size. The reviewers asked for 15-20 seeds; the authors kept the original five, so power remains limited and
effects smaller than about one seed-to-seed SD are not resolved.

## 18. Repository structure

```text
research/            experiment pipeline (manuscript + revision)
  config.py          protocol expansion, content-addressed run ids, tuned-experiment resolution
  data.py            FD001 / FD002 / FD001+FD002 preprocessing, operating conditions, raw-data size
  partition.py       IID, Dirichlet, quantity, label-only, whole-engine, operating-regime partitions + client stats
  trainer.py         centralized / local-only / FedAvg training, optimizer-state policies, transport hook
  transport.py       TCP loopback client-server transport with socket-level byte and time accounting
  comm.py            analytical serialized-payload estimate (theoretical reference)
  metrics.py         RMSE, MAE, NASA score
  stats.py           paired seed-level statistics
  tuning.py          validation-only selection of the tuned pooled baseline
  run.py             resumable experiment runner (CLI)
  revision.py        revision tables T1-T10, figures F1-F9, reports
  aggregate.py, plots.py, report.py, paper_tables.py, verify_phase2.py   manuscript-v1 output scripts
configs/             fd001_protocol.json, fd002_protocol.json (every setting and seed)
scripts/             run_remaining_sequential.sh (full revision sequence, one memory-safe process); run_revision_experiments.sh (same steps, phase by phase)
results/v2/          run store (runs/), manuscript-v1 tables/figures, revision/ outputs, tuning/
docs/                REVISION_IMPLEMENTATION_PLAN.md, REVIEWER_REVISION_STATUS.md, provenance/, legacy-pipeline.md
tests/               unit tests (pipeline, revision, API)
models/              LSTM definition
paper/               manuscript-v1 sections and figures
serving/, api_server.py, frontend/   dashboard and API serving the trained models (not used by the experiments)
run_experiments.py, main.py, training/, federated/, datasets/, dashboard/, results/* (outside v2)   legacy, reference only
```

The dashboard (`python api_server.py`, `npm --prefix frontend run dev`, after `npm --prefix frontend install`) is
documented in the API's interactive docs at `http://localhost:8000/docs`; it does not produce any paper number.

## 19. Installation

Python 3.11, a CUDA GPU is optional (CPU works, slower).

```bash
pip install -r requirements.txt
```

## 20. Dataset placement

The data are not in the repository. Download C-MAPSS from the NASA Prognostics Data Repository and place
`train_FD001.txt`, `test_FD001.txt`, `RUL_FD001.txt`, `train_FD002.txt`, `test_FD002.txt`, `RUL_FD002.txt` in
`CMAPSSData/`. Tests that need the data are skipped when it is absent.

## 21. Configuration

All settings live in the protocol files; nothing experimental is hard-coded. A protocol has `base` (data, model,
train, fed, centralized), `seeds` and `experiments`; an experiment has `method`, optional `overrides`, an optional
Cartesian `grid` and/or `grid_zip` (values that vary together), `suites`, and optionally `tuned_from`. Changing any
setting changes the run id, so stale results can never be reused. Revision options are opt-in (absent from `base`), so
the original runs keep their ids: `fed.optimizer_state`, `fed.transport`, `fed.compute_budget_epochs` (asserts R x E),
`fed.quantity_alpha`, `fed.regime_purity`, `centralized.optimizer_reset_every`, `train.lr_schedule`,
`eval.skip_test`, `data.subsets`, `data.normalization`, `data.train_engines_per_subset`.

Suites: `baseline`, `ablations`, `pooled_tuning`, `pooled_tuning_final`, `fixed_compute`, `communication`,
`heterogeneity`, `operating_condition`, `fd002_baseline`, `all_revision`; manuscript-v1 suites `essential`, `main`,
`sweeps`, `ablation`, `heterogeneity_extra`.

## 22. Commands to execute each experiment

List experiments and suites, or preview a plan (shows complete / pending per run):

```bash
python -m research.run --protocol configs/fd001_protocol.json configs/fd002_protocol.json --list
```

```bash
python -m research.run --protocol configs/fd001_protocol.json configs/fd002_protocol.json --suite all_revision --dry-run
```

Run (resumable: complete runs are skipped; `--force` recomputes and renames the old directory, never deletes it):

```bash
python -m research.run --suite baseline
python -m research.run --suite ablations fixed_compute
python -m research.run --suite pooled_tuning
python -m research.tuning
python -m research.run --suite pooled_tuning_final
python -m research.run --suite heterogeneity
python -m research.run --protocol configs/fd002_protocol.json --suite operating_condition fd002_baseline
```

or the whole revision sequence in one memory-safe sequential process (resumable; about 8-9 h on one RTX 4060 laptop GPU; it also runs the tuning selection, the tuned baseline, the dedicated timing benchmark into `results/v2_timing_revision` and `research.revision`):

```bash
bash scripts/run_remaining_sequential.sh
```

Do not run several runner processes at once on a 16 GB machine: each commits about 2.9 GB, and two concurrent workers exhausted the Windows commit limit during this revision.

Single experiments / seeds: `python -m research.run --experiments fixed_compute_persist --seeds 42`. Smoke test (tiny
budget, written to `results/v2_smoke`, never read by the tables):
`python -m research.run --protocol configs/fd001_protocol.json configs/fd002_protocol.json --suite all_revision --smoke --seeds 42`.

## 23. Tests

```bash
python -m pytest -q tests
```

`tests/test_revision.py` covers: unchanged original config hashes and FD001 arrays, seed list, FD002 feature
compatibility and engine isolation, condition assignment, raw-data size, completeness / determinism of every new
partition (no duplicated or discarded windows), quantity matching, label-only equal sizes, operating-condition
distributions, fixed-compute budget validation, optimizer-state policy, TCP transport transparency and byte
accounting, checkpoint selection, optimizer-reset schedule, cosine schedule, statistics, tuning (validation only,
refuses partial grids or test metrics), resumption, failure recording and smoke-result rejection.

## 24. Result directories and outputs

| Path | Contents |
|---|---|
| `results/v2/runs/<run_id>/` | `config.json` (resolved config, seeds, environment, git commit, code hash), `metrics.json`, `history.csv`, `test_predictions.csv`, `clients.csv`, `client_engines.json`, `client_metrics.csv` / `local_clients.csv`, `transport_messages.csv`, `status.json`, `error.log` on failure |
| `results/v2/tuning/` | tuning ranking and selection (validation only) |
| `results/v2/revision/` | `TABLES.md` + `tables/T1..T10*.csv`, `figures/F1..F9*.png/pdf`, `CONFIGURATION_REPORT.md`, `EXECUTION_REPORT.md`, `STATISTICS_REPORT.md`, `COMMUNICATION_REPORT.md`, `REVISION_VALIDATION.md`, `PAPER_VALUES_REVISION.md` |
| `results/v2/tables`, `figures`, `paper_tables`, `EXPERIMENT_REPORT.md` | manuscript-v1 outputs, unchanged (checksums in `docs/provenance/`) |
| `checkpoints/v2/<run_id>/` | selected / final weights (not in git) |
| `results/v2/logs/` | runner logs |

## 25. Reproducing the manuscript tables and figures

```bash
python -m research.revision
```

regenerates every revision table, figure and report from the run directories (incomplete cells read
`pending (n/5)`; nothing is imputed). The manuscript-v1 outputs come from
`python -m research.aggregate`, `python -m research.plots`, `python -m research.report`,
`python -m research.paper_tables`.

<!-- RESULTS-TABLE:BEGIN -->
| Comparison (selected checkpoint) | RMSE, mean ± SD (5 seeds) | Table |
|---|---|---|
| Pooled, original / pooled, tuned / FedAvg-IID | 14.46 ± 0.44 / 13.65 ± 0.31 / 13.24 ± 0.32 | T2 |
| Pooled + Adam reset / K=1 persist / K=1 reset / K=5 persist / K=5 reset | 14.34 / 14.41 / 13.94 / 13.78 / 13.24 | T3 |
| FedAvg vs local-only, FD001 whole engines | 13.87 ± 0.19 vs 16.28 ± 0.50 | T4 |
| FedAvg, alpha = 0.1: none / quantity only / label only / label + quantity | 13.24 / 13.69 / 13.47 / 14.06 | T5 |
| FD001+FD002 FedAvg vs local-only, purity 0.5 / 1.0 | 15.62 vs 18.68 / 15.70 vs 19.13 | T6 |
| FD002 pooled / FedAvg whole-engine / local-only | 14.69 / 15.93 / 16.53 | T6 |
| Fixed compute, reset policy, R = 5 / 20 / 100 | 13.79 / 13.24 / 13.10 | T8 |

Full tables (with final-checkpoint columns, MAE, NASA score, n per cell): `results/v2/revision/TABLES.md`;
paired statistics: `results/v2/revision/STATISTICS_REPORT.md`; integrity checks: `results/v2/revision/REVISION_VALIDATION.md`;
manuscript values: `results/v2/revision/PAPER_VALUES_REVISION.md`.
<!-- RESULTS-TABLE:END -->

## 26. Hardware and software environment

Experiments: one NVIDIA GeForce RTX 4060 Laptop GPU (8 GB), Windows 11, Python 3.11.9, PyTorch 2.7.1 + CUDA 11.8,
NumPy, pandas, scikit-learn, SciPy. Every run records its exact software versions, GPU, CPU, RAM, git commit,
working-tree state and a hash of the `research/`, `configs/` and `models/` sources in `config.json`.

## 27. Known limitations

1. Five seeds: limited statistical power; no significance claims (section 17).
2. Small validation set (10 FD001 engines): checkpoint selection and tuning are noisy.
3. Synthetic federation: sequential simulated clients, full participation, no stragglers or failures, a server-side
   validation set; partitions of simulated fleets, not real operators.
4. Communication is measured on loopback only; TCP/IP overhead is not measured; no real network.
5. Operating-regime heterogeneity uses FD001 vs FD002 engines; differences between the subsets other than the
   operating regime are confounded with it. FD003/FD004 (second fault mode) and N-CMAPSS were not used.
6. Only FedAvg; no FedProx, SCAFFOLD, FedAvgM or personalised FL.
7. No formal privacy guarantee (no differential privacy, no secure aggregation).
8. RUL is capped at 125 cycles, which limits what the metrics say about long remaining life.

## 28. Future work

More seeds and repeated validation splits; FD003/FD004 and N-CMAPSS; FedProx, SCAFFOLD, FedAvgM and personalised FL
under the same protocol; partial participation and stragglers; communication over real wide-area links with
packet-level measurement and compression; differential privacy and secure aggregation; a direct test of the
"averaging as regulariser" hypothesis.

## 29. Research paper and citation

Priyadarshini A. S. and Rahul R., *Federated Learning for Aircraft Engine Prognostics: An Analysis of Accuracy,
Communication, and Data Heterogeneity Trade-offs*, 5th International Conference on Communication, Electronics and
Digital Technologies (NICEDT-2027), paper 429 (provisionally accepted; Springer LNNS, to appear).

```bibtex
@inproceedings{priyadarshini2027flrul,
  title     = {Federated Learning for Aircraft Engine Prognostics: An Analysis of Accuracy, Communication, and Data Heterogeneity Trade-offs},
  author    = {Priyadarshini, A. S. and Rahul, R.},
  booktitle = {Proceedings of the 5th International Conference on Communication, Electronics and Digital Technologies (NICEDT-2027)},
  series    = {Lecture Notes in Networks and Systems},
  publisher = {Springer},
  year      = {2027},
  note      = {Paper 429, to appear}
}
```

Data: A. Saxena, K. Goebel, D. Simon, N. Eklund, "Damage propagation modeling for aircraft engine run-to-failure
simulation", PHM 2008.
