# Experiment execution report

Generated 2026-12-02 23:47.

Planned runs (both protocols, primary seeds): 500; complete: 500; failed: 0; running: 0; pending: 0; smoke results rejected: 0.

## Status per experiment

| protocol | experiment | revision | planned | complete | failed | pending |
|---|---|---|---|---|---|---|
| fd001_protocol.json | ablation_fedavg_k1 | False | 5 | 5 | 0 | 0 |
| fd001_protocol.json | ablation_fedavg_k1_persist | True | 5 | 5 | 0 | 0 |
| fd001_protocol.json | centralized | False | 5 | 5 | 0 | 0 |
| fd001_protocol.json | centralized_legacy_es | False | 5 | 5 | 0 | 0 |
| fd001_protocol.json | centralized_optreset | True | 5 | 5 | 0 | 0 |
| fd001_protocol.json | centralized_tuned | True | 5 | 5 | 0 | 0 |
| fd001_protocol.json | fedavg_dirichlet | False | 15 | 15 | 0 | 0 |
| fd001_protocol.json | fedavg_dirichlet_balanced | True | 15 | 15 | 0 | 0 |
| fd001_protocol.json | fedavg_engine | False | 5 | 5 | 0 | 0 |
| fd001_protocol.json | fedavg_iid | False | 5 | 5 | 0 | 0 |
| fd001_protocol.json | fedavg_quantity_matched | True | 15 | 15 | 0 | 0 |
| fd001_protocol.json | fixed_compute_persist | True | 30 | 30 | 0 | 0 |
| fd001_protocol.json | fixed_compute_reset | True | 30 | 30 | 0 | 0 |
| fd001_protocol.json | local_dirichlet | False | 15 | 15 | 0 | 0 |
| fd001_protocol.json | local_dirichlet_balanced | True | 15 | 15 | 0 | 0 |
| fd001_protocol.json | local_engine | False | 5 | 5 | 0 | 0 |
| fd001_protocol.json | local_iid | False | 5 | 5 | 0 | 0 |
| fd001_protocol.json | local_quantity_matched | True | 15 | 15 | 0 | 0 |
| fd001_protocol.json | pooled_tuning_grid | True | 180 | 180 | 0 | 0 |
| fd001_protocol.json | sweep_clients | False | 15 | 15 | 0 | 0 |
| fd001_protocol.json | sweep_clients_engine | False | 15 | 15 | 0 | 0 |
| fd001_protocol.json | sweep_local_epochs | False | 20 | 20 | 0 | 0 |
| fd001_protocol.json | sweep_rounds | False | 20 | 20 | 0 | 0 |
| fd002_protocol.json | fd002_centralized | True | 5 | 5 | 0 | 0 |
| fd002_protocol.json | fd002_fedavg_engine | True | 5 | 5 | 0 | 0 |
| fd002_protocol.json | fd002_local_engine | True | 5 | 5 | 0 | 0 |
| fd002_protocol.json | regime_centralized | True | 5 | 5 | 0 | 0 |
| fd002_protocol.json | regime_fedavg | True | 15 | 15 | 0 | 0 |
| fd002_protocol.json | regime_local | True | 15 | 15 | 0 | 0 |


## Failed runs

None of the planned runs is in a failed state.

`failures.jsonl` holds 130 historical failure record(s) (failed attempts that were later re-run are kept there for transparency).

## Software / hardware of revision runs

- {"python": "3.11.9", "torch": "2.7.1+cu118", "cuda": "11.8", "gpu": "NVIDIA GeForce RTX 4060 Laptop GPU", "platform": "Windows-10-10.0.26300-SP0", "cpu": "Intel64 Family 6 Model 154 Stepping 3, GenuineIntel", "ram_GiB": 15.7} -- 363 runs; git commits: ['3eea5470c41650aeaff03820547559ac8e3f7ba7']

Total wall-clock of completed revision runs: 13.26 h (sequential, one GPU).

## All planned runs

See `tables/run_status.csv`.
