# Experiment configuration report (reviewer revision)

Generated 2026-12-02 23:47 by `python -m research.revision`. Every run = protocol base config + experiment overrides + one grid point + one seed; the run id is `<method>-<sha1(resolved config)[:10]>-s<seed>`.

Seeds (all experiments): 42, 123, 2026, 3407, 9001

## configs\fd001_protocol.json

### `centralized` (original; suites: essential, main, baseline, all_revision)

Centralized LSTM on pooled training windows. Fixed budget = num_rounds x local_epochs epochs (100), constant LR, checkpoint selected on the shared validation engines every local_epochs epochs (20 candidates) -- the same policy as FedAvg.

| grid point | config hash | differs from protocol base |
|---|---|---|
| default | `9d196dfb75` | {"centralized.epochs": 100, "centralized.select_every": 5} |

### `centralized_legacy_es` (original; suites: essential, main, baseline, all_revision)

Legacy reference protocol of the pre-v2 repository code (training/): at most 50 epochs; validation every epoch; early stopping when validation MSE has not improved by >= 1e-4 for 10 consecutive epochs; ReduceLROnPlateau(factor 0.5, patience 5, min_lr 1e-6) on validation MSE; one Adam state for the whole run; selected checkpoint = lowest validation RMSE over ALL evaluated epochs (candidate every epoch); final checkpoint = model at the epoch training stopped. NOT budget-matched to FedAvg; reference only.

| grid point | config hash | differs from protocol base |
|---|---|---|
| default | `60c0573574` | {"centralized.epochs": 50, "centralized.select_every": 1, "centralized.early_stopping": true, "centralized.lr_plateau": true} |

### `fedavg_iid` (original; suites: essential, main, baseline, all_revision)

FedAvg, K=5, R=20, E=5, IID window-level partition of the same pooled training windows.

| grid point | config hash | differs from protocol base |
|---|---|---|
| default | `3985e8aca1` | {} |

### `local_iid` (original; suites: essential, main, baseline, all_revision)

Local-only LSTM: each of the K=5 IID window-level clients trains alone for R x E epochs on its shard; no aggregation.

| grid point | config hash | differs from protocol base |
|---|---|---|
| default | `d8e4145c97` | {} |

### `fedavg_engine` (original; suites: essential, main, baseline, all_revision)

FedAvg with whole-engine ownership: the 90 training engines are randomly (seeded) assigned to K=5 clients, 18 engines each.

| grid point | config hash | differs from protocol base |
|---|---|---|
| default | `c1ad10bed0` | {"fed.partition": "engine"} |

### `local_engine` (original; suites: essential, main, baseline, all_revision)

Local-only LSTM under whole-engine ownership (each airline trains on its own 18 engines only).

| grid point | config hash | differs from protocol base |
|---|---|---|
| default | `d748e1e7b6` | {"fed.partition": "engine"} |

### `fedavg_dirichlet` (original; suites: essential, heterogeneity, all_revision)

FedAvg with window-level Dirichlet label skew over 10 RUL bins. Also induces quantity skew (unequal client sizes).

| grid point | config hash | differs from protocol base |
|---|---|---|
| dirichlet_alpha=1.0 | `71734842ce` | {"fed.partition": "dirichlet_window", "fed.dirichlet_alpha": 1.0} |
| dirichlet_alpha=0.5 | `6eff4c3460` | {"fed.partition": "dirichlet_window", "fed.dirichlet_alpha": 0.5} |
| dirichlet_alpha=0.1 | `b0693f81aa` | {"fed.partition": "dirichlet_window", "fed.dirichlet_alpha": 0.1} |

### `local_dirichlet` (original; suites: heterogeneity_extra, heterogeneity, all_revision)

Local-only counterpart of the Dirichlet partitions (optional; shows how much each skewed client gains from federation).

| grid point | config hash | differs from protocol base |
|---|---|---|
| dirichlet_alpha=1.0 | `75f056e43e` | {"fed.partition": "dirichlet_window", "fed.dirichlet_alpha": 1.0} |
| dirichlet_alpha=0.5 | `15bfac9927` | {"fed.partition": "dirichlet_window", "fed.dirichlet_alpha": 0.5} |
| dirichlet_alpha=0.1 | `8a2aef70cc` | {"fed.partition": "dirichlet_window", "fed.dirichlet_alpha": 0.1} |

### `ablation_fedavg_k1` (original; suites: ablation, ablations, all_revision)

Ablation: FedAvg with a single client holding all training windows (K=1, R=20, E=5). Mathematically centralized training on pooled data with the Adam state reset every 5 epochs and the same selection rule; separates the effect of federation from the effect of FedAvg's per-round optimizer reset.

| grid point | config hash | differs from protocol base |
|---|---|---|
| default | `1efa93dd83` | {"fed.num_clients": 1} |

### `sweep_rounds` (original; suites: sweeps)

Communication-round sweep: K=5, E=5, IID window-level; R varies.

| grid point | config hash | differs from protocol base |
|---|---|---|
| num_rounds=5 | `863db5df46` | {"fed.num_rounds": 5} |
| num_rounds=10 | `ad8134cb3e` | {"fed.num_rounds": 10} |
| num_rounds=20 | `3985e8aca1` | {} |
| num_rounds=30 | `6807fa067e` | {"fed.num_rounds": 30} |

### `sweep_local_epochs` (original; suites: sweeps)

Local-epoch sweep: K=5, R=20, IID window-level; E varies.

| grid point | config hash | differs from protocol base |
|---|---|---|
| local_epochs=1 | `f26a3cbda9` | {"fed.local_epochs": 1} |
| local_epochs=3 | `b315f0055f` | {"fed.local_epochs": 3} |
| local_epochs=5 | `3985e8aca1` | {} |
| local_epochs=10 | `efa49c60a4` | {"fed.local_epochs": 10} |

### `sweep_clients` (original; suites: sweeps)

Client-count sweep: R=20, E=5, IID window-level. Total training data FIXED (all 90 training engines' windows); per-client data shrinks as K grows.

| grid point | config hash | differs from protocol base |
|---|---|---|
| num_clients=2 | `a6f27a2e48` | {"fed.num_clients": 2} |
| num_clients=5 | `3985e8aca1` | {} |
| num_clients=10 | `28fdba67c8` | {"fed.num_clients": 10} |

### `sweep_clients_engine` (original; suites: sweeps)

Client-count sweep under whole-engine ownership (window-level vs whole-engine at each K). Total training data fixed.

| grid point | config hash | differs from protocol base |
|---|---|---|
| num_clients=2 | `d190a2c7d1` | {"fed.num_clients": 2, "fed.partition": "engine"} |
| num_clients=5 | `c1ad10bed0` | {"fed.partition": "engine"} |
| num_clients=10 | `38af757693` | {"fed.num_clients": 10, "fed.partition": "engine"} |

### `pooled_tuning_grid` (REVISION; suites: pooled_tuning, all_revision)

REVISION (Decision B). Validation-only hyperparameter search for the pooled (centralized) LSTM: same architecture, data, 100-epoch budget and checkpoint rule (candidate every 5 epochs) as the original centralized baseline. 3 learning rates x 3 weight decays x 2 batch sizes x 2 LR schedules = 36 configurations x 5 seeds. The TEST SET IS NOT EVALUATED (eval.skip_test). Pre-registered selection rule: lowest mean (over the 5 seeds) of the selected-checkpoint validation RMSE; ties broken by grid order. Run python -m research.tuning to write the selection.

| grid point | config hash | differs from protocol base |
|---|---|---|
| learning_rate=0.0003,weight_decay=1e-05,batch_size=128,lr_schedule=constant | `5c3d679470` | {"train.batch_size": 128, "train.learning_rate": 0.0003, "train.lr_schedule": "constant", "centralized.epochs": 100, "centralized.select_every": 5, "eval.skip_test": true} |
| learning_rate=0.0003,weight_decay=1e-05,batch_size=128,lr_schedule=cosine | `cccd52e602` | {"train.batch_size": 128, "train.learning_rate": 0.0003, "train.lr_schedule": "cosine", "centralized.epochs": 100, "centralized.select_every": 5, "eval.skip_test": true} |
| learning_rate=0.0003,weight_decay=1e-05,batch_size=256,lr_schedule=constant | `f26c37c424` | {"train.learning_rate": 0.0003, "train.lr_schedule": "constant", "centralized.epochs": 100, "centralized.select_every": 5, "eval.skip_test": true} |
| learning_rate=0.0003,weight_decay=1e-05,batch_size=256,lr_schedule=cosine | `26eddaf402` | {"train.learning_rate": 0.0003, "train.lr_schedule": "cosine", "centralized.epochs": 100, "centralized.select_every": 5, "eval.skip_test": true} |
| learning_rate=0.0003,weight_decay=0.0001,batch_size=128,lr_schedule=constant | `d2d13ba4e6` | {"train.batch_size": 128, "train.learning_rate": 0.0003, "train.weight_decay": 0.0001, "train.lr_schedule": "constant", "centralized.epochs": 100, "centralized.select_every": 5, "eval.skip_test": true} |
| learning_rate=0.0003,weight_decay=0.0001,batch_size=128,lr_schedule=cosine | `af7bf76487` | {"train.batch_size": 128, "train.learning_rate": 0.0003, "train.weight_decay": 0.0001, "train.lr_schedule": "cosine", "centralized.epochs": 100, "centralized.select_every": 5, "eval.skip_test": true} |
| learning_rate=0.0003,weight_decay=0.0001,batch_size=256,lr_schedule=constant | `dbdfd14ce1` | {"train.learning_rate": 0.0003, "train.weight_decay": 0.0001, "train.lr_schedule": "constant", "centralized.epochs": 100, "centralized.select_every": 5, "eval.skip_test": true} |
| learning_rate=0.0003,weight_decay=0.0001,batch_size=256,lr_schedule=cosine | `fef2048168` | {"train.learning_rate": 0.0003, "train.weight_decay": 0.0001, "train.lr_schedule": "cosine", "centralized.epochs": 100, "centralized.select_every": 5, "eval.skip_test": true} |
| learning_rate=0.0003,weight_decay=0.001,batch_size=128,lr_schedule=constant | `63a7f0e7c1` | {"train.batch_size": 128, "train.learning_rate": 0.0003, "train.weight_decay": 0.001, "train.lr_schedule": "constant", "centralized.epochs": 100, "centralized.select_every": 5, "eval.skip_test": true} |
| learning_rate=0.0003,weight_decay=0.001,batch_size=128,lr_schedule=cosine | `6d9aef7c53` | {"train.batch_size": 128, "train.learning_rate": 0.0003, "train.weight_decay": 0.001, "train.lr_schedule": "cosine", "centralized.epochs": 100, "centralized.select_every": 5, "eval.skip_test": true} |
| learning_rate=0.0003,weight_decay=0.001,batch_size=256,lr_schedule=constant | `2d92df6184` | {"train.learning_rate": 0.0003, "train.weight_decay": 0.001, "train.lr_schedule": "constant", "centralized.epochs": 100, "centralized.select_every": 5, "eval.skip_test": true} |
| learning_rate=0.0003,weight_decay=0.001,batch_size=256,lr_schedule=cosine | `f28bf2b621` | {"train.learning_rate": 0.0003, "train.weight_decay": 0.001, "train.lr_schedule": "cosine", "centralized.epochs": 100, "centralized.select_every": 5, "eval.skip_test": true} |
| learning_rate=0.001,weight_decay=1e-05,batch_size=128,lr_schedule=constant | `8c000c7a24` | {"train.batch_size": 128, "train.lr_schedule": "constant", "centralized.epochs": 100, "centralized.select_every": 5, "eval.skip_test": true} |
| learning_rate=0.001,weight_decay=1e-05,batch_size=128,lr_schedule=cosine | `5fd146b4d1` | {"train.batch_size": 128, "train.lr_schedule": "cosine", "centralized.epochs": 100, "centralized.select_every": 5, "eval.skip_test": true} |
| learning_rate=0.001,weight_decay=1e-05,batch_size=256,lr_schedule=constant | `f8c72ef1ae` | {"train.lr_schedule": "constant", "centralized.epochs": 100, "centralized.select_every": 5, "eval.skip_test": true} |
| learning_rate=0.001,weight_decay=1e-05,batch_size=256,lr_schedule=cosine | `0315a4c213` | {"train.lr_schedule": "cosine", "centralized.epochs": 100, "centralized.select_every": 5, "eval.skip_test": true} |
| learning_rate=0.001,weight_decay=0.0001,batch_size=128,lr_schedule=constant | `767c391c47` | {"train.batch_size": 128, "train.weight_decay": 0.0001, "train.lr_schedule": "constant", "centralized.epochs": 100, "centralized.select_every": 5, "eval.skip_test": true} |
| learning_rate=0.001,weight_decay=0.0001,batch_size=128,lr_schedule=cosine | `e42fdabfae` | {"train.batch_size": 128, "train.weight_decay": 0.0001, "train.lr_schedule": "cosine", "centralized.epochs": 100, "centralized.select_every": 5, "eval.skip_test": true} |
| learning_rate=0.001,weight_decay=0.0001,batch_size=256,lr_schedule=constant | `1314bd44f7` | {"train.weight_decay": 0.0001, "train.lr_schedule": "constant", "centralized.epochs": 100, "centralized.select_every": 5, "eval.skip_test": true} |
| learning_rate=0.001,weight_decay=0.0001,batch_size=256,lr_schedule=cosine | `c936470abe` | {"train.weight_decay": 0.0001, "train.lr_schedule": "cosine", "centralized.epochs": 100, "centralized.select_every": 5, "eval.skip_test": true} |
| learning_rate=0.001,weight_decay=0.001,batch_size=128,lr_schedule=constant | `8fdb83b26f` | {"train.batch_size": 128, "train.weight_decay": 0.001, "train.lr_schedule": "constant", "centralized.epochs": 100, "centralized.select_every": 5, "eval.skip_test": true} |
| learning_rate=0.001,weight_decay=0.001,batch_size=128,lr_schedule=cosine | `55e9b67483` | {"train.batch_size": 128, "train.weight_decay": 0.001, "train.lr_schedule": "cosine", "centralized.epochs": 100, "centralized.select_every": 5, "eval.skip_test": true} |
| learning_rate=0.001,weight_decay=0.001,batch_size=256,lr_schedule=constant | `b750e12e93` | {"train.weight_decay": 0.001, "train.lr_schedule": "constant", "centralized.epochs": 100, "centralized.select_every": 5, "eval.skip_test": true} |
| learning_rate=0.001,weight_decay=0.001,batch_size=256,lr_schedule=cosine | `d22138b18d` | {"train.weight_decay": 0.001, "train.lr_schedule": "cosine", "centralized.epochs": 100, "centralized.select_every": 5, "eval.skip_test": true} |
| learning_rate=0.003,weight_decay=1e-05,batch_size=128,lr_schedule=constant | `1f873b5bc9` | {"train.batch_size": 128, "train.learning_rate": 0.003, "train.lr_schedule": "constant", "centralized.epochs": 100, "centralized.select_every": 5, "eval.skip_test": true} |
| learning_rate=0.003,weight_decay=1e-05,batch_size=128,lr_schedule=cosine | `4af01ae87c` | {"train.batch_size": 128, "train.learning_rate": 0.003, "train.lr_schedule": "cosine", "centralized.epochs": 100, "centralized.select_every": 5, "eval.skip_test": true} |
| learning_rate=0.003,weight_decay=1e-05,batch_size=256,lr_schedule=constant | `5b5e53bfe3` | {"train.learning_rate": 0.003, "train.lr_schedule": "constant", "centralized.epochs": 100, "centralized.select_every": 5, "eval.skip_test": true} |
| learning_rate=0.003,weight_decay=1e-05,batch_size=256,lr_schedule=cosine | `91c0632925` | {"train.learning_rate": 0.003, "train.lr_schedule": "cosine", "centralized.epochs": 100, "centralized.select_every": 5, "eval.skip_test": true} |
| learning_rate=0.003,weight_decay=0.0001,batch_size=128,lr_schedule=constant | `f777e1d497` | {"train.batch_size": 128, "train.learning_rate": 0.003, "train.weight_decay": 0.0001, "train.lr_schedule": "constant", "centralized.epochs": 100, "centralized.select_every": 5, "eval.skip_test": true} |
| learning_rate=0.003,weight_decay=0.0001,batch_size=128,lr_schedule=cosine | `8b62de8959` | {"train.batch_size": 128, "train.learning_rate": 0.003, "train.weight_decay": 0.0001, "train.lr_schedule": "cosine", "centralized.epochs": 100, "centralized.select_every": 5, "eval.skip_test": true} |
| learning_rate=0.003,weight_decay=0.0001,batch_size=256,lr_schedule=constant | `2d05e27caa` | {"train.learning_rate": 0.003, "train.weight_decay": 0.0001, "train.lr_schedule": "constant", "centralized.epochs": 100, "centralized.select_every": 5, "eval.skip_test": true} |
| learning_rate=0.003,weight_decay=0.0001,batch_size=256,lr_schedule=cosine | `c59fad6ac9` | {"train.learning_rate": 0.003, "train.weight_decay": 0.0001, "train.lr_schedule": "cosine", "centralized.epochs": 100, "centralized.select_every": 5, "eval.skip_test": true} |
| learning_rate=0.003,weight_decay=0.001,batch_size=128,lr_schedule=constant | `0968922569` | {"train.batch_size": 128, "train.learning_rate": 0.003, "train.weight_decay": 0.001, "train.lr_schedule": "constant", "centralized.epochs": 100, "centralized.select_every": 5, "eval.skip_test": true} |
| learning_rate=0.003,weight_decay=0.001,batch_size=128,lr_schedule=cosine | `e0d320ff1f` | {"train.batch_size": 128, "train.learning_rate": 0.003, "train.weight_decay": 0.001, "train.lr_schedule": "cosine", "centralized.epochs": 100, "centralized.select_every": 5, "eval.skip_test": true} |
| learning_rate=0.003,weight_decay=0.001,batch_size=256,lr_schedule=constant | `ffb9277569` | {"train.learning_rate": 0.003, "train.weight_decay": 0.001, "train.lr_schedule": "constant", "centralized.epochs": 100, "centralized.select_every": 5, "eval.skip_test": true} |
| learning_rate=0.003,weight_decay=0.001,batch_size=256,lr_schedule=cosine | `040d1c4963` | {"train.learning_rate": 0.003, "train.weight_decay": 0.001, "train.lr_schedule": "cosine", "centralized.epochs": 100, "centralized.select_every": 5, "eval.skip_test": true} |

### `centralized_tuned` (REVISION; suites: pooled_tuning_final, all_revision)

REVISION (Decision B). Fine-tuned pooled baseline: the configuration selected on validation data by research.tuning from pooled_tuning_grid, retrained with the same 5 seeds and evaluated on the test set once. Same LSTM, data, budget and checkpoint rule as the original centralized baseline, which is kept unchanged.

| grid point | config hash | differs from protocol base |
|---|---|---|
| default | `9c49ab1376` | {"train.batch_size": 128, "train.learning_rate": 0.003, "train.lr_schedule": "cosine", "centralized.epochs": 100, "centralized.select_every": 5} |

### `centralized_optreset` (REVISION; suites: ablations, all_revision)

REVISION (K=1 interpretation). Pooled training with the FedAvg optimizer-reset schedule: identical to centralized except that Adam is re-created every 5 epochs, as a K=1 FedAvg client is every round. Differs from ablation_fedavg_k1 only in the mini-batch shuffle stream and in validating every epoch (the 20 candidate epochs are the same).

| grid point | config hash | differs from protocol base |
|---|---|---|
| default | `8bb5f6f9e1` | {"centralized.epochs": 100, "centralized.select_every": 5, "centralized.optimizer_reset_every": 5} |

### `ablation_fedavg_k1_persist` (REVISION; suites: ablations, all_revision)

REVISION (K=1 interpretation). FedAvg with K=1 and a persistent client optimizer: mathematically pooled training with one Adam state (the original centralized baseline up to shuffle order). Completes the 2x2 design {K=1, K=5} x {reset, persist}.

| grid point | config hash | differs from protocol base |
|---|---|---|
| default | `28aca9d072` | {"fed.num_clients": 1, "fed.optimizer_state": "persist_per_client"} |

### `fixed_compute_reset` (REVISION; suites: fixed_compute, communication, all_revision)

REVISION (reviewer 1, item 4). Fixed-compute communication-frequency sweep: R x E = 100 local epochs, K=5, IID windows, original FedAvg optimizer policy (fresh Adam every round), real TCP loopback transport with measured bytes. Because R also changes the number of optimizer resets, this sweep measures the JOINT effect of communication frequency and reset frequency.

| grid point | config hash | differs from protocol base |
|---|---|---|
| num_rounds=5,local_epochs=20 | `824609fd13` | {"fed.num_rounds": 5, "fed.local_epochs": 20, "fed.optimizer_state": "reset_each_round", "fed.transport": "tcp_loopback", "fed.compute_budget_epochs": 100} |
| num_rounds=10,local_epochs=10 | `e71da34190` | {"fed.num_rounds": 10, "fed.local_epochs": 10, "fed.optimizer_state": "reset_each_round", "fed.transport": "tcp_loopback", "fed.compute_budget_epochs": 100} |
| num_rounds=20,local_epochs=5 | `34ddf424df` | {"fed.optimizer_state": "reset_each_round", "fed.transport": "tcp_loopback", "fed.compute_budget_epochs": 100} |
| num_rounds=25,local_epochs=4 | `f560d7b433` | {"fed.num_rounds": 25, "fed.local_epochs": 4, "fed.optimizer_state": "reset_each_round", "fed.transport": "tcp_loopback", "fed.compute_budget_epochs": 100} |
| num_rounds=50,local_epochs=2 | `7e1620ab4f` | {"fed.num_rounds": 50, "fed.local_epochs": 2, "fed.optimizer_state": "reset_each_round", "fed.transport": "tcp_loopback", "fed.compute_budget_epochs": 100} |
| num_rounds=100,local_epochs=1 | `8da0f1944d` | {"fed.num_rounds": 100, "fed.local_epochs": 1, "fed.optimizer_state": "reset_each_round", "fed.transport": "tcp_loopback", "fed.compute_budget_epochs": 100} |

### `fixed_compute_persist` (REVISION; suites: fixed_compute, communication, all_revision)

REVISION (reviewer 1, item 4). The same sweep with every client keeping its own Adam state across rounds (persist_per_client): the number of optimizer resets is constant (zero) across R, so only the averaging / communication frequency varies.

| grid point | config hash | differs from protocol base |
|---|---|---|
| num_rounds=5,local_epochs=20 | `4d42896dcb` | {"fed.num_rounds": 5, "fed.local_epochs": 20, "fed.optimizer_state": "persist_per_client", "fed.transport": "tcp_loopback", "fed.compute_budget_epochs": 100} |
| num_rounds=10,local_epochs=10 | `198b997422` | {"fed.num_rounds": 10, "fed.local_epochs": 10, "fed.optimizer_state": "persist_per_client", "fed.transport": "tcp_loopback", "fed.compute_budget_epochs": 100} |
| num_rounds=20,local_epochs=5 | `c4eca56bde` | {"fed.optimizer_state": "persist_per_client", "fed.transport": "tcp_loopback", "fed.compute_budget_epochs": 100} |
| num_rounds=25,local_epochs=4 | `8051a4b5cd` | {"fed.num_rounds": 25, "fed.local_epochs": 4, "fed.optimizer_state": "persist_per_client", "fed.transport": "tcp_loopback", "fed.compute_budget_epochs": 100} |
| num_rounds=50,local_epochs=2 | `4db7d6af16` | {"fed.num_rounds": 50, "fed.local_epochs": 2, "fed.optimizer_state": "persist_per_client", "fed.transport": "tcp_loopback", "fed.compute_budget_epochs": 100} |
| num_rounds=100,local_epochs=1 | `61571c4fe3` | {"fed.num_rounds": 100, "fed.local_epochs": 1, "fed.optimizer_state": "persist_per_client", "fed.transport": "tcp_loopback", "fed.compute_budget_epochs": 100} |

### `fedavg_dirichlet_balanced` (REVISION; suites: heterogeneity, all_revision)

REVISION (heterogeneity, label skew ONLY). Dirichlet RUL-bin preferences per client with client sizes held equal (Sinkhorn allocation). Compare with fedavg_dirichlet (label + quantity skew) and fedavg_quantity_matched (quantity only) at the same alpha.

| grid point | config hash | differs from protocol base |
|---|---|---|
| dirichlet_alpha=1.0 | `ffa53c5b71` | {"fed.partition": "dirichlet_balanced", "fed.dirichlet_alpha": 1.0} |
| dirichlet_alpha=0.5 | `fd67bf7fc3` | {"fed.partition": "dirichlet_balanced", "fed.dirichlet_alpha": 0.5} |
| dirichlet_alpha=0.1 | `5d90aef3d7` | {"fed.partition": "dirichlet_balanced", "fed.dirichlet_alpha": 0.1} |

### `local_dirichlet_balanced` (REVISION; suites: heterogeneity, all_revision)

REVISION. Local-only counterpart of fedavg_dirichlet_balanced (same partition per seed).

| grid point | config hash | differs from protocol base |
|---|---|---|
| dirichlet_alpha=1.0 | `959c16d3d4` | {"fed.partition": "dirichlet_balanced", "fed.dirichlet_alpha": 1.0} |
| dirichlet_alpha=0.5 | `60000ae464` | {"fed.partition": "dirichlet_balanced", "fed.dirichlet_alpha": 0.5} |
| dirichlet_alpha=0.1 | `b3da0c7deb` | {"fed.partition": "dirichlet_balanced", "fed.dirichlet_alpha": 0.1} |

### `fedavg_quantity_matched` (REVISION; suites: heterogeneity, all_revision)

REVISION (heterogeneity, quantity skew ONLY). Client sizes copied from the fedavg_dirichlet partition with the same seed and alpha; windows assigned uniformly at random (no label skew).

| grid point | config hash | differs from protocol base |
|---|---|---|
| dirichlet_alpha=1.0 | `49cbca6c38` | {"fed.partition": "quantity_matched", "fed.dirichlet_alpha": 1.0} |
| dirichlet_alpha=0.5 | `11a8dc40b9` | {"fed.partition": "quantity_matched", "fed.dirichlet_alpha": 0.5} |
| dirichlet_alpha=0.1 | `22feb6f140` | {"fed.partition": "quantity_matched", "fed.dirichlet_alpha": 0.1} |

### `local_quantity_matched` (REVISION; suites: heterogeneity, all_revision)

REVISION. Local-only counterpart of fedavg_quantity_matched (same partition per seed).

| grid point | config hash | differs from protocol base |
|---|---|---|
| dirichlet_alpha=1.0 | `f02e1bbbe4` | {"fed.partition": "quantity_matched", "fed.dirichlet_alpha": 1.0} |
| dirichlet_alpha=0.5 | `4b78f6312c` | {"fed.partition": "quantity_matched", "fed.dirichlet_alpha": 0.5} |
| dirichlet_alpha=0.1 | `8fd79f0660` | {"fed.partition": "quantity_matched", "fed.dirichlet_alpha": 0.1} |

## configs\fd002_protocol.json

### `fd002_centralized` (REVISION; suites: fd002_baseline, all_revision)

FD002 alone (234 training / 26 validation engines, 259 test engines), pooled LSTM, same budget and checkpoint rule as FD001 (100 epochs, candidate every 5).

| grid point | config hash | differs from protocol base |
|---|---|---|
| default | `655d066860` | {"centralized.epochs": 100, "centralized.select_every": 5} |

### `fd002_fedavg_engine` (REVISION; suites: fd002_baseline, all_revision)

FD002 alone, FedAvg K=5 with whole-engine ownership (random engine assignment). All clients see all six operating conditions in similar proportions.

| grid point | config hash | differs from protocol base |
|---|---|---|
| default | `c8c51302b1` | {} |

### `fd002_local_engine` (REVISION; suites: fd002_baseline, all_revision)

FD002 alone, local-only counterpart of fd002_fedavg_engine (same partition per seed).

| grid point | config hash | differs from protocol base |
|---|---|---|
| default | `1d7f163856` | {} |

### `regime_centralized` (REVISION; suites: heterogeneity, operating_condition, all_revision)

FD001+FD002 pooled reference: 90 FD001 + 90 FD002 training engines (FD002 engines drawn once with a fixed seed from its 234 non-validation engines; the remaining 144 are unused), 10 + 26 validation engines, 100 + 259 test engines.

| grid point | config hash | differs from protocol base |
|---|---|---|
| default | `97e85d4e52` | {"data.dataset_id": "FD001+FD002", "data.subsets": ["FD001", "FD002"], "data.train_engines_per_subset.FD002": 90, "centralized.epochs": 100, "centralized.select_every": 5} |

### `regime_fedavg` (REVISION; suites: heterogeneity, operating_condition, all_revision)

FD001+FD002, FedAvg K=6, whole-engine ownership with 30 engines per client. regime_purity = fraction of a client's engines drawn from its dominant subset (3 clients FD001-dominant, 3 FD002-dominant): 0.5 = every client mixes both regimes (no regime skew), 1.0 = each client operates in one regime only. Engine ownership and engines per client are identical across purity levels.

| grid point | config hash | differs from protocol base |
|---|---|---|
| regime_purity=0.5 | `f13dfbef2d` | {"data.dataset_id": "FD001+FD002", "data.subsets": ["FD001", "FD002"], "data.train_engines_per_subset.FD002": 90, "fed.num_clients": 6, "fed.partition": "regime_engine", "fed.regime_purity": 0.5} |
| regime_purity=0.8 | `b1fafde132` | {"data.dataset_id": "FD001+FD002", "data.subsets": ["FD001", "FD002"], "data.train_engines_per_subset.FD002": 90, "fed.num_clients": 6, "fed.partition": "regime_engine", "fed.regime_purity": 0.8} |
| regime_purity=1.0 | `4125dd8519` | {"data.dataset_id": "FD001+FD002", "data.subsets": ["FD001", "FD002"], "data.train_engines_per_subset.FD002": 90, "fed.num_clients": 6, "fed.partition": "regime_engine", "fed.regime_purity": 1.0} |

### `regime_local` (REVISION; suites: heterogeneity, operating_condition, all_revision)

FD001+FD002 local-only counterpart of regime_fedavg (same partition per seed and purity).

| grid point | config hash | differs from protocol base |
|---|---|---|
| regime_purity=0.5 | `9c20ca616e` | {"data.dataset_id": "FD001+FD002", "data.subsets": ["FD001", "FD002"], "data.train_engines_per_subset.FD002": 90, "fed.num_clients": 6, "fed.partition": "regime_engine", "fed.regime_purity": 0.5} |
| regime_purity=0.8 | `f4110a4110` | {"data.dataset_id": "FD001+FD002", "data.subsets": ["FD001", "FD002"], "data.train_engines_per_subset.FD002": 90, "fed.num_clients": 6, "fed.partition": "regime_engine", "fed.regime_purity": 0.8} |
| regime_purity=1.0 | `ead3f9b267` | {"data.dataset_id": "FD001+FD002", "data.subsets": ["FD001", "FD002"], "data.train_engines_per_subset.FD002": 90, "fed.num_clients": 6, "fed.partition": "regime_engine", "fed.regime_purity": 1.0} |

