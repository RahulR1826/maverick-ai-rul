# Reviewer-revision validation report

Generated 2026-12-02 23:47 by `python -m research.revision` from the run store; PENDING = the runs needed for the check do not exist yet.

| check | result | detail |
|---|---|---|
| Original results/v2 files unchanged | PASS | 639 files hashed before the revision; changed or missing: none |
| Original experiment configurations (content hashes) unchanged | PASS | 27 configurations; differing: none |
| Seed list is exactly [42, 123, 2026, 3407, 9001] in every protocol | PASS |  |
| No completed run uses another seed | PASS | other seeds: none |
| No smoke result in the results store used by the tables | PASS | 0 smoke runs found and rejected |
| Tuning grid runs never evaluated the test set | PASS | 180 tuning runs checked; with test output: none |
| Tuning selection used validation only | PASS | selected learning_rate=0.003,weight_decay=1e-05,batch_size=128,lr_schedule=cosine; 36 configurations; selection value 12.052 |
| Tuned retraining reproduces the tuning-grid validation RMSE (determinism) | PASS | seeds compared: [42, 123, 2026, 3407, 9001] |
| Fixed-compute sweep: R x E = 100 and K = 5 for every grid point | PASS | checked on resolved configs |
| TCP transport is numerically transparent (fixed_compute_reset R=20,E=5 == original fedavg_iid) | PASS | max |difference| in selected test RMSE over 5 seeds = 0.00e+00 |
| Measured payload equals 2KRS*S and sent == received bytes at both ends | PASS | 60 transport runs checked |
| Every revision partition covers all training windows exactly once (sum of client windows) | PASS | 165 runs checked |
| Statistical comparisons pair checkpoints of the same type only | PASS | T10 compares selected with selected and final with final; every table reports both columns separately |
