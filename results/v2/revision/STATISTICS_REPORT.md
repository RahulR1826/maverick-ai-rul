# Statistical analysis report

Unit of replication: one training run (seed). Seeds 42, 123, 2026, 3407, 9001, matched across methods (same seed = same initial weights, same partition where methods share one, same mini-batch streams, same validation and test engines).

For every comparison a - b (negative = a better for RMSE/MAE/NASA): mean and sample SD of the per-seed differences, 95 % t-interval of the mean difference (t_{0.975,4} = 2.776; descriptive, assumes near-normal differences), number of seeds in which each side is lower, and the exact two-sided sign-flip p-value over all 2^5 = 32 sign patterns.

**Limitation, stated once and applying to every row:** with five paired seeds the smallest attainable two-sided exact sign-flip p-value is 2/32 = 0.0625. No comparison can therefore be declared statistically significant at the 5 % level with this test, regardless of effect size, and none is. The 100 (FD001) or 359 (FD001+FD002) test engines are evaluation points, not independent training runs, and are never used as the sample size. The reviewers asked for 15-20 seeds; the authors kept the original five seeds, so the statistical power remains limited and effects smaller than roughly one seed-to-seed SD are not resolved.

## Test RMSE (all comparisons; MAE and NASA in tables/T10_statistics.csv)

| comparison (a - b) | checkpoint | n_matched_seeds | mean_a | mean_b | mean_diff | sd_diff | ci95_low | ci95_high | wins_a_lower | wins_b_lower | sign_flip_p_two_sided | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FedAvg-IID - centralized (original) | selected | 5 | 13.24 | 14.46 | -1.22 | 0.56 | -1.92 | -0.52 | 5 | 0 | 0.0625 | complete |
| FedAvg-IID - centralized (original) | final | 5 | 12.88 | 14.82 | -1.94 | 1.11 | -3.32 | -0.56 | 5 | 0 | 0.0625 | complete |
| FedAvg-IID - centralized (tuned) | selected | 5 | 13.24 | 13.65 | -0.41 | 0.40 | -0.91 | 0.09 | 4 | 1 | 0.1250 | complete |
| FedAvg-IID - centralized (tuned) | final | 5 | 12.88 | 14.12 | -1.24 | 0.57 | -1.94 | -0.53 | 5 | 0 | 0.0625 | complete |
| centralized (tuned) - centralized (original) | selected | 5 | 13.65 | 14.46 | -0.81 | 0.56 | -1.50 | -0.12 | 5 | 0 | 0.0625 | complete |
| centralized (tuned) - centralized (original) | final | 5 | 14.12 | 14.82 | -0.70 | 1.64 | -2.73 | 1.33 | 4 | 1 | 0.3125 | complete |
| FedAvg K=1 (reset) - centralized (original) | selected | 5 | 13.94 | 14.46 | -0.52 | 0.78 | -1.49 | 0.45 | 4 | 1 | 0.2500 | complete |
| FedAvg K=1 (reset) - centralized (original) | final | 5 | 15.96 | 14.82 | 1.13 | 1.31 | -0.50 | 2.76 | 2 | 3 | 0.2500 | complete |
| pooled with Adam reset - centralized (original) | selected | 5 | 14.34 | 14.46 | -0.12 | 0.60 | -0.86 | 0.62 | 3 | 2 | 0.8125 | complete |
| pooled with Adam reset - centralized (original) | final | 5 | 15.11 | 14.82 | 0.29 | 0.88 | -0.81 | 1.39 | 2 | 3 | 0.5000 | complete |
| FedAvg K=1 (reset) - pooled with Adam reset | selected | 5 | 13.94 | 14.34 | -0.40 | 1.04 | -1.69 | 0.90 | 4 | 1 | 0.3125 | complete |
| FedAvg K=1 (reset) - pooled with Adam reset | final | 5 | 15.96 | 15.11 | 0.84 | 0.62 | 0.07 | 1.62 | 0 | 5 | 0.0625 | complete |
| FedAvg K=1 (persist) - centralized (original) | selected | 5 | 14.41 | 14.46 | -0.05 | 0.67 | -0.89 | 0.78 | 2 | 3 | 1.0000 | complete |
| FedAvg K=1 (persist) - centralized (original) | final | 5 | 16.00 | 14.82 | 1.17 | 1.46 | -0.64 | 2.99 | 2 | 3 | 0.2500 | complete |
| FedAvg K=5 (persist) - FedAvg K=1 (persist) | selected | 5 | 13.78 | 14.41 | -0.63 | 0.77 | -1.58 | 0.33 | 4 | 1 | 0.1875 | complete |
| FedAvg K=5 (persist) - FedAvg K=1 (persist) | final | 5 | 14.07 | 16.00 | -1.92 | 2.04 | -4.46 | 0.61 | 4 | 1 | 0.1250 | complete |
| FedAvg K=5 (reset) - FedAvg K=1 (reset) | selected | 5 | 13.24 | 13.94 | -0.70 | 1.06 | -2.02 | 0.61 | 3 | 2 | 0.3750 | complete |
| FedAvg K=5 (reset) - FedAvg K=1 (reset) | final | 5 | 12.88 | 15.96 | -3.07 | 1.76 | -5.25 | -0.89 | 5 | 0 | 0.0625 | complete |
| FedAvg K=5 persist - reset (R=20, E=5) | selected | 5 | 13.78 | 13.24 | 0.54 | 0.27 | 0.21 | 0.88 | 0 | 5 | 0.0625 | complete |
| FedAvg K=5 persist - reset (R=20, E=5) | final | 5 | 14.07 | 12.88 | 1.19 | 0.87 | 0.11 | 2.27 | 0 | 5 | 0.0625 | complete |
| FedAvg whole-engine - local-only whole-engine | selected | 5 | 13.87 | 16.28 | -2.41 | 0.48 | -3.00 | -1.82 | 5 | 0 | 0.0625 | complete |
| FedAvg whole-engine - local-only whole-engine | final | 5 | 13.74 | 17.84 | -4.10 | 0.60 | -4.84 | -3.35 | 5 | 0 | 0.0625 | complete |
| FedAvg IID - local-only IID | selected | 5 | 13.24 | 14.58 | -1.34 | 0.42 | -1.86 | -0.83 | 5 | 0 | 0.0625 | complete |
| FedAvg IID - local-only IID | final | 5 | 12.88 | 14.85 | -1.97 | 0.67 | -2.80 | -1.14 | 5 | 0 | 0.0625 | complete |
| FedAvg whole-engine - FedAvg IID | selected | 5 | 13.87 | 13.24 | 0.63 | 0.42 | 0.11 | 1.15 | 0 | 5 | 0.0625 | complete |
| FedAvg whole-engine - FedAvg IID | final | 5 | 13.74 | 12.88 | 0.86 | 0.81 | -0.15 | 1.86 | 0 | 5 | 0.0625 | complete |
| FedAvg label+quantity a=1.0 - FedAvg IID | selected | 5 | 13.35 | 13.24 | 0.11 | 0.35 | -0.32 | 0.54 | 1 | 4 | 0.5625 | complete |
| FedAvg label+quantity a=1.0 - FedAvg IID | final | 5 | 13.38 | 12.88 | 0.50 | 0.56 | -0.19 | 1.19 | 1 | 4 | 0.1250 | complete |
| FedAvg label only a=1.0 - FedAvg IID | selected | 5 | 13.54 | 13.24 | 0.31 | 0.33 | -0.10 | 0.72 | 1 | 4 | 0.1250 | complete |
| FedAvg label only a=1.0 - FedAvg IID | final | 5 | 13.34 | 12.88 | 0.45 | 0.46 | -0.12 | 1.02 | 1 | 4 | 0.1250 | complete |
| FedAvg quantity only a=1.0 - FedAvg IID | selected | 5 | 13.63 | 13.24 | 0.39 | 0.38 | -0.08 | 0.86 | 1 | 4 | 0.1250 | complete |
| FedAvg quantity only a=1.0 - FedAvg IID | final | 5 | 13.13 | 12.88 | 0.25 | 0.34 | -0.18 | 0.67 | 1 | 4 | 0.1875 | complete |
| FedAvg - local-only, label+quantity a=1.0 | selected | 5 | 13.35 | 14.76 | -1.41 | 0.25 | -1.73 | -1.09 | 5 | 0 | 0.0625 | complete |
| FedAvg - local-only, label+quantity a=1.0 | final | 5 | 13.38 | 15.00 | -1.62 | 0.65 | -2.44 | -0.81 | 5 | 0 | 0.0625 | complete |
| FedAvg - local-only, label only a=1.0 | selected | 5 | 13.54 | 14.85 | -1.30 | 0.50 | -1.93 | -0.68 | 5 | 0 | 0.0625 | complete |
| FedAvg - local-only, label only a=1.0 | final | 5 | 13.34 | 15.40 | -2.06 | 0.44 | -2.60 | -1.51 | 5 | 0 | 0.0625 | complete |
| FedAvg - local-only, quantity only a=1.0 | selected | 5 | 13.63 | 14.55 | -0.92 | 0.36 | -1.37 | -0.47 | 5 | 0 | 0.0625 | complete |
| FedAvg - local-only, quantity only a=1.0 | final | 5 | 13.13 | 14.21 | -1.09 | 0.36 | -1.54 | -0.63 | 5 | 0 | 0.0625 | complete |
| FedAvg label+quantity a=0.5 - FedAvg IID | selected | 5 | 13.47 | 13.24 | 0.23 | 0.53 | -0.43 | 0.89 | 2 | 3 | 0.3750 | complete |
| FedAvg label+quantity a=0.5 - FedAvg IID | final | 5 | 13.26 | 12.88 | 0.38 | 0.56 | -0.32 | 1.07 | 1 | 4 | 0.1875 | complete |
| FedAvg label only a=0.5 - FedAvg IID | selected | 5 | 13.38 | 13.24 | 0.14 | 0.32 | -0.26 | 0.54 | 2 | 3 | 0.4375 | complete |
| FedAvg label only a=0.5 - FedAvg IID | final | 5 | 13.24 | 12.88 | 0.36 | 0.26 | 0.04 | 0.67 | 0 | 5 | 0.0625 | complete |
| FedAvg quantity only a=0.5 - FedAvg IID | selected | 5 | 13.52 | 13.24 | 0.28 | 0.42 | -0.24 | 0.81 | 1 | 4 | 0.2500 | complete |
| FedAvg quantity only a=0.5 - FedAvg IID | final | 5 | 13.31 | 12.88 | 0.43 | 0.32 | 0.03 | 0.82 | 0 | 5 | 0.0625 | complete |
| FedAvg - local-only, label+quantity a=0.5 | selected | 5 | 13.47 | 16.37 | -2.90 | 1.94 | -5.31 | -0.50 | 5 | 0 | 0.0625 | complete |
| FedAvg - local-only, label+quantity a=0.5 | final | 5 | 13.26 | 16.61 | -3.35 | 1.98 | -5.81 | -0.89 | 5 | 0 | 0.0625 | complete |
| FedAvg - local-only, label only a=0.5 | selected | 5 | 13.38 | 15.38 | -2.01 | 0.60 | -2.75 | -1.26 | 5 | 0 | 0.0625 | complete |
| FedAvg - local-only, label only a=0.5 | final | 5 | 13.24 | 16.00 | -2.76 | 0.61 | -3.51 | -2.01 | 5 | 0 | 0.0625 | complete |
| FedAvg - local-only, quantity only a=0.5 | selected | 5 | 13.52 | 14.50 | -0.98 | 0.69 | -1.83 | -0.12 | 5 | 0 | 0.0625 | complete |
| FedAvg - local-only, quantity only a=0.5 | final | 5 | 13.31 | 15.17 | -1.86 | 1.28 | -3.44 | -0.27 | 5 | 0 | 0.0625 | complete |
| FedAvg label+quantity a=0.1 - FedAvg IID | selected | 5 | 14.06 | 13.24 | 0.82 | 0.59 | 0.09 | 1.55 | 1 | 4 | 0.1250 | complete |
| FedAvg label+quantity a=0.1 - FedAvg IID | final | 5 | 13.79 | 12.88 | 0.90 | 0.56 | 0.21 | 1.60 | 0 | 5 | 0.0625 | complete |
| FedAvg label only a=0.1 - FedAvg IID | selected | 5 | 13.47 | 13.24 | 0.23 | 0.75 | -0.71 | 1.17 | 3 | 2 | 0.6875 | complete |
| FedAvg label only a=0.1 - FedAvg IID | final | 5 | 13.42 | 12.88 | 0.54 | 0.63 | -0.25 | 1.32 | 1 | 4 | 0.1250 | complete |
| FedAvg quantity only a=0.1 - FedAvg IID | selected | 5 | 13.69 | 13.24 | 0.45 | 0.34 | 0.03 | 0.87 | 0 | 5 | 0.0625 | complete |
| FedAvg quantity only a=0.1 - FedAvg IID | final | 5 | 13.34 | 12.88 | 0.46 | 0.60 | -0.28 | 1.20 | 1 | 4 | 0.1875 | complete |
| FedAvg - local-only, label+quantity a=0.1 | selected | 5 | 14.06 | 20.56 | -6.50 | 3.44 | -10.77 | -2.23 | 5 | 0 | 0.0625 | complete |
| FedAvg - local-only, label+quantity a=0.1 | final | 5 | 13.79 | 21.43 | -7.65 | 3.05 | -11.44 | -3.86 | 5 | 0 | 0.0625 | complete |
| FedAvg - local-only, label only a=0.1 | selected | 5 | 13.47 | 19.35 | -5.88 | 1.50 | -7.75 | -4.02 | 5 | 0 | 0.0625 | complete |
| FedAvg - local-only, label only a=0.1 | final | 5 | 13.42 | 20.45 | -7.03 | 1.55 | -8.96 | -5.10 | 5 | 0 | 0.0625 | complete |
| FedAvg - local-only, quantity only a=0.1 | selected | 5 | 13.69 | 16.68 | -2.99 | 2.26 | -5.80 | -0.18 | 5 | 0 | 0.0625 | complete |
| FedAvg - local-only, quantity only a=0.1 | final | 5 | 13.34 | 17.19 | -3.84 | 2.25 | -6.64 | -1.05 | 5 | 0 | 0.0625 | complete |
| FD001+FD002 FedAvg - local-only, purity 0.5 | selected | 5 | 15.62 | 18.68 | -3.06 | 1.15 | -4.49 | -1.63 | 5 | 0 | 0.0625 | complete |
| FD001+FD002 FedAvg - local-only, purity 0.5 | final | 5 | 17.73 | 20.62 | -2.89 | 0.68 | -3.73 | -2.05 | 5 | 0 | 0.0625 | complete |
| FD001+FD002 FedAvg - local-only, purity 0.8 | selected | 5 | 15.96 | 19.49 | -3.53 | 0.49 | -4.14 | -2.93 | 5 | 0 | 0.0625 | complete |
| FD001+FD002 FedAvg - local-only, purity 0.8 | final | 5 | 17.31 | 21.78 | -4.48 | 1.07 | -5.80 | -3.15 | 5 | 0 | 0.0625 | complete |
| FD001+FD002 FedAvg - local-only, purity 1.0 | selected | 5 | 15.70 | 19.13 | -3.43 | 0.25 | -3.74 | -3.11 | 5 | 0 | 0.0625 | complete |
| FD001+FD002 FedAvg - local-only, purity 1.0 | final | 5 | 17.72 | 21.73 | -4.01 | 0.75 | -4.94 | -3.07 | 5 | 0 | 0.0625 | complete |
| FD001+FD002 FedAvg purity 1.0 - purity 0.5 | selected | 5 | 15.70 | 15.62 | 0.08 | 0.44 | -0.47 | 0.63 | 2 | 3 | 0.6875 | complete |
| FD001+FD002 FedAvg purity 1.0 - purity 0.5 | final | 5 | 17.72 | 17.73 | -0.00 | 0.62 | -0.77 | 0.77 | 3 | 2 | 1.0000 | complete |
| FD001+FD002 FedAvg purity 0.5 - pooled | selected | 5 | 15.62 | 15.88 | -0.26 | 1.10 | -1.62 | 1.10 | 2 | 3 | 0.7500 | complete |
| FD001+FD002 FedAvg purity 0.5 - pooled | final | 5 | 17.73 | 19.64 | -1.91 | 0.50 | -2.53 | -1.29 | 5 | 0 | 0.0625 | complete |
| FD002 FedAvg whole-engine - local-only | selected | 5 | 15.93 | 16.53 | -0.60 | 1.22 | -2.11 | 0.91 | 4 | 1 | 0.4375 | complete |
| FD002 FedAvg whole-engine - local-only | final | 5 | 16.79 | 19.53 | -2.74 | 0.47 | -3.33 | -2.16 | 5 | 0 | 0.0625 | complete |
| FD002 FedAvg whole-engine - pooled | selected | 5 | 15.93 | 14.69 | 1.24 | 0.95 | 0.07 | 2.42 | 1 | 4 | 0.1250 | complete |
| FD002 FedAvg whole-engine - pooled | final | 5 | 16.79 | 18.88 | -2.09 | 1.00 | -3.33 | -0.86 | 5 | 0 | 0.0625 | complete |
| fixed-compute reset R=5 - R=20 | selected | 5 | 13.79 | 13.24 | 0.55 | 0.55 | -0.14 | 1.24 | 1 | 4 | 0.1250 | complete |
| fixed-compute reset R=5 - R=20 | final | 5 | 13.56 | 12.88 | 0.67 | 0.78 | -0.29 | 1.64 | 1 | 4 | 0.1250 | complete |
| fixed-compute persist R=5 - R=20 | selected | 5 | 14.59 | 13.78 | 0.80 | 0.71 | -0.08 | 1.69 | 1 | 4 | 0.1250 | complete |
| fixed-compute persist R=5 - R=20 | final | 5 | 14.20 | 14.07 | 0.13 | 0.58 | -0.59 | 0.84 | 2 | 3 | 0.6875 | complete |
| fixed-compute reset R=10 - R=20 | selected | 5 | 13.42 | 13.24 | 0.18 | 0.55 | -0.50 | 0.87 | 2 | 3 | 0.5000 | complete |
| fixed-compute reset R=10 - R=20 | final | 5 | 13.21 | 12.88 | 0.33 | 0.33 | -0.08 | 0.74 | 1 | 4 | 0.1250 | complete |
| fixed-compute persist R=10 - R=20 | selected | 5 | 14.09 | 13.78 | 0.30 | 0.49 | -0.30 | 0.91 | 2 | 3 | 0.2500 | complete |
| fixed-compute persist R=10 - R=20 | final | 5 | 13.83 | 14.07 | -0.24 | 0.53 | -0.90 | 0.41 | 3 | 2 | 0.3750 | complete |
| fixed-compute reset R=25 - R=20 | selected | 5 | 13.24 | 13.24 | 0.01 | 0.24 | -0.29 | 0.30 | 2 | 3 | 0.9375 | complete |
| fixed-compute reset R=25 - R=20 | final | 5 | 13.17 | 12.88 | 0.29 | 0.30 | -0.09 | 0.66 | 1 | 4 | 0.1875 | complete |
| fixed-compute persist R=25 - R=20 | selected | 5 | 13.83 | 13.78 | 0.05 | 0.76 | -0.89 | 0.99 | 2 | 3 | 0.9375 | complete |
| fixed-compute persist R=25 - R=20 | final | 5 | 14.27 | 14.07 | 0.20 | 0.60 | -0.55 | 0.95 | 2 | 3 | 0.5000 | complete |
| fixed-compute reset R=50 - R=20 | selected | 5 | 13.34 | 13.24 | 0.10 | 0.40 | -0.40 | 0.60 | 3 | 2 | 0.6250 | complete |
| fixed-compute reset R=50 - R=20 | final | 5 | 13.02 | 12.88 | 0.14 | 0.46 | -0.44 | 0.71 | 2 | 3 | 0.5000 | complete |
| fixed-compute persist R=50 - R=20 | selected | 5 | 13.93 | 13.78 | 0.15 | 0.79 | -0.83 | 1.12 | 2 | 3 | 0.6875 | complete |
| fixed-compute persist R=50 - R=20 | final | 5 | 13.89 | 14.07 | -0.19 | 0.71 | -1.07 | 0.70 | 3 | 2 | 0.6250 | complete |
| fixed-compute reset R=100 - R=20 | selected | 5 | 13.10 | 13.24 | -0.14 | 0.39 | -0.62 | 0.34 | 2 | 3 | 0.5000 | complete |
| fixed-compute reset R=100 - R=20 | final | 5 | 12.71 | 12.88 | -0.17 | 0.59 | -0.90 | 0.56 | 3 | 2 | 0.5625 | complete |
| fixed-compute persist R=100 - R=20 | selected | 5 | 13.96 | 13.78 | 0.18 | 0.53 | -0.49 | 0.84 | 2 | 3 | 0.5625 | complete |
| fixed-compute persist R=100 - R=20 | final | 5 | 14.60 | 14.07 | 0.53 | 0.70 | -0.34 | 1.39 | 1 | 4 | 0.1875 | complete |

