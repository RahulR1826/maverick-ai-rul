"""
research/stats.py
-----------------
Paired, seed-level statistics for comparisons between methods.

The unit of replication is the TRAINING RUN (one seed).  The 100 FD001 test
engines are NOT independent replicates of a method and are never used as the
sample size of a test (that would treat evaluation noise as training-run
replication and manufacture significance).

For n matched seeds and paired differences d_i = metric(A, seed i) - metric(B, seed i):
  * mean, sample SD (ddof = 1) and the 95 % t-interval of the mean difference,
    mean ± t_{0.975, n-1} * SD / sqrt(n) (t_{0.975,4} = 2.776 for n = 5);
  * wins: number of seeds in which A is lower (better for RMSE / MAE / NASA);
  * exact two-sided sign-flip (paired permutation) p-value of the mean
    difference over all 2^n sign patterns.  With n = 5 the smallest attainable
    two-sided p is 2 / 2^5 = 0.0625, so NO comparison in this study can reach
    p < 0.05 with this test, whatever the effect size; we therefore never claim
    statistical significance and report the effect, its interval and the
    win count instead.
  * the t-interval assumes approximately normal seed-to-seed differences, which
    cannot be checked with 5 values; it is descriptive.
"""

import itertools
from typing import Dict, Sequence

import numpy as np
from scipy import stats as st


def sign_flip_p(diffs: Sequence[float]) -> float:
    """Exact two-sided paired sign-flip p-value of the mean difference."""
    d = np.asarray(diffs, float)
    if len(d) == 0:
        return float("nan")
    obs = abs(d.mean())
    vals = np.array([abs((d * np.array(s)).mean()) for s in itertools.product([1, -1], repeat=len(d))])
    return float(np.mean(vals >= obs - 1e-12))


def min_attainable_p(n: int) -> float:
    return 2.0 / 2 ** n if n > 0 else float("nan")


def t_interval(diffs: Sequence[float], level: float = 0.95):
    d = np.asarray(diffs, float)
    n = len(d)
    if n < 2:
        return float("nan"), float("nan")
    half = st.t.ppf(0.5 + level / 2, n - 1) * d.std(ddof=1) / np.sqrt(n)
    return float(d.mean() - half), float(d.mean() + half)


def paired_summary(a: Dict[int, float], b: Dict[int, float]) -> Dict:
    """``a`` and ``b`` map seed -> metric; only seeds present in both are used."""
    seeds = sorted(set(a) & set(b))
    d = np.array([a[s] - b[s] for s in seeds], float)
    n = len(seeds)
    lo, hi = t_interval(d)
    return {"n_matched_seeds": n, "seeds": seeds,
            "mean_a": float(np.mean([a[s] for s in seeds])) if n else np.nan,
            "mean_b": float(np.mean([b[s] for s in seeds])) if n else np.nan,
            "mean_diff": float(d.mean()) if n else np.nan,
            "sd_diff": float(d.std(ddof=1)) if n > 1 else np.nan,
            "ci95_low": lo, "ci95_high": hi,
            "wins_a_lower": int((d < 0).sum()), "wins_b_lower": int((d > 0).sum()), "ties": int((d == 0).sum()),
            "sign_flip_p_two_sided": sign_flip_p(d), "min_attainable_p": min_attainable_p(n),
            "per_seed_diff": [round(float(x), 4) for x in d],
            "significance_claim": "none (n = %d seeds; minimum attainable two-sided p = %.4f)" % (n, min_attainable_p(n))}


def mean_sd(x: Sequence[float]) -> Dict:
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    return {"n": int(len(x)), "mean": float(x.mean()) if len(x) else np.nan,
            "sd": float(x.std(ddof=1)) if len(x) > 1 else np.nan,
            "min": float(x.min()) if len(x) else np.nan, "max": float(x.max()) if len(x) else np.nan}
