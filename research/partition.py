"""
research/partition.py
---------------------
Client partitioning of the training windows.  Every partition assigns EVERY
training window to exactly one client (no window is discarded or duplicated);
this is asserted.  Total training data is therefore constant across K.

iid_window
    Random permutation of all windows, split into K near-equal shards.  Windows
    of one engine are spread over all clients (an engine's trajectory is NOT
    owned by a single client).
dirichlet_window
    Label-skew partition: RUL is binned into ``n_rul_bins`` equal-width bins on
    [0, rul_cap]; for each bin, client proportions ~ Dirichlet(alpha * 1_K).
    This changes BOTH the RUL distribution and the number of windows per client
    (quantity skew), and still spreads engines over clients.
engine
    Whole-engine ownership: training engines are randomly permuted (seeded) and
    split into K near-equal groups; a client holds all windows of its engines.

Revision partitions (added for the reviewer-requested controlled comparisons;
each varies ONE factor relative to ``iid_window`` / ``engine``):

quantity_window      (quantity skew only)
    Client sizes ~ Dirichlet(quantity_alpha * 1_K) of all windows; windows are
    assigned uniformly at random, so every client's RUL distribution matches
    the pool in expectation.  Engines are spread over clients as in iid_window.
quantity_matched     (quantity skew only, matched to a label-skew partition)
    Client sizes are copied from the ``dirichlet_window`` partition with the
    same seed and ``dirichlet_alpha``; windows are then assigned uniformly at
    random.  Together with dirichlet_balanced this gives a 2 x 2 design:
    iid_window (neither) / quantity_matched (quantity) / dirichlet_balanced
    (label) / dirichlet_window (label + quantity).
dirichlet_balanced   (label skew only)
    Each client draws RUL-bin preferences ~ Dirichlet(alpha * 1_B); Sinkhorn
    scaling then finds the client x bin allocation closest (in KL) to those
    preferences whose row sums are the near-equal iid_window client sizes and
    whose column sums are the bin counts.  Client sizes are therefore (almost)
    equal -- integer rounding moves at most n_rul_bins windows per client.
regime_engine        (operating-regime skew at fixed engine ownership/quantity)
    For multi-subset data (FD001+FD002): every client owns the same number of
    whole engines; half of the clients draw a fraction ``regime_purity`` of
    their engines from subset 0 and the rest from subset 1, the other half the
    reverse.  purity 0.5 = regime-mixed clients, 1.0 = each client sees one
    operating regime only (FD001: 1 condition; FD002: 6 conditions).

Minimum-client-size safeguard: if any client receives fewer than
``min_client_windows`` windows, the partition is redrawn with the same RNG
stream (attempt counter recorded).  After ``max_partition_attempts`` failures a
``PartitionError`` is raised -- data are never silently dropped.
"""

from typing import Dict, List, Optional

import numpy as np

from research.data import WindowSet


class PartitionError(RuntimeError):
    pass


def derive_seed(seed: int, *keys) -> int:
    """Deterministic, independent sub-seed for a named randomness stream."""
    ints = [int(seed)] + [sum((i + 1) * ord(ch) for i, ch in enumerate(str(k))) for k in keys]
    return int(np.random.SeedSequence(ints).generate_state(1)[0])


def iid_window(n: int, k: int, rng: np.random.Generator) -> List[np.ndarray]:
    return [np.sort(c) for c in np.array_split(rng.permutation(n), k)]


def rul_bins(y: np.ndarray, rul_cap: float, n_bins: int) -> np.ndarray:
    edges = np.linspace(0.0, float(rul_cap), n_bins + 1)
    return np.clip(np.digitize(y, edges[1:-1], right=False), 0, n_bins - 1)


def dirichlet_window(y: np.ndarray, k: int, alpha: float, rul_cap: float, n_bins: int,
                     rng: np.random.Generator) -> List[np.ndarray]:
    bins = rul_bins(y, rul_cap, n_bins)
    parts: List[List[int]] = [[] for _ in range(k)]
    for b in range(n_bins):
        idx = np.flatnonzero(bins == b)
        if len(idx) == 0:
            continue
        idx = rng.permutation(idx)
        p = rng.dirichlet(np.full(k, float(alpha)))
        cuts = (np.cumsum(p)[:-1] * len(idx)).astype(int)
        for cid, chunk in enumerate(np.split(idx, cuts)):
            parts[cid].extend(chunk.tolist())
    return [np.sort(np.asarray(p, dtype=np.int64)) for p in parts]


def engine_groups(units: List[int], k: int, rng: np.random.Generator) -> List[List[int]]:
    if k > len(units):
        raise PartitionError(f"Cannot give {len(units)} engines to {k} clients")
    perm = rng.permutation(np.asarray(sorted(units)))
    return [sorted(int(u) for u in g) for g in np.array_split(perm, k)]


def largest_remainder(weights: np.ndarray, total: int) -> np.ndarray:
    """Integer counts proportional to ``weights`` that sum exactly to ``total``."""
    w = np.asarray(weights, float)
    raw = w / w.sum() * total
    out = np.floor(raw).astype(np.int64)
    rem = total - out.sum()
    if rem > 0:
        out[np.argsort(-(raw - out), kind="stable")[:rem]] += 1
    return out


def quantity_window(n: int, k: int, alpha: float, rng: np.random.Generator) -> List[np.ndarray]:
    sizes = largest_remainder(rng.dirichlet(np.full(k, float(alpha))), n)
    perm = rng.permutation(n)
    return [np.sort(c) for c in np.split(perm, np.cumsum(sizes)[:-1])]


def sinkhorn(P: np.ndarray, row: np.ndarray, col: np.ndarray, iters: int = 5000, tol: float = 1e-9) -> np.ndarray:
    M = P.astype(float).copy()
    for _ in range(iters):
        M *= (row / M.sum(1))[:, None]
        M *= (col / M.sum(0))[None, :]
        if np.abs(M.sum(1) - row).max() < tol * row.max():
            break
    return M


def dirichlet_balanced(y: np.ndarray, k: int, alpha: float, rul_cap: float, n_bins: int,
                       rng: np.random.Generator) -> List[np.ndarray]:
    bins = rul_bins(y, rul_cap, n_bins)
    col = np.bincount(bins, minlength=n_bins).astype(float)
    row = np.array([len(c) for c in np.array_split(np.arange(len(y)), k)], float)
    P = rng.dirichlet(np.full(n_bins, float(alpha)), size=k) + 1e-9      # client x bin preferences
    P[:, col == 0] = 0.0
    M = sinkhorn(P, row, col)
    parts: List[List[int]] = [[] for _ in range(k)]
    for b in range(n_bins):
        idx = np.flatnonzero(bins == b)
        if len(idx) == 0:
            continue
        counts = largest_remainder(M[:, b], len(idx))
        for cid, chunk in enumerate(np.split(rng.permutation(idx), np.cumsum(counts)[:-1])):
            parts[cid].extend(chunk.tolist())
    return [np.sort(np.asarray(p, dtype=np.int64)) for p in parts]


def regime_engine_groups(unit_source: Dict[int, int], k: int, purity: float,
                         rng: np.random.Generator) -> List[List[int]]:
    """Whole-engine partition with controlled per-client regime mix (two subsets)."""
    srcs = sorted(set(unit_source.values()))
    if len(srcs) != 2:
        raise PartitionError(f"regime_engine needs exactly 2 source subsets, found {srcs}")
    pools = {s: list(rng.permutation(sorted(u for u, x in unit_source.items() if x == s))) for s in srcs}
    n_eng = len(unit_source)
    if k % 2 or n_eng % k or len(pools[srcs[0]]) != len(pools[srcs[1]]):
        raise PartitionError(f"regime_engine needs even K dividing the engines and equal engines per subset "
                             f"(K={k}, engines={n_eng}, per subset={[len(pools[s]) for s in srcs]})")
    m = n_eng // k
    a = int(round(float(purity) * m))
    if not (m / 2 <= a <= m):
        raise PartitionError(f"regime_purity must be in [0.5, 1]; got {purity}")
    groups = []
    for c in range(k):
        dom, oth = (srcs[0], srcs[1]) if c < k // 2 else (srcs[1], srcs[0])
        g = [pools[dom].pop() for _ in range(a)] + [pools[oth].pop() for _ in range(m - a)]
        groups.append(sorted(int(u) for u in g))
    if any(pools[s] for s in srcs):
        raise PartitionError("regime_engine left engines unassigned")
    return groups


def partition_param(fed_cfg: Dict):
    """The parameter that enters the partition seed (unchanged for original partitions)."""
    kind = fed_cfg["partition"]
    if kind == "quantity_window":
        return fed_cfg["quantity_alpha"]
    if kind == "regime_engine":
        return fed_cfg["regime_purity"]
    return fed_cfg.get("dirichlet_alpha")


def partition_seed(seed: int, fed_cfg: Dict) -> int:
    return derive_seed(seed, "partition", fed_cfg["partition"], int(fed_cfg["num_clients"]), partition_param(fed_cfg))


def partition(train: WindowSet, fed_cfg: Dict, rul_cap: float, seed: int) -> Dict:
    """Return ``{"indices": [idx_per_client], "attempts": int, "engine_groups": ...}``."""
    k = int(fed_cfg["num_clients"])
    if k < 1:
        raise PartitionError("num_clients must be >= 1")
    kind = fed_cfg["partition"]
    min_n = int(fed_cfg.get("min_client_windows", 1))
    rng = np.random.default_rng(partition_seed(seed, fed_cfg))
    n = len(train)
    groups: Optional[List[List[int]]] = None
    for attempt in range(1, int(fed_cfg.get("max_partition_attempts", 100)) + 1):
        if kind == "iid_window":
            idx = iid_window(n, k, rng)
        elif kind == "dirichlet_window":
            idx = dirichlet_window(train.y, k, fed_cfg["dirichlet_alpha"], rul_cap, fed_cfg["n_rul_bins"], rng)
        elif kind == "engine":
            groups = engine_groups(sorted(set(train.unit.tolist())), k, rng)
            idx = [np.flatnonzero(np.isin(train.unit, g)) for g in groups]
        elif kind == "quantity_window":
            idx = quantity_window(n, k, fed_cfg["quantity_alpha"], rng)
        elif kind == "quantity_matched":
            ref = partition(train, dict(fed_cfg, partition="dirichlet_window"), rul_cap, seed)
            sizes = [len(i) for i in ref["indices"]]
            perm = rng.permutation(n)
            idx = [np.sort(c) for c in np.split(perm, np.cumsum(sizes)[:-1])]
        elif kind == "dirichlet_balanced":
            idx = dirichlet_balanced(train.y, k, fed_cfg["dirichlet_alpha"], rul_cap, fed_cfg["n_rul_bins"], rng)
        elif kind == "regime_engine":
            if train.source is None:
                raise PartitionError("regime_engine requires multi-subset data (window source labels)")
            us = {}
            for u, s in zip(train.unit.tolist(), train.source.tolist()):
                us[int(u)] = int(s)
            groups = regime_engine_groups(us, k, fed_cfg["regime_purity"], rng)
            idx = [np.flatnonzero(np.isin(train.unit, g)) for g in groups]
        else:
            raise PartitionError(f"Unknown partition '{kind}'")
        if min(len(i) for i in idx) >= min_n:
            check_partition(idx, n)
            return {"indices": idx, "attempts": attempt, "engine_groups": groups}
    raise PartitionError(
        f"{kind} (K={k}, alpha={fed_cfg.get('dirichlet_alpha')}): could not satisfy "
        f"min_client_windows={min_n} after {attempt} attempts")


def check_partition(idx: List[np.ndarray], n: int) -> None:
    allidx = np.concatenate(idx) if idx else np.array([], dtype=np.int64)
    if len(allidx) != n or len(np.unique(allidx)) != n:
        raise PartitionError("Partition must cover every training window exactly once")
    if any(len(i) == 0 for i in idx):
        raise PartitionError("Empty client")


def client_stats(train: WindowSet, idx: List[np.ndarray], rul_cap: float, n_bins: int,
                 subsets: Optional[List[str]] = None) -> List[Dict]:
    """Per-client sample/engine counts, RUL-label, operating-condition and source distribution."""
    owners: Dict[int, set] = {}
    for cid, ii in enumerate(idx):
        for u in np.unique(train.unit[ii]):
            owners.setdefault(int(u), set()).add(cid)
    mean_n = len(train) / len(idx)
    pool_h = np.bincount(rul_bins(train.y, rul_cap, n_bins), minlength=n_bins)
    pool_p = pool_h / pool_h.sum()
    rows = []
    for cid, ii in enumerate(idx):
        y = train.y[ii]
        units = np.unique(train.unit[ii])
        hist = np.bincount(rul_bins(y, rul_cap, n_bins), minlength=n_bins)
        p_c = hist / hist.sum()
        extra = {"size_ratio_to_mean": float(len(ii) / mean_n),
                 "rul_bin_tv_vs_pool": float(0.5 * np.abs(p_c - pool_p).sum())}
        if train.cond_frac is not None:
            cd = train.cond_frac[ii].mean(axis=0)
            nz = cd[cd > 0]
            extra.update({"cond_dist": [round(float(x), 4) for x in cd], "cond_dominant": int(cd.argmax()),
                          "cond_entropy_bits": float(-(nz * np.log2(nz)).sum())})
        if train.source is not None:
            names = subsets or [str(i) for i in range(int(train.source.max()) + 1)]
            s = train.source[ii]
            extra.update({f"frac_windows_{nm}": float(np.mean(s == i)) for i, nm in enumerate(names)})
            eng_src = {int(u): int(x) for u, x in zip(train.unit[ii], s)}
            extra.update({f"n_engines_{nm}": int(sum(1 for v in eng_src.values() if v == i)) for i, nm in enumerate(names)})
        rows.append({
            "client_id": cid, "n_windows": int(len(ii)), "share": float(len(ii) / len(train)),
            "n_engines": int(len(units)),
            "n_engines_exclusive": int(sum(1 for u in units if len(owners[int(u)]) == 1)),
            "rul_mean": float(y.mean()), "rul_std": float(y.std()), "rul_min": float(y.min()),
            "rul_q25": float(np.percentile(y, 25)), "rul_median": float(np.median(y)),
            "rul_q75": float(np.percentile(y, 75)), "rul_max": float(y.max()),
            "frac_at_cap": float(np.mean(y >= rul_cap)),
            "rul_bin_counts": hist.tolist(),
            "engines": [int(u) for u in units] if len(units) <= 30 else f"{len(units)} engines",
            **extra,
        })
    return rows
