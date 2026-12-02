"""
research/data.py
----------------
Leakage-audited C-MAPSS preprocessing that keeps engine identity for every
window (needed for whole-engine partitions and per-engine test errors).

Protocol (FD001 defaults; see configs/fd001_protocol.json)
---------------------------------------------------------
1. Training RUL label: ``min(max_cycle(unit) - cycle, rul_cap)`` (piece-wise linear).
2. Features: 3 operational settings + 14 sensors (sensors 1,5,6,10,16,18,19
   dropped) = 17 features.  The sensor list is fixed a priori from the
   literature, not selected on validation or test data.
3. Train/validation split at the ENGINE level: ``val_fraction`` of the 100
   training engines (10 engines) drawn with ``np.random.default_rng(val_split_seed)``
   -- identical to the original ``datasets/preprocessing.py`` so the same 10
   engines are held out.  The split is FIXED across run seeds and methods so
   that all methods select checkpoints on exactly the same engines.
4. MinMaxScaler fitted on the 90 training engines only; applied unchanged to
   validation and official test data.
5. Windows: length ``window_size``, stride 1, label = RUL at the window's last
   cycle.  Engines shorter than the window are reported, never silently dropped.
6. Official test set: the last ``window_size`` cycles of each of the 100 test
   engines; ground truth from RUL_FD001.txt, capped at ``rul_cap`` when
   ``cap_test_rul`` is true (common practice; uncapped labels are kept as well).
   The test set is only used for final evaluation of already-selected models.
"""

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

COLUMN_NAMES: List[str] = (
    ["unit", "cycle"] + [f"os_{i}" for i in range(1, 4)] + [f"s_{i}" for i in range(1, 22)]
)


# Operating conditions of C-MAPSS, identified from the MEASURED operational
# settings of every cycle (never from RUL): (round(os_1) [altitude-like],
# round(os_3) [throttle resolver angle]).  FD001/FD003 run only in condition 0;
# FD002/FD004 visit all six.  ``assign_conditions`` checks that every row lies
# within ``COND_TOL`` of one catalogue entry and raises otherwise.
CONDITIONS: List[Tuple[int, int]] = [(0, 100), (10, 100), (20, 100), (25, 60), (35, 100), (42, 100)]
COND_TOL = 0.05
SUBSET_UNIT_OFFSET = {"FD001": 1000, "FD002": 2000, "FD003": 3000, "FD004": 4000}


@dataclass
class WindowSet:
    X: np.ndarray            # (N, W, F) float32
    y: np.ndarray            # (N,) float32, RUL at last window step
    unit: np.ndarray         # (N,) int32, engine id of each window
    cycle: np.ndarray        # (N,) int32, last cycle of each window
    cond_frac: Optional[np.ndarray] = None   # (N, 6) float32, fraction of the window's cycles per condition
    source: Optional[np.ndarray] = None      # (N,) int8, index into PreparedData.meta["subsets"]

    def __len__(self) -> int:
        return len(self.y)

    def subset(self, idx: np.ndarray) -> "WindowSet":
        return WindowSet(self.X[idx], self.y[idx], self.unit[idx], self.cycle[idx],
                         None if self.cond_frac is None else self.cond_frac[idx],
                         None if self.source is None else self.source[idx])


def assign_conditions(df: pd.DataFrame) -> np.ndarray:
    """Operating-condition index (0..5) of every row from its raw operational settings."""
    alt = df["os_1"].to_numpy(dtype=np.float64)
    tra = df["os_3"].to_numpy(dtype=np.float64)
    cat = np.asarray(CONDITIONS, dtype=np.float64)
    d = np.abs(alt[:, None] - cat[None, :, 0]) + np.abs(tra[:, None] - cat[None, :, 1])
    idx = d.argmin(axis=1)
    if (d[np.arange(len(idx)), idx] > COND_TOL).any():
        bad = int((d[np.arange(len(idx)), idx] > COND_TOL).sum())
        raise ValueError(f"{bad} rows do not match any known C-MAPSS operating condition")
    return idx.astype(np.int8)


@dataclass
class PreparedData:
    train: WindowSet
    val: WindowSet
    test: WindowSet
    test_rul_uncapped: np.ndarray
    feature_cols: List[str]
    train_units: List[int]
    val_units: List[int]
    test_units: List[int]
    raw_train_rows: int
    meta: Dict = field(default_factory=dict)


def load_raw(dataset_id: str, split: str, data_dir: str) -> pd.DataFrame:
    path = os.path.join(data_dir, f"{split}_{dataset_id}.txt")
    if not os.path.exists(path):
        raise FileNotFoundError(f"C-MAPSS file not found: {path}")
    df = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    if df.shape[1] != len(COLUMN_NAMES):
        raise ValueError(f"{path}: expected {len(COLUMN_NAMES)} columns, found {df.shape[1]}")
    df.columns = COLUMN_NAMES
    if df.isna().any().any():
        raise ValueError(f"{path}: contains missing values")
    df["unit"] = df["unit"].astype(int)
    df["cycle"] = df["cycle"].astype(int)
    for unit, g in df.groupby("unit"):
        c = g["cycle"].to_numpy()
        if not np.array_equal(c, np.arange(1, len(c) + 1)):
            raise ValueError(f"{path}: engine {unit} cycles are not 1..T in order")
    return df


def add_train_rul(df: pd.DataFrame, rul_cap: int) -> pd.DataFrame:
    max_cycle = df.groupby("unit")["cycle"].transform("max")
    df = df.copy()
    df["rul"] = (max_cycle - df["cycle"]).clip(upper=rul_cap).astype(np.float32)
    return df


def feature_columns(drop_sensors: List[int]) -> List[str]:
    drop = {f"s_{i}" for i in drop_sensors}
    return [c for c in COLUMN_NAMES if c not in ("unit", "cycle") and c not in drop]


def split_engines(units: List[int], val_fraction: float, seed: int) -> Tuple[List[int], List[int]]:
    """Same draw as the original preprocessing (np.random.default_rng(seed).choice)."""
    units = sorted(units)
    n_val = max(1, int(len(units) * val_fraction))
    rng = np.random.default_rng(seed)
    val = sorted(int(u) for u in rng.choice(units, size=n_val, replace=False))
    train = [int(u) for u in units if u not in set(val)]
    return train, val


def _cond_frac(cond: np.ndarray) -> np.ndarray:
    return (np.bincount(cond.astype(np.int64), minlength=len(CONDITIONS)) / len(cond)).astype(np.float32)


def make_windows(df: pd.DataFrame, cols: List[str], window: int, stride: int) -> WindowSet:
    """Sliding windows; if ``df`` has ``cond``/``source`` columns, per-window condition
    fractions and the source subset are recorded as well (X and y are unaffected)."""
    Xs, ys, us, cs, cf, src = [], [], [], [], [], []
    has_cond, has_src = "cond" in df.columns, "source" in df.columns
    short = []
    for unit, g in df.groupby("unit", sort=True):
        g = g.sort_values("cycle")
        F = g[cols].to_numpy(dtype=np.float32)
        Y = g["rul"].to_numpy(dtype=np.float32)
        C = g["cycle"].to_numpy()
        K = g["cond"].to_numpy() if has_cond else None
        T = len(g)
        if T < window:
            short.append(int(unit))
            continue
        for s in range(0, T - window + 1, stride):
            e = s + window
            Xs.append(F[s:e]); ys.append(Y[e - 1]); us.append(int(unit)); cs.append(int(C[e - 1]))
            if has_cond:
                cf.append(_cond_frac(K[s:e]))
            if has_src:
                src.append(int(g["source"].iloc[0]))
    if short:
        raise ValueError(f"Training/validation engines shorter than window {window}: {short}")
    return WindowSet(np.stack(Xs).astype(np.float32), np.asarray(ys, np.float32),
                     np.asarray(us, np.int32), np.asarray(cs, np.int32),
                     np.stack(cf) if has_cond else None, np.asarray(src, np.int8) if has_src else None)


def make_test_windows(test_df: pd.DataFrame, rul: np.ndarray, cols: List[str], window: int,
                      rul_cap: Optional[int]) -> Tuple[WindowSet, np.ndarray]:
    units = sorted(test_df["unit"].unique())
    if len(units) != len(rul):
        raise ValueError(f"Test engines ({len(units)}) != RUL rows ({len(rul)})")
    Xs, cs, cf, src = [], [], [], []
    has_cond, has_src = "cond" in test_df.columns, "source" in test_df.columns
    for unit in units:
        g = test_df[test_df["unit"] == unit].sort_values("cycle")
        F = g[cols].to_numpy(dtype=np.float32)
        K = g["cond"].to_numpy() if has_cond else None
        if len(F) < window:
            # Not triggered for FD001 (shortest test engine has 31 cycles); FD002
            # has 6 test engines shorter than 30 cycles.  Padding repeats the first
            # observed row rather than inserting zeros (out-of-distribution).
            F = np.vstack([np.repeat(F[:1], window - len(F), axis=0), F])
            if has_cond:
                K = np.concatenate([np.repeat(K[:1], window - len(K)), K])
        Xs.append(F[-window:])
        cs.append(int(g["cycle"].max()))
        if has_cond:
            cf.append(_cond_frac(K[-window:]))
        if has_src:
            src.append(int(g["source"].iloc[0]))
    y_unc = rul.astype(np.float32)
    y = np.minimum(y_unc, rul_cap).astype(np.float32) if rul_cap is not None else y_unc
    ws = WindowSet(np.stack(Xs).astype(np.float32), y, np.asarray(units, np.int32), np.asarray(cs, np.int32),
                   np.stack(cf) if has_cond else None, np.asarray(src, np.int8) if has_src else None)
    return ws, y_unc


def data_size_report(d: "PreparedData") -> Dict:
    """Byte sizes of the actual training arrays (what centralising the data would move).

    ``windows``: the float32 window tensor + float32 labels exactly as trained on.
    ``cycle_table``: the un-windowed per-cycle table of the training engines
    (features + label, float32) from which the server could rebuild the windows;
    this is the representation behind the manuscript-v1 "1.3 MB" figure.
    """
    nF = len(d.feature_cols)
    xb, yb = int(d.train.X.nbytes), int(d.train.y.nbytes)
    cyc_feat, cyc_lab = int(d.raw_train_rows * nF * 4), int(d.raw_train_rows * 4)
    return {
        "n_train_windows": int(len(d.train)), "window_shape": list(d.train.X.shape[1:]), "dtype": str(d.train.X.dtype),
        "windows_feature_bytes": xb, "windows_label_bytes": yb, "windows_total_bytes": xb + yb,
        "windows_total_MB": (xb + yb) / 1e6, "windows_total_MiB": (xb + yb) / 2 ** 20,
        "windows_feature_MB": xb / 1e6, "windows_feature_MiB": xb / 2 ** 20,
        "metadata_note": "No metadata (engine ids, cycle numbers, scaler) included; engine id + cycle as int32 "
                         f"would add {8 * len(d.train)} bytes for windows or {8 * d.raw_train_rows} for the cycle table.",
        "n_train_cycle_rows": int(d.raw_train_rows),
        "cycle_table_feature_bytes": cyc_feat, "cycle_table_label_bytes": cyc_lab,
        "cycle_table_total_bytes": cyc_feat + cyc_lab, "cycle_table_total_MB": (cyc_feat + cyc_lab) / 1e6,
        "cycle_table_total_MiB": (cyc_feat + cyc_lab) / 2 ** 20,
    }


def prepare_data(data_cfg: Dict, data_dir: str) -> PreparedData:
    if data_cfg.get("subsets"):
        return prepare_multi(data_cfg, data_dir)
    ds = data_cfg["dataset_id"]
    cols = feature_columns(data_cfg["drop_sensors"])
    train_raw = add_train_rul(load_raw(ds, "train", data_dir), data_cfg["rul_cap"])
    test_raw = load_raw(ds, "test", data_dir)
    # Condition labels from the raw settings (metadata only; not a model input).
    train_raw["cond"] = assign_conditions(train_raw)
    test_raw["cond"] = assign_conditions(test_raw)
    rul = pd.read_csv(os.path.join(data_dir, f"RUL_{ds}.txt"), header=None, sep=r"\s+").iloc[:, 0].to_numpy()

    tr_units, va_units = split_engines(sorted(train_raw["unit"].unique()), data_cfg["val_fraction"],
                                       data_cfg["val_split_seed"])
    tr_df = train_raw[train_raw["unit"].isin(tr_units)]
    va_df = train_raw[train_raw["unit"].isin(va_units)]

    scaler = MinMaxScaler((0, 1)).fit(tr_df[cols].to_numpy())   # training engines only
    def _scale(df):
        df = df.copy()
        df[cols] = scaler.transform(df[cols].to_numpy()).astype(np.float32)
        return df

    W, S = data_cfg["window_size"], data_cfg["stride"]
    train = make_windows(_scale(tr_df), cols, W, S)
    val = make_windows(_scale(va_df), cols, W, S)
    test, y_unc = make_test_windows(_scale(test_raw), rul, cols, W,
                                    data_cfg["rul_cap"] if data_cfg["cap_test_rul"] else None)

    pd_ = PreparedData(train=train, val=val, test=test, test_rul_uncapped=y_unc, feature_cols=cols,
                       train_units=tr_units, val_units=va_units,
                       test_units=[int(u) for u in test.unit], raw_train_rows=len(tr_df))
    pd_.meta = {
        "dataset_id": ds, "n_features": len(cols), "feature_cols": cols,
        "n_train_engines": len(tr_units), "n_val_engines": len(va_units), "n_test_engines": len(test),
        "val_units": va_units, "n_train_windows": len(train), "n_val_windows": len(val),
        "scaler": "MinMaxScaler(0,1) fitted on training engines only",
        "scaler_data_min": scaler.data_min_.tolist(), "scaler_data_max": scaler.data_max_.tolist(),
        "constant_train_features": [c for c, lo, hi in zip(cols, scaler.data_min_, scaler.data_max_) if hi == lo],
        "test_rul_capped": bool(data_cfg["cap_test_rul"]),
        "raw_train_rows": len(tr_df),
        "subsets": [ds], "normalization": "minmax_global",
    }
    validate_prepared(pd_, data_cfg)
    return pd_


def _split_and_cap(units: List[int], data_cfg: Dict, ds: str) -> Tuple[List[int], List[int], List[int]]:
    """Engine-level split (same draw as FD001) and optional cap on training engines.

    The cap (``train_engines_per_subset``) keeps a random, seeded subset of the
    remaining training engines so that sub-datasets contribute equal engine
    counts in the operating-regime experiments; capped-out engines are unused
    (never moved to validation or test) and recorded in ``meta``.
    """
    tr, va = split_engines(units, data_cfg["val_fraction"], data_cfg["val_split_seed"])
    cap = (data_cfg.get("train_engines_per_subset") or {}).get(ds)
    unused: List[int] = []
    if cap is not None and cap < len(tr):
        from research.partition import derive_seed
        rng = np.random.default_rng(derive_seed(data_cfg["val_split_seed"], "train_engine_cap", ds))
        keep = sorted(int(u) for u in rng.choice(tr, size=int(cap), replace=False))
        unused = [u for u in tr if u not in set(keep)]
        tr = keep
    return tr, va, unused


def prepare_multi(data_cfg: Dict, data_dir: str) -> PreparedData:
    """FD002 / multi-subset preprocessing with operating-condition-aware normalisation.

    * engines are namespaced: id = SUBSET_UNIT_OFFSET[subset] + original unit;
    * engine-level train/val split per subset with the FD001 rule;
    * ``normalization = condition_zscore``: each sensor is z-scored with the mean
      and SD of its operating condition, computed on training engines only;
      the 3 operational settings are min-max scaled on training engines only (so
      the model still sees the regime).  Sensors constant within a condition are
      set to 0 for that condition and listed in ``meta``.  Feature set and
      dimension (17) are identical to FD001, so the same LSTM is used.
    """
    if data_cfg.get("normalization", "condition_zscore") != "condition_zscore":
        raise ValueError("multi-subset data requires normalization=condition_zscore")
    cols = feature_columns(data_cfg["drop_sensors"])
    os_cols = [c for c in cols if c.startswith("os_")]
    s_cols = [c for c in cols if c.startswith("s_")]
    cap_rul = data_cfg["rul_cap"]
    trs, vas, tes, ruls = [], [], [], []
    split_meta = {}
    for si, ds in enumerate(data_cfg["subsets"]):
        off = SUBSET_UNIT_OFFSET[ds]
        tr_raw = add_train_rul(load_raw(ds, "train", data_dir), cap_rul)
        te_raw = load_raw(ds, "test", data_dir)
        rul = pd.read_csv(os.path.join(data_dir, f"RUL_{ds}.txt"), header=None, sep=r"\s+").iloc[:, 0].to_numpy()
        for df in (tr_raw, te_raw):
            df["cond"] = assign_conditions(df)
            df["source"] = si
        tr_u, va_u, unused = _split_and_cap(sorted(tr_raw["unit"].unique()), data_cfg, ds)
        split_meta[ds] = {"train_units": [off + u for u in tr_u], "val_units": [off + u for u in va_u],
                          "unused_train_units": [off + u for u in unused],
                          "n_test_engines": int(te_raw["unit"].nunique())}
        tr_df = tr_raw[tr_raw["unit"].isin(tr_u)].copy()
        va_df = tr_raw[tr_raw["unit"].isin(va_u)].copy()
        for df in (tr_df, va_df, te_raw):
            df["unit"] = df["unit"] + off
        trs.append(tr_df); vas.append(va_df); tes.append(te_raw); ruls.append(rul)
    tr_all = pd.concat(trs, ignore_index=True)

    # ---- normalisation fitted on training engines only
    os_min = tr_all[os_cols].min().to_numpy(np.float64)
    os_rng = tr_all[os_cols].max().to_numpy(np.float64) - os_min
    os_rng[os_rng == 0] = 1.0                      # constant setting (e.g. os_3 in FD001) -> 0
    stats, const = {}, {}
    for c, g in tr_all.groupby("cond"):
        mu = g[s_cols].mean().to_numpy(np.float64)
        sd = g[s_cols].std(ddof=0).to_numpy(np.float64)
        const[int(c)] = [s for s, v in zip(s_cols, sd) if v < 1e-8]
        sd[sd < 1e-8] = np.inf                     # -> z = 0 for constant sensors
        stats[int(c)] = (mu, sd)

    def _norm(df):
        df = df.copy()
        missing = set(df["cond"].unique()) - set(stats)
        if missing:
            raise ValueError(f"Operating conditions {sorted(missing)} absent from training engines")
        df[os_cols] = ((df[os_cols].to_numpy(np.float64) - os_min) / os_rng).astype(np.float32)
        S = df[s_cols].to_numpy(np.float64)
        out = np.empty_like(S)
        cond = df["cond"].to_numpy()
        for c, (mu, sd) in stats.items():
            m = cond == c
            out[m] = (S[m] - mu) / sd
        df[s_cols] = out.astype(np.float32)
        return df

    W, S_ = data_cfg["window_size"], data_cfg["stride"]
    train = make_windows(_norm(tr_all), cols, W, S_)
    val = make_windows(_norm(pd.concat(vas, ignore_index=True)), cols, W, S_)
    tests, uncs, padded = [], [], []
    for te, rul in zip(tes, ruls):
        padded += [int(u) for u, n in te.groupby("unit").size().items() if n < W]
        ws, yu = make_test_windows(_norm(te), rul, cols, W, cap_rul if data_cfg["cap_test_rul"] else None)
        tests.append(ws); uncs.append(yu)
    test = WindowSet(*[np.concatenate([getattr(t, f) for t in tests]) for f in
                       ("X", "y", "unit", "cycle", "cond_frac", "source")])
    y_unc = np.concatenate(uncs)
    tr_units = sorted(int(u) for u in tr_all["unit"].unique())
    va_units = sorted(int(u) for v in vas for u in v["unit"].unique())
    pd_ = PreparedData(train=train, val=val, test=test, test_rul_uncapped=y_unc, feature_cols=cols,
                       train_units=tr_units, val_units=va_units, test_units=[int(u) for u in test.unit],
                       raw_train_rows=len(tr_all))
    pd_.meta = {
        "dataset_id": data_cfg["dataset_id"], "subsets": list(data_cfg["subsets"]),
        "n_features": len(cols), "feature_cols": cols,
        "n_train_engines": len(tr_units), "n_val_engines": len(va_units), "n_test_engines": len(test),
        "val_units": va_units, "n_train_windows": len(train), "n_val_windows": len(val),
        "split_per_subset": split_meta,
        "normalization": "condition_zscore",
        "scaler": "operational settings: min-max on training engines; sensors: per-condition z-score "
                  "(mean/SD of training-engine rows in that condition)",
        "constant_sensors_per_condition": {str(CONDITIONS[c]): v for c, v in const.items()},
        "conditions_catalogue": [list(c) for c in CONDITIONS],
        "test_engines_padded": padded,
        "test_rul_capped": bool(data_cfg["cap_test_rul"]),
        "raw_train_rows": len(tr_all),
        "windows_per_subset": {ds: int((train.source == i).sum()) for i, ds in enumerate(data_cfg["subsets"])},
    }
    validate_prepared(pd_, data_cfg)
    return pd_


def validate_prepared(d: PreparedData, data_cfg: Dict) -> None:
    """Sanity checks that would expose leakage or malformed data."""
    F = len(d.feature_cols)
    for name, ws in (("train", d.train), ("val", d.val), ("test", d.test)):
        if ws.X.ndim != 3 or ws.X.shape[1] != data_cfg["window_size"] or ws.X.shape[2] != F:
            raise ValueError(f"{name}: bad window shape {ws.X.shape}")
        if not (np.isfinite(ws.X).all() and np.isfinite(ws.y).all()):
            raise ValueError(f"{name}: non-finite values")
        if (ws.y < 0).any():
            raise ValueError(f"{name}: negative RUL labels")
        if name != "test" and (ws.y > data_cfg["rul_cap"]).any():
            raise ValueError(f"{name}: RUL above cap")
    if set(d.train_units) & set(d.val_units):
        raise AssertionError("Engine overlap between train and validation")
    if set(np.unique(d.train.unit)) != set(d.train_units) or set(np.unique(d.val.unit)) != set(d.val_units):
        raise AssertionError("Window engine ids do not match the engine split")
    if len(np.unique(d.test.unit)) != len(d.test):
        raise AssertionError("Test set must contain exactly one window per test engine")


_CACHE: Dict[str, PreparedData] = {}


def get_data(data_cfg: Dict, data_dir: str) -> PreparedData:
    """In-process cache keyed on the data config (preprocessing takes ~1 s)."""
    import json
    key = json.dumps(data_cfg, sort_keys=True)
    if key not in _CACHE:
        _CACHE[key] = prepare_data(data_cfg, data_dir)
    return _CACHE[key]
