"""
research/tuning.py
------------------
Validation-only selection for the fine-tuned pooled baseline (Decision B).

python -m research.tuning [--grid pooled_tuning_grid] [--out results/v2]

Reads the completed runs of the tuning grid (which never evaluated the test set,
``eval.skip_test``), ranks every configuration by the MEAN over seeds of the
selected-checkpoint validation RMSE (the same 10 validation engines and the
same candidate-every-5-epochs rule as all other experiments), and writes

  <out>/tuning/<grid>.selection.json   selected grid point + provenance
  <out>/tuning/<grid>.ranking.csv      all configurations, mean/SD/min/max val RMSE

Rules (pre-registered in configs/fd001_protocol.json):
  * every configuration must have results for ALL requested seeds, otherwise
    the selection is refused (no selection on partial grids);
  * no test metric is read -- the script asserts that the grid runs have none;
  * ties are broken by grid order (first listed wins).
``centralized_tuned`` then picks up the selected hyperparameters and is the
only place the selected configuration touches the test set.
"""

import argparse
import datetime as dt
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from research import config as C


class TuningError(RuntimeError):
    pass


def rank_grid(protocol, grid: str, seeds, out_dir: str) -> pd.DataFrame:
    rows = []
    for order, point in enumerate(C.expand_experiment(protocol, grid, out_dir)):
        if not point["config"].get("eval", {}).get("skip_test"):
            raise TuningError(f"{grid} must be a validation-only grid (eval.skip_test = true)")
        vals, missing = [], []
        for seed in seeds:
            rid = C.run_id(point["config"]["method"], point["config_hash"], seed)
            mp = os.path.join(out_dir, "runs", rid, "metrics.json")
            if not os.path.exists(mp):
                missing.append(seed)
                continue
            with open(mp, encoding="utf-8") as f:
                r = json.load(f)
            if r.get("status") != "complete":
                missing.append(seed)
                continue
            if r.get("test_selected") is not None or r.get("test_final") is not None:
                raise TuningError(f"{rid}: tuning run contains test metrics -- refusing to use it")
            vals.append(r["val"]["best_val_rmse"])
        v = np.asarray(vals, float)
        rows.append({"grid_order": order, "grid_label": point["grid_label"], "config_hash": point["config_hash"],
                     **{k: val for k, val in point["grid_point"].items()},
                     "n_seeds": len(vals), "missing_seeds": json.dumps(missing),
                     "val_rmse_mean": v.mean() if len(v) else np.nan,
                     "val_rmse_std": v.std(ddof=1) if len(v) > 1 else np.nan,
                     "val_rmse_min": v.min() if len(v) else np.nan, "val_rmse_max": v.max() if len(v) else np.nan,
                     "per_seed_val_rmse": json.dumps([round(x, 4) for x in vals])})
    df = pd.DataFrame(rows).sort_values(["val_rmse_mean", "grid_order"], na_position="last").reset_index(drop=True)
    df.insert(0, "rank", np.arange(1, len(df) + 1))
    return df


def select(protocol, grid: str, seeds, out_dir: str, protocol_path: str) -> dict:
    df = rank_grid(protocol, grid, seeds, out_dir)
    incomplete = df[df.n_seeds < len(seeds)]
    if len(incomplete):
        raise TuningError(f"{len(incomplete)} of {len(df)} configurations lack seeds; selection refused. "
                          f"First: {incomplete.iloc[0].grid_label} missing {incomplete.iloc[0].missing_seeds}")
    best = df.iloc[0]
    point = next(p for p in C.expand_experiment(protocol, grid, out_dir) if p["config_hash"] == best.config_hash)
    tdir = os.path.join(out_dir, "tuning")
    os.makedirs(tdir, exist_ok=True)
    df.to_csv(os.path.join(tdir, f"{grid}.ranking.csv"), index=False)
    sel = {"grid_experiment": grid, "protocol": os.path.relpath(protocol_path, ROOT).replace("\\", "/"),
           "selected_grid_point": point["grid_point"], "selected_grid_label": point["grid_label"],
           "selected_config_hash": point["config_hash"],
           "selection_metric": "mean over seeds of the selected-checkpoint validation RMSE (10 FD001 validation engines)",
           "selection_value": float(best.val_rmse_mean), "selection_value_std": float(best.val_rmse_std),
           "runner_up": df.iloc[1][["grid_label", "val_rmse_mean"]].to_dict() if len(df) > 1 else None,
           "n_configurations": int(len(df)), "seeds": list(seeds),
           "test_set_used": False,
           "created": dt.datetime.now().isoformat(timespec="seconds")}
    path = C.tuning_selection_path(out_dir, grid)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            old = json.load(f)
        if old["selected_config_hash"] != sel["selected_config_hash"]:
            raise TuningError(f"Existing selection {path} differs ({old['selected_grid_label']}); "
                              "refusing to overwrite -- move it away deliberately if the grid changed")
        sel["created"] = old["created"]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(sel, f, indent=2, default=str)
    return sel


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", default=C.DEFAULT_PROTOCOL)
    ap.add_argument("--grid", default="pooled_tuning_grid")
    ap.add_argument("--seed-set", default="primary")
    ap.add_argument("--seeds", nargs="*", type=int)
    ap.add_argument("--out", default=C.DEFAULT_OUT_DIR)
    a = ap.parse_args(argv)
    proto = C.load_protocol(a.protocol)
    seeds = a.seeds or proto["seeds"][a.seed_set]
    try:
        sel = select(proto, a.grid, seeds, a.out, a.protocol)
    except TuningError as ex:
        print("TUNING SELECTION REFUSED:", ex)
        return 1
    print(f"Selected {sel['selected_grid_label']} (mean val RMSE {sel['selection_value']:.3f} "
          f"± {sel['selection_value_std']:.3f}, {sel['n_configurations']} configurations, seeds {sel['seeds']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
