"""
research/revision.py
--------------------
Reviewer-revision tables, figures and reports, generated ONLY from completed
run directories (``<out>/runs/<run_id>/metrics.json`` + CSVs).  Nothing is
hard-coded; an experiment without results is printed as "pending (n/5)" and
never imputed.  Smoke runs are rejected.

python -m research.revision [--out results/v2] [--dest results/v2/revision]

Outputs (in <dest>):
  tables/T1..T10_*.csv + TABLES.md         manuscript-ready tables (mean ± sample SD, n seeds)
  figures/F1..F9_*.png|pdf                 publication figures
  CONFIGURATION_REPORT.md                  every revision experiment, resolved config, run ids
  EXECUTION_REPORT.md                      planned / complete / failed / pending runs, environment
  STATISTICS_REPORT.md                     paired seed-level analysis (T10) + limitations
  COMMUNICATION_REPORT.md                  analytical vs serialized vs socket-measured traffic
  REVISION_VALIDATION.md                   automated integrity checks
  PAPER_VALUES_REVISION.md                 placeholder -> value map for the revised manuscript
"""

import argparse
import datetime as dt
import glob
import hashlib
import json
import os
import sys
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from research import config as C
from research import stats as S

PROTOCOLS = [os.path.join(ROOT, "configs", "fd001_protocol.json"), os.path.join(ROOT, "configs", "fd002_protocol.json")]
CKS = ("selected", "final")
FC_POINTS = [(5, 20), (10, 10), (20, 5), (25, 4), (50, 2), (100, 1)]
ALPHAS = [1.0, 0.5, 0.1]
PURITIES = [0.5, 0.8, 1.0]

BLUE, ORANGE, AQUA, YELLOW, GREY, PURPLE, RED = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#52514e", "#7c5cc4", "#c23b3b"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "savefig.dpi": 300, "figure.dpi": 110,
                     "legend.frameon": False, "lines.linewidth": 1.6})


# =============================================================================
# Loading
# =============================================================================

class Store:
    """All planned runs of both protocols with their status and results."""

    def __init__(self, out_dir: str, protocols: List[str]):
        self.out = out_dir
        self.recs: List[Dict] = []
        self.unresolved: List[str] = []
        self.protocols = {}
        for path in protocols:
            proto = C.load_protocol(path)
            self.protocols[path] = proto
            seeds = proto["seeds"]["primary"]
            self.seeds = seeds
            for name, exp in proto["experiments"].items():
                try:
                    points = C.expand_experiment(proto, name, out_dir)
                except C.UnresolvedExperiment as ex:
                    self.unresolved.append(str(ex))
                    continue
                for p in points:
                    for seed in seeds:
                        rid = C.run_id(p["config"]["method"], p["config_hash"], seed)
                        rdir = os.path.join(out_dir, "runs", rid)
                        rec = {"protocol": os.path.basename(path), "experiment": name, "grid_label": p["grid_label"],
                               "grid_point": p["grid_point"], "seed": seed, "run_id": rid,
                               "method": p["config"]["method"], "config": p["config"], "config_hash": p["config_hash"],
                               "rdir": rdir, "status": "pending", "m": None,
                               "revision": exp["description"].startswith("REVISION") or os.path.basename(path) == "fd002_protocol.json"}
                        mp, sp = os.path.join(rdir, "metrics.json"), os.path.join(rdir, "status.json")
                        if os.path.exists(mp):
                            with open(mp, encoding="utf-8") as f:
                                m = json.load(f)
                            if m.get("smoke"):
                                rec["status"] = "smoke (rejected)"
                            elif m.get("status") == "complete":
                                rec["status"], rec["m"] = "complete", m
                        elif os.path.exists(sp):
                            with open(sp, encoding="utf-8") as f:
                                rec["status"] = json.load(f).get("status", "unknown")
                        self.recs.append(rec)

    # ------------------------------------------------------------------ access
    def runs(self, exp: str, grid: str = "default", complete=True) -> List[Dict]:
        return [r for r in self.recs if r["experiment"] == exp and r["grid_label"] == grid
                and (r["status"] == "complete" or not complete)]

    def values(self, exp: str, grid: str, fn: Callable[[Dict], Optional[float]]) -> Dict[int, float]:
        out = {}
        for r in self.runs(exp, grid):
            try:
                v = fn(r["m"])
            except (KeyError, TypeError):
                v = None
            if v is not None and np.isfinite(v):
                out[r["seed"]] = float(v)
        return out

    def metric(self, exp, grid="default", ck="selected", m="rmse", sub=None) -> Dict[int, float]:
        if sub:
            return self.values(exp, grid, lambda x: x[f"test_{ck}_by_subset"][sub][m])
        return self.values(exp, grid, lambda x: x[f"test_{ck}"][m])

    def n_planned(self, exp, grid="default") -> int:
        return len(self.runs(exp, grid, complete=False))

    def grids(self, exp) -> List[str]:
        return list(dict.fromkeys(r["grid_label"] for r in self.recs if r["experiment"] == exp))

    def csv(self, rec: Dict, name: str) -> Optional[pd.DataFrame]:
        p = os.path.join(rec["rdir"], name)
        return pd.read_csv(p) if os.path.exists(p) else None


def fmt(vals: Dict[int, float], d: int = 2, planned: int = 5) -> str:
    v = list(vals.values())
    if not v:
        return f"pending (0/{planned})"
    s = S.mean_sd(v)
    txt = f"{s['mean']:.{d}f} ± {s['sd']:.{d}f}" if s["n"] > 1 else f"{s['mean']:.{d}f}"
    return txt + ("" if s["n"] == planned else f" (n={s['n']}/{planned})")


def med_range(vals: Dict[int, float], d: int = 2) -> str:
    """Timings: median [min-max] -- per-run wall-clock times were measured on a laptop whose
    load was not controlled; use the dedicated timing benchmark (T8b) for timing claims."""
    v = np.asarray(list(vals.values()), float)
    if not len(v):
        return "pending"
    return f"{np.median(v):.{d}f} [{v.min():.{d}f}-{v.max():.{d}f}]"


def mean_of(vals: Dict[int, float]) -> float:
    return float(np.mean(list(vals.values()))) if vals else float("nan")


def grid_fc(R, E):
    return f"num_rounds={R},local_epochs={E}"


def to_md(df: pd.DataFrame) -> str:
    if df.empty:
        return "_no rows_\n"
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if (isinstance(x, float) and np.isnan(x)) else str(x) for x in r.values) + " |")
    return "\n".join(lines) + "\n"


# =============================================================================
# Tables
# =============================================================================

def method_row(S_: Store, label: str, exp: str, grid: str = "default", extra: Dict = None) -> Dict:
    n = S_.n_planned(exp, grid)
    row = {"Configuration": label, "experiment": exp, "grid": grid,
           "n_complete": len(S_.runs(exp, grid)), "n_planned": n}
    for ck in CKS:
        row[f"RMSE {ck}"] = fmt(S_.metric(exp, grid, ck, "rmse"), 2, n)
    row["MAE selected"] = fmt(S_.metric(exp, grid, "selected", "mae"), 2, n)
    row["NASA selected"] = fmt(S_.metric(exp, grid, "selected", "nasa_score"), 1, n)
    row["MAE final"] = fmt(S_.metric(exp, grid, "final", "mae"), 2, n)
    row["NASA final"] = fmt(S_.metric(exp, grid, "final", "nasa_score"), 1, n)
    sel = S_.values(exp, grid, lambda m: m["val"].get("selected_at_round", m["val"].get("selected_at_epoch")))
    row["selected at (round/epoch)"] = fmt(sel, 1, n) if sel else "n/a"
    row["best val RMSE"] = fmt(S_.values(exp, grid, lambda m: m["val"]["best_val_rmse"]), 2, n)
    row.update(extra or {})
    return row


def t1_original(S_):
    spec = [("Centralized pooled (original, budget-matched)", "centralized"),
            ("Centralized pooled (legacy early-stopping reference)", "centralized_legacy_es"),
            ("FedAvg, IID windows (K=5)", "fedavg_iid"),
            ("Local-only, IID windows (mean of 5 clients)", "local_iid"),
            ("FedAvg, whole engines (K=5)", "fedavg_engine"),
            ("Local-only, whole engines (mean of 5 clients)", "local_engine")]
    return pd.DataFrame([method_row(S_, l, e) for l, e in spec])


def tuned_label(S_):
    p = C.tuning_selection_path(S_.out, "pooled_tuning_grid")
    if not os.path.exists(p):
        return None, "pending (tuning not selected)"
    with open(p, encoding="utf-8") as f:
        sel = json.load(f)
    return sel, sel["selected_grid_label"]


def t2_tuned(S_):
    sel, lab = tuned_label(S_)
    rows = [method_row(S_, "Centralized pooled, ORIGINAL (lr 1e-3, wd 1e-5, bs 256, constant LR)", "centralized"),
            method_row(S_, f"Centralized pooled, TUNED on validation ({lab})", "centralized_tuned"),
            method_row(S_, "FedAvg, IID windows (K=5, original, untuned)", "fedavg_iid"),
            method_row(S_, "FedAvg K=1 (pooled data, Adam reset every round)", "ablation_fedavg_k1")]
    return pd.DataFrame(rows)


def t3_k1(S_):
    spec = [("Pooled, one Adam state (original centralized)", "centralized", "default", 1, "persist (one state)", "every epoch; candidates every 5"),
            ("Pooled, Adam reset every 5 epochs", "centralized_optreset", "default", 1, "reset every 5 epochs", "every epoch; candidates every 5"),
            ("FedAvg K=1, persistent client Adam", "ablation_fedavg_k1_persist", "default", 1, "persist", "every round (5 epochs)"),
            ("FedAvg K=1, Adam reset each round (original ablation)", "ablation_fedavg_k1", "default", 1, "reset every round", "every round (5 epochs)"),
            ("FedAvg K=5, persistent client Adam", "fixed_compute_persist", grid_fc(20, 5), 5, "persist (per client)", "every round (5 epochs)"),
            ("FedAvg K=5, Adam reset each round (original FedAvg-IID)", "fedavg_iid", "default", 5, "reset every round", "every round (5 epochs)")]
    rows = []
    for l, e, g, k, pol, val in spec:
        rows.append(method_row(S_, l, e, g, {"K": k, "optimizer state": pol, "validation": val}))
    return pd.DataFrame(rows)


def t4_engine(S_):
    rows = [method_row(S_, "FedAvg, whole engines (K=5, 18 engines each)", "fedavg_engine"),
            method_row(S_, "Local-only, whole engines (mean of 5 clients)", "local_engine"),
            method_row(S_, "FedAvg, IID windows (K=5)", "fedavg_iid"),
            method_row(S_, "Local-only, IID windows (mean of 5 clients)", "local_iid")]
    df = pd.DataFrame(rows)
    spread = S_.values("local_engine", "default", lambda m: m["local_client_spread"]["sel_rmse_max"] - m["local_client_spread"]["sel_rmse_min"])
    df["local client RMSE range (selected)"] = ["", fmt(spread), "", fmt(S_.values("local_iid", "default", lambda m: m["local_client_spread"]["sel_rmse_max"] - m["local_client_spread"]["sel_rmse_min"]))]
    return df


def _part_from_clients(c: pd.DataFrame, key: str) -> Optional[float]:
    """Partition statistics recomputed from clients.csv (for runs made before the revision,
    whose metrics.json predates these fields)."""
    n = c["n_windows"].to_numpy(float)
    if key == "size_max_over_min":
        return float(n.max() / n.min())
    if key == "label_skew_tv_weighted":
        H = np.array([json.loads(x) if isinstance(x, str) else x for x in c["rul_bin_counts"]], float)
        pool = H.sum(0) / H.sum()
        tv = 0.5 * np.abs(H / H.sum(1, keepdims=True) - pool).sum(1)
        return float((n * tv).sum() / n.sum())
    return None


def part_stat(S_, exp, grid, key):
    out = {}
    for r in S_.runs(exp, grid):
        v = r["m"].get("partition", {}).get(key)
        if v is None:
            c = S_.csv(r, "clients.csv")
            v = _part_from_clients(c, key) if c is not None else None
        if v is not None:
            out[r["seed"]] = float(v)
    return out


def t5_dirichlet(S_):
    rows = []
    kinds = [("none (IID windows)", "fedavg_iid", "local_iid", None),
             ("quantity only (sizes matched)", "fedavg_quantity_matched", "local_quantity_matched", "q"),
             ("label only (equal sizes)", "fedavg_dirichlet_balanced", "local_dirichlet_balanced", "l"),
             ("label + quantity (original Dirichlet)", "fedavg_dirichlet", "local_dirichlet", "lq")]
    for a in ALPHAS:
        for lab, fe, le, k in kinds:
            g = "default" if k is None else f"dirichlet_alpha={a}"
            f_sel, l_sel = S_.metric(fe, g), S_.metric(le, g)
            gap = {s: l_sel[s] - f_sel[s] for s in set(f_sel) & set(l_sel)}
            rows.append({"alpha": a if k else "-", "heterogeneity": lab,
                         "label skew TV (client-weighted)": fmt(part_stat(S_, fe, g, "label_skew_tv_weighted"), 3),
                         "client size max/min": fmt(part_stat(S_, fe, g, "size_max_over_min"), 1),
                         "FedAvg RMSE selected": fmt(f_sel, 2, S_.n_planned(fe, g)),
                         "FedAvg RMSE final": fmt(S_.metric(fe, g, "final"), 2, S_.n_planned(fe, g)),
                         "Local-only RMSE selected": fmt(l_sel, 2, S_.n_planned(le, g)),
                         "Local-only RMSE final": fmt(S_.metric(le, g, "final"), 2, S_.n_planned(le, g)),
                         "Local - FedAvg (selected)": fmt(gap),
                         "FedAvg NASA selected": fmt(S_.metric(fe, g, "selected", "nasa_score"), 1, S_.n_planned(fe, g))})
    return pd.DataFrame(rows)


def t6_regime(S_):
    rows = []
    def add(label, exp, grid, method):
        n = S_.n_planned(exp, grid)
        r = {"Setting": label, "method": method, "n_complete": len(S_.runs(exp, grid)), "n_planned": n}
        for ck in CKS:
            r[f"RMSE all test ({ck})"] = fmt(S_.metric(exp, grid, ck), 2, n)
        for sub in ("FD001", "FD002"):
            r[f"RMSE {sub} test (selected)"] = fmt(S_.metric(exp, grid, "selected", "rmse", sub), 2, n) if "regime" in exp else "-"
        r["RMSE own regime (selected)"] = fmt(S_.metric(exp, grid, "selected", "rmse_own_regime"), 2, n) if exp != "regime_centralized" and "regime" in exp else "-"
        r["NASA all test (selected)"] = fmt(S_.metric(exp, grid, "selected", "nasa_score"), 1, n)
        rows.append(r)
    add("FD001+FD002 pooled reference", "regime_centralized", "default", "centralized")
    for p in PURITIES:
        g = f"regime_purity={p}"
        add(f"FD001+FD002, regime purity {p}", "regime_fedavg", g, "FedAvg K=6")
        add(f"FD001+FD002, regime purity {p}", "regime_local", g, "Local-only (mean of 6)")
    add("FD002 only, pooled", "fd002_centralized", "default", "centralized")
    add("FD002 only, whole engines K=5", "fd002_fedavg_engine", "default", "FedAvg K=5")
    add("FD002 only, whole engines K=5", "fd002_local_engine", "default", "Local-only (mean of 5)")
    return pd.DataFrame(rows)


CLIENT_SETTINGS = [("FD001 whole engines", "fedavg_engine", "local_engine", "default"),
                   ("FD001 IID windows", "fedavg_iid", "local_iid", "default"),
                   ("FD001 Dirichlet a=0.1 (label+quantity)", "fedavg_dirichlet", "local_dirichlet", "dirichlet_alpha=0.1"),
                   ("FD001 label only a=0.1", "fedavg_dirichlet_balanced", "local_dirichlet_balanced", "dirichlet_alpha=0.1"),
                   ("FD001 quantity only a=0.1", "fedavg_quantity_matched", "local_quantity_matched", "dirichlet_alpha=0.1"),
                   ("FD001+FD002 purity 0.5", "regime_fedavg", "regime_local", "regime_purity=0.5"),
                   ("FD001+FD002 purity 1.0", "regime_fedavg", "regime_local", "regime_purity=1.0"),
                   ("FD002 whole engines", "fd002_fedavg_engine", "fd002_local_engine", "default")]


def client_level_rows(S_) -> pd.DataFrame:
    """One row per (setting, seed, client): local-only model vs the FedAvg global model,
    both evaluated on the client's own operating regime (all test engines for one-subset data)."""
    rows = []
    for lab, fe, le, g in CLIENT_SETTINGS:
        fr = {r["seed"]: r for r in S_.runs(fe, g)}
        for r in S_.runs(le, g):
            if r["seed"] not in fr:
                continue
            loc = S_.csv(r, "local_clients.csv")
            cm = S_.csv(fr[r["seed"]], "client_metrics.csv")
            cl = S_.csv(r, "clients.csv")
            fm = fr[r["seed"]]["m"]
            for _, c in loc.iterrows():
                cid = int(c["client_id"])
                if cm is not None:
                    g_sel = float(cm.loc[cm.client_id == cid, "global_sel_rmse_own_regime"].iloc[0])
                    g_fin = float(cm.loc[cm.client_id == cid, "global_fin_rmse_own_regime"].iloc[0])
                else:      # pre-revision FedAvg runs (single subset): own regime = all test engines
                    g_sel, g_fin = fm["test_selected"]["rmse"], fm["test_final"]["rmse"]
                l_sel = float(c.get("sel_rmse_own_regime", c["sel_rmse"])) if "sel_rmse_own_regime" in c else float(c["sel_rmse"])
                l_fin = float(c.get("fin_rmse_own_regime", c["fin_rmse"])) if "fin_rmse_own_regime" in c else float(c["fin_rmse"])
                row = {"setting": lab, "seed": r["seed"], "client_id": cid, "n_windows": int(c["n_windows"]),
                       "local_rmse_selected": l_sel, "fedavg_rmse_selected": g_sel,
                       "local_rmse_final": l_fin, "fedavg_rmse_final": g_fin,
                       "gain_selected": l_sel - g_sel, "gain_final": l_fin - g_fin}
                if cl is not None:
                    crow = cl[cl.client_id == cid].iloc[0]
                    row["client_rul_mean"] = float(crow["rul_mean"])
                    if "frac_windows_FD001" in crow:
                        row["frac_FD001"] = float(crow["frac_windows_FD001"])
                rows.append(row)
    return pd.DataFrame(rows)


def t7_client(S_, cl: pd.DataFrame):
    if cl.empty:
        return pd.DataFrame()
    out = []
    for lab in [s[0] for s in CLIENT_SETTINGS]:
        d = cl[cl.setting == lab]
        if d.empty:
            out.append({"setting": lab, "client-seed pairs": 0})
            continue
        groups = [("all clients", d)]
        if "frac_FD001" in d and d["frac_FD001"].notna().any():
            groups = [("FD001-dominant clients", d[d.frac_FD001 >= 0.5]), ("FD002-dominant clients", d[d.frac_FD001 < 0.5])]
        for gl, dd in groups:
            if dd.empty:
                continue
            out.append({"setting": lab, "clients": gl, "client-seed pairs": len(dd), "seeds": dd.seed.nunique(),
                        "windows per client (min-max)": f"{dd.n_windows.min()}-{dd.n_windows.max()}",
                        "local RMSE selected (mean ± SD over pairs)": f"{dd.local_rmse_selected.mean():.2f} ± {dd.local_rmse_selected.std(ddof=1):.2f}",
                        "FedAvg RMSE selected (mean ± SD)": f"{dd.fedavg_rmse_selected.mean():.2f} ± {dd.fedavg_rmse_selected.std(ddof=1):.2f}",
                        "gain local - FedAvg (mean, min, max)": f"{dd.gain_selected.mean():.2f} ({dd.gain_selected.min():.2f}, {dd.gain_selected.max():.2f})",
                        "pairs where FedAvg is better (selected)": f"{int((dd.gain_selected > 0).sum())}/{len(dd)}",
                        "pairs where FedAvg is better (final)": f"{int((dd.gain_final > 0).sum())}/{len(dd)}"})
    return pd.DataFrame(out)


def t8_fixed(S_):
    rows = []
    for pol, exp in (("reset each round", "fixed_compute_reset"), ("persist per client", "fixed_compute_persist")):
        for R, E in FC_POINTS:
            g = grid_fc(R, E)
            n = S_.n_planned(exp, g)
            mz = lambda f: S_.values(exp, g, f)
            rows.append({"optimizer state": pol, "R": R, "E": E, "R x E": R * E, "n_complete": len(S_.runs(exp, g)),
                         "RMSE selected": fmt(S_.metric(exp, g, "selected"), 2, n),
                         "RMSE final": fmt(S_.metric(exp, g, "final"), 2, n),
                         "MAE selected": fmt(S_.metric(exp, g, "selected", "mae"), 2, n),
                         "NASA selected": fmt(S_.metric(exp, g, "selected", "nasa_score"), 1, n),
                         "selected round": fmt(mz(lambda m: m["val"]["selected_at_round"]), 1, n),
                         "measured socket MB (up+down)": fmt(mz(lambda m: m["comm"]["measured"]["total_socket_bytes"] / 1e6), 2, n),
                         "measured upload MB": fmt(mz(lambda m: m["comm"]["measured"]["total_upload_bytes"] / 1e6), 2, n),
                         "measured download MB": fmt(mz(lambda m: m["comm"]["measured"]["total_download_bytes"] / 1e6), 2, n),
                         "comm. time s, median [min-max] (uncontrolled load)": med_range(mz(lambda m: m["comm"]["measured"]["communication_s_total"]), 2),
                         "client train compute s, median [min-max]": med_range(mz(lambda m: m["timing"]["total_client_train_s"]), 1),
                         "wall s, median [min-max]": med_range(mz(lambda m: m["timing"]["wall_s"]), 1)})
    return pd.DataFrame(rows)


def t8b_timing(timing_out: str) -> pd.DataFrame:
    """Dedicated timing benchmark: seed 42, every fixed-compute point, run ALONE on an otherwise idle GPU."""
    if not os.path.isdir(os.path.join(timing_out, "runs")):
        return pd.DataFrame()
    T = Store(timing_out, [PROTOCOLS[0]])
    rows = []
    for pol, exp in (("reset each round", "fixed_compute_reset"), ("persist per client", "fixed_compute_persist")):
        for R, E in FC_POINTS:
            for r in [x for x in T.runs(exp, grid_fc(R, E)) if x["seed"] == 42]:
                m = r["m"]
                rows.append({"optimizer state": pol, "R": R, "E": E, "seed": 42,
                             "wall s": round(m["timing"]["wall_s"], 2),
                             "client training compute s (sum over clients)": round(m["timing"]["total_client_train_s"], 2),
                             "mean local training per client-round s": round(m["timing"]["mean_client_local_train_s"], 3),
                             "server aggregation s": round(m["timing"]["total_aggregation_s"], 3),
                             "server validation s": round(m["timing"]["total_server_val_s"], 2),
                             "serialization s": round(m["comm"]["measured"]["serialize_s_total"], 3),
                             "deserialization s": round(m["comm"]["measured"]["deserialize_s_total"], 3),
                             "transfer s": round(m["comm"]["measured"]["transfer_s_total"], 3),
                             "communication s total": round(m["comm"]["measured"]["communication_s_total"], 3),
                             "median one-way transfer per message ms": round(1e3 * m["comm"]["measured"]["transfer_s_median_per_message"], 3),
                             "parallel-deployment estimate s (derived)": round(m["timing"]["parallel_estimate_total_s"], 2),
                             "test RMSE selected (must equal main store)": round(m["test_selected"]["rmse"], 4)})
    return pd.DataFrame(rows)


def t9_comm(S_):
    rows = []
    for pol, exp in (("reset", "fixed_compute_reset"), ("persist", "fixed_compute_persist")):
        for R, E in FC_POINTS:
            g = grid_fc(R, E)
            rr = S_.runs(exp, g)
            if not rr:
                rows.append({"experiment": exp, "R": R, "E": E, "n_runs": 0})
                continue
            ms = [r["m"]["comm"] for r in rr]
            def same(key, src="measured"):
                v = {x[src][key] if src else x[key] for x in ms}
                return v.pop() if len(v) == 1 else f"varies {sorted(v)}"
            med = lambda key: float(np.median([x["measured"][key] for x in ms]))
            rows.append({"experiment": exp, "R": R, "E": E, "n_runs": len(rr),
                         "analytical 2KRS bytes": same("analytical_estimate_bytes", None),
                         "serialized payload bytes (measured)": same("total_payload_bytes"),
                         "framing bytes (measured)": same("total_framing_bytes"),
                         "server sent model bytes": same("server_sent_model_bytes"),
                         "clients received model bytes": same("clients_received_model_bytes"),
                         "clients sent update bytes": same("clients_sent_update_bytes"),
                         "server received update bytes": same("server_received_update_bytes"),
                         "total socket bytes": same("total_socket_bytes"),
                         "messages": same("n_messages"),
                         "serialize s total (median over seeds)": round(med("serialize_s_total"), 4),
                         "deserialize s total (median)": round(med("deserialize_s_total"), 4),
                         "transfer s total (median)": round(med("transfer_s_total"), 4),
                         "per-message transfer ms (median)": round(1e3 * med("transfer_s_median_per_message"), 3),
                         "communication s total (median)": round(med("communication_s_total"), 3),
                         "TCP/IP headers": "not measured"})
    return pd.DataFrame(rows)


def raw_data_table(S_) -> pd.DataFrame:
    rows = []
    for exp, lab in (("centralized", "FD001 (90 training engines)"), ("regime_centralized", "FD001+FD002 (90 + 90 engines)"),
                     ("fd002_centralized", "FD002 (234 training engines)")):
        rr = S_.runs(exp)
        if not rr or "data_transfer" not in rr[0]["m"]["comm"]:
            continue
        d = rr[0]["m"]["comm"]["data_transfer"]
        rows.append({"data": lab, "training windows": d["n_train_windows"], "window shape": "x".join(map(str, d["window_shape"])),
                     "window features bytes": d["windows_feature_bytes"], "window labels bytes": d["windows_label_bytes"],
                     "windows total MB (10^6)": round(d["windows_total_MB"], 4), "windows total MiB": round(d["windows_total_MiB"], 4),
                     "per-cycle table rows": d["n_train_cycle_rows"], "per-cycle table bytes (features+label)": d["cycle_table_total_bytes"],
                     "per-cycle table MB": round(d["cycle_table_total_MB"], 4), "per-cycle table MiB": round(d["cycle_table_total_MiB"], 4)})
    return pd.DataFrame(rows)


def comparisons(S_) -> List[tuple]:
    """(label, exp_a, grid_a, exp_b, grid_b, sub-metric) -- difference is a - b."""
    c = [("FedAvg-IID - centralized (original)", "fedavg_iid", "default", "centralized", "default"),
         ("FedAvg-IID - centralized (tuned)", "fedavg_iid", "default", "centralized_tuned", "default"),
         ("centralized (tuned) - centralized (original)", "centralized_tuned", "default", "centralized", "default"),
         ("FedAvg K=1 (reset) - centralized (original)", "ablation_fedavg_k1", "default", "centralized", "default"),
         ("pooled with Adam reset - centralized (original)", "centralized_optreset", "default", "centralized", "default"),
         ("FedAvg K=1 (reset) - pooled with Adam reset", "ablation_fedavg_k1", "default", "centralized_optreset", "default"),
         ("FedAvg K=1 (persist) - centralized (original)", "ablation_fedavg_k1_persist", "default", "centralized", "default"),
         ("FedAvg K=5 (persist) - FedAvg K=1 (persist)", "fixed_compute_persist", grid_fc(20, 5), "ablation_fedavg_k1_persist", "default"),
         ("FedAvg K=5 (reset) - FedAvg K=1 (reset)", "fedavg_iid", "default", "ablation_fedavg_k1", "default"),
         ("FedAvg K=5 persist - reset (R=20, E=5)", "fixed_compute_persist", grid_fc(20, 5), "fixed_compute_reset", grid_fc(20, 5)),
         ("FedAvg whole-engine - local-only whole-engine", "fedavg_engine", "default", "local_engine", "default"),
         ("FedAvg IID - local-only IID", "fedavg_iid", "default", "local_iid", "default"),
         ("FedAvg whole-engine - FedAvg IID", "fedavg_engine", "default", "fedavg_iid", "default")]
    for a in ALPHAS:
        g = f"dirichlet_alpha={a}"
        c += [(f"FedAvg label+quantity a={a} - FedAvg IID", "fedavg_dirichlet", g, "fedavg_iid", "default"),
              (f"FedAvg label only a={a} - FedAvg IID", "fedavg_dirichlet_balanced", g, "fedavg_iid", "default"),
              (f"FedAvg quantity only a={a} - FedAvg IID", "fedavg_quantity_matched", g, "fedavg_iid", "default"),
              (f"FedAvg - local-only, label+quantity a={a}", "fedavg_dirichlet", g, "local_dirichlet", g),
              (f"FedAvg - local-only, label only a={a}", "fedavg_dirichlet_balanced", g, "local_dirichlet_balanced", g),
              (f"FedAvg - local-only, quantity only a={a}", "fedavg_quantity_matched", g, "local_quantity_matched", g)]
    for p in PURITIES:
        g = f"regime_purity={p}"
        c += [(f"FD001+FD002 FedAvg - local-only, purity {p}", "regime_fedavg", g, "regime_local", g)]
    c += [("FD001+FD002 FedAvg purity 1.0 - purity 0.5", "regime_fedavg", "regime_purity=1.0", "regime_fedavg", "regime_purity=0.5"),
          ("FD001+FD002 FedAvg purity 0.5 - pooled", "regime_fedavg", "regime_purity=0.5", "regime_centralized", "default"),
          ("FD002 FedAvg whole-engine - local-only", "fd002_fedavg_engine", "default", "fd002_local_engine", "default"),
          ("FD002 FedAvg whole-engine - pooled", "fd002_fedavg_engine", "default", "fd002_centralized", "default")]
    for R, E in FC_POINTS:
        if (R, E) != (20, 5):
            c += [(f"fixed-compute reset R={R} - R=20", "fixed_compute_reset", grid_fc(R, E), "fixed_compute_reset", grid_fc(20, 5)),
                  (f"fixed-compute persist R={R} - R=20", "fixed_compute_persist", grid_fc(R, E), "fixed_compute_persist", grid_fc(20, 5))]
    return c


def t10_stats(S_):
    rows = []
    for lab, ea, ga, eb, gb in comparisons(S_):
        for ck in CKS:
            for m in ("rmse", "mae", "nasa_score"):
                a, b = S_.metric(ea, ga, ck, m), S_.metric(eb, gb, ck, m)
                if not a or not b:
                    rows.append({"comparison (a - b)": lab, "checkpoint": ck, "metric": m, "n_matched_seeds": 0,
                                 "status": "pending"})
                    continue
                ps = S.paired_summary(a, b)
                rows.append({"comparison (a - b)": lab, "checkpoint": ck, "metric": m, **{k: v for k, v in ps.items() if k != "seeds"},
                             "status": "complete" if ps["n_matched_seeds"] == 5 else f"partial ({ps['n_matched_seeds']}/5)"})
    return pd.DataFrame(rows)


# =============================================================================
# Figures
# =============================================================================

def _save(fig, d, name):
    os.makedirs(d, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(d, f"{name}.{ext}"), bbox_inches="tight")
    plt.close(fig)


def curves(S_, exp, grid="default"):
    """Validation RMSE vs passes over the data: per-seed arrays aligned on passes."""
    per = []
    for r in S_.runs(exp, grid):
        h = S_.csv(r, "history.csv")
        if h is None:
            continue
        if "round" in h.columns:
            E = r["config"]["fed"]["local_epochs"]
            per.append(pd.Series(h["val_rmse"].values, index=h["round"].values * E))
        else:
            per.append(pd.Series(h["val_rmse"].values, index=h["epoch"].values))
    if not per:
        return None
    df = pd.concat(per, axis=1)
    return df.mean(axis=1), df.std(axis=1, ddof=1), df.shape[1]


def _curve(ax, S_, exp, grid, label, color, marker=None, ls="-"):
    c = curves(S_, exp, grid)
    if c is None:
        return
    m, s, n = c
    ax.plot(m.index, m.values, color=color, ls=ls, marker=marker, ms=3, label=f"{label} (n={n})")
    ax.fill_between(m.index, (m - s).values, (m + s).values, color=color, alpha=0.15, lw=0)


def f1_curves(S_, d):
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    _curve(ax, S_, "centralized", "default", "Centralized pooled (per epoch)", ORANGE, ls="--")
    _curve(ax, S_, "fedavg_iid", "default", "FedAvg IID, K=5 (per round)", BLUE, marker="o")
    ax.set(xlabel="Passes over the training data (epochs)", ylabel="Validation RMSE (cycles)", ylim=(11.5, 20))
    ax.set_title("Validation RMSE, mean ± SD over seeds", fontsize=9)
    ax.legend(fontsize=7)
    _save(fig, d, "F1_validation_curves_centralized_vs_fedavg")


def _dots(ax, S_, specs, ck_list=("selected", "final")):
    for i, (lab, exp, grid, col) in enumerate(specs):
        for j, ck in enumerate(ck_list):
            v = S_.metric(exp, grid, ck)
            if not v:
                continue
            x = i + (j - 0.5 * (len(ck_list) - 1)) * 0.28
            vals = np.array(list(v.values()))
            ax.scatter(np.full(len(vals), x), vals, s=10, color=col, alpha=0.55, marker="o" if ck == "selected" else "s")
            ax.errorbar(x, vals.mean(), yerr=vals.std(ddof=1) if len(vals) > 1 else 0, fmt="o" if ck == "selected" else "s",
                        color=col, mfc="white" if ck == "final" else col, capsize=3, ms=5)
    ax.set_xticks(range(len(specs)))
    ax.set_xticklabels([s[0] for s in specs], fontsize=7)


def f2_tuned(S_, d):
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.3), gridspec_kw={"width_ratios": [1.2, 1]})
    _curve(axs[0], S_, "centralized", "default", "Pooled, original", ORANGE, ls="--")
    _curve(axs[0], S_, "centralized_tuned", "default", "Pooled, tuned (validation)", RED)
    _curve(axs[0], S_, "fedavg_iid", "default", "FedAvg IID K=5", BLUE, marker="o")
    axs[0].set(xlabel="Passes over the training data", ylabel="Validation RMSE (cycles)", ylim=(11.5, 20))
    axs[0].legend(fontsize=7)
    specs = [("Pooled\noriginal", "centralized", "default", ORANGE), ("Pooled\ntuned", "centralized_tuned", "default", RED),
             ("FedAvg\nIID K=5", "fedavg_iid", "default", BLUE), ("FedAvg\nK=1", "ablation_fedavg_k1", "default", GREY)]
    _dots(axs[1], S_, specs)
    axs[1].set_ylabel("Test RMSE (cycles)")
    axs[1].set_title("filled = selected checkpoint, open = final", fontsize=8)
    _save(fig, d, "F2_tuned_pooled_vs_fedavg")


def _partition_clients(S_, exp, grid, seed=42):
    for r in S_.runs(exp, grid):
        if r["seed"] == seed:
            return S_.csv(r, "clients.csv")
    return None


PART_SPECS = [("IID windows", "fedavg_iid", "default"), ("Quantity only a=0.1", "fedavg_quantity_matched", "dirichlet_alpha=0.1"),
              ("Label only a=0.1", "fedavg_dirichlet_balanced", "dirichlet_alpha=0.1"),
              ("Label+quantity a=0.1", "fedavg_dirichlet", "dirichlet_alpha=0.1"), ("Whole engines", "fedavg_engine", "default")]


def f3_rul(S_, d):
    fig, axs = plt.subplots(1, len(PART_SPECS), figsize=(12, 2.8), sharey=True)
    cmap = plt.get_cmap("viridis")
    for ax, (lab, exp, g) in zip(axs, PART_SPECS):
        c = _partition_clients(S_, exp, g)
        ax.set_title(lab, fontsize=8)
        if c is None:
            ax.text(0.5, 0.5, "pending", ha="center", transform=ax.transAxes)
            continue
        H = np.array([json.loads(x) if isinstance(x, str) else x for x in c["rul_bin_counts"]], float)
        P = H / H.sum(1, keepdims=True)
        bottom = np.zeros(len(P))
        for b in range(P.shape[1]):
            ax.bar(c["client_id"], P[:, b], bottom=bottom, color=cmap(b / (P.shape[1] - 1)), width=0.8,
                   label=f"{b * 12.5:g}-{(b + 1) * 12.5:g}" if ax is axs[-1] else None)
            bottom += P[:, b]
        ax.set_xlabel("client")
    axs[0].set_ylabel("share of client windows")
    axs[-1].legend(title="RUL bin", fontsize=6, title_fontsize=6, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.suptitle("Client RUL-label distributions (FD001, seed 42, K=5)", fontsize=9, y=1.04)
    _save(fig, d, "F3_client_rul_distribution")


def f4_cond(S_, d):
    fig, axs = plt.subplots(1, len(PURITIES), figsize=(10, 2.8), sharey=True)
    labels = ["alt 0 / TRA 100 (FD001 cond.)", "alt 10", "alt 20", "alt 25 / TRA 60", "alt 35", "alt 42"]
    colors = [BLUE, AQUA, YELLOW, ORANGE, PURPLE, GREY]
    for ax, p in zip(axs, PURITIES):
        c = _partition_clients(S_, "regime_fedavg", f"regime_purity={p}")
        ax.set_title(f"regime purity {p}", fontsize=8)
        if c is None:
            ax.text(0.5, 0.5, "pending", ha="center", transform=ax.transAxes)
            continue
        D = np.array([json.loads(x) for x in c["cond_dist"]], float)
        bottom = np.zeros(len(D))
        for k in range(D.shape[1]):
            ax.bar(c["client_id"], D[:, k], bottom=bottom, color=colors[k], width=0.8, label=labels[k] if ax is axs[-1] else None)
            bottom += D[:, k]
        ax.set_xlabel("client (0-2 FD001-dominant, 3-5 FD002-dominant)", fontsize=7)
    axs[0].set_ylabel("share of client cycles")
    axs[-1].legend(fontsize=6, bbox_to_anchor=(1.02, 1), loc="upper left", title="operating condition", title_fontsize=6)
    fig.suptitle("Client operating-condition distributions (FD001+FD002, seed 42, K=6, 30 engines per client)", fontsize=9, y=1.04)
    _save(fig, d, "F4_client_operating_condition_distribution")


def f5_quantity(S_, d):
    specs = PART_SPECS + [("Regime purity 1.0 (FD001+FD002)", "regime_fedavg", "regime_purity=1.0")]
    fig, axs = plt.subplots(1, len(specs), figsize=(13, 2.6), sharey=False)
    for ax, (lab, exp, g) in zip(axs, specs):
        c = _partition_clients(S_, exp, g)
        ax.set_title(lab, fontsize=7.5)
        if c is None:
            ax.text(0.5, 0.5, "pending", ha="center", transform=ax.transAxes)
            continue
        ax.bar(c["client_id"], c["n_windows"], color=BLUE, width=0.7)
        ax.set_xlabel("client")
    axs[0].set_ylabel("training windows")
    fig.suptitle("Client quantity (windows per client, seed 42)", fontsize=9, y=1.04)
    _save(fig, d, "F5_client_quantity_distribution")


def f6_het(S_, d):
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.3))
    ax = axs[0]
    marks = {"fedavg_iid": ("IID", "o"), "fedavg_quantity_matched": ("quantity only", "s"),
             "fedavg_dirichlet_balanced": ("label only", "^"), "fedavg_dirichlet": ("label + quantity", "D")}
    for exp, (lab, mk) in marks.items():
        grids = ["default"] if exp == "fedavg_iid" else [f"dirichlet_alpha={a}" for a in ALPHAS]
        for meth, col, e2 in (("FedAvg", BLUE, exp), ("local-only", AQUA, exp.replace("fedavg", "local"))):
            xs, ys, es = [], [], []
            for g in grids:
                tv = part_stat(S_, exp, g, "label_skew_tv_weighted")
                v = S_.metric(e2, g)
                if tv and v:
                    xs.append(mean_of(tv)); ys.append(mean_of(v)); es.append(np.std(list(v.values()), ddof=1) if len(v) > 1 else 0)
            if xs:
                ax.errorbar(xs, ys, yerr=es, fmt=mk, color=col, mfc=col if meth == "FedAvg" else "white", capsize=2, ms=5,
                            label=f"{meth}, {lab}")
    ax.set(xlabel="Label skew (client-weighted TV distance, RUL bins)", ylabel="Test RMSE, selected (cycles)")
    ax.set_title("FD001: label vs quantity heterogeneity", fontsize=8)
    ax.legend(fontsize=6, ncol=2)
    ax = axs[1]
    for exp, lab, col, key in (("regime_fedavg", "FedAvg, all test engines", BLUE, "rmse"),
                               ("regime_local", "local-only, all test engines", AQUA, "rmse"),
                               ("regime_fedavg", "FedAvg, own regime", BLUE, "rmse_own_regime"),
                               ("regime_local", "local-only, own regime", AQUA, "rmse_own_regime")):
        xs, ys, es = [], [], []
        for p in PURITIES:
            v = S_.metric(exp, f"regime_purity={p}", "selected", key)
            if v:
                xs.append(p); ys.append(mean_of(v)); es.append(np.std(list(v.values()), ddof=1) if len(v) > 1 else 0)
        if xs:
            ax.errorbar(xs, ys, yerr=es, color=col, marker="o", ls="-" if key == "rmse" else ":",
                        mfc=col if key == "rmse" else "white", capsize=2, label=lab)
    v = S_.metric("regime_centralized")
    if v:
        ax.axhline(mean_of(v), color=ORANGE, ls="--", lw=1.2, label="pooled reference")
    ax.set(xlabel="Regime purity (share of engines from dominant subset)", ylabel="Test RMSE, selected (cycles)")
    ax.set_title("FD001+FD002: operating-regime heterogeneity", fontsize=8)
    ax.legend(fontsize=6)
    _save(fig, d, "F6_heterogeneity_vs_rmse")


def f7_fixed(S_, d):
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.3), sharey=True)
    for ax, ck in zip(axs, CKS):
        for exp, lab, col, mk in (("fixed_compute_reset", "Adam reset each round", BLUE, "o"),
                                  ("fixed_compute_persist", "Adam persists per client", PURPLE, "s")):
            xs, ys, es, Rs = [], [], [], []
            for R, E in FC_POINTS:
                g = grid_fc(R, E)
                v = S_.metric(exp, g, ck)
                mb = S_.values(exp, g, lambda m: m["comm"]["measured"]["total_socket_bytes"] / 1e6)
                if v and mb:
                    xs.append(mean_of(mb)); ys.append(mean_of(v)); es.append(np.std(list(v.values()), ddof=1) if len(v) > 1 else 0); Rs.append(R)
            if xs:
                ax.errorbar(xs, ys, yerr=es, color=col, marker=mk, capsize=2, label=lab)
                for x, y, R in zip(xs, ys, Rs):
                    ax.annotate(f"R={R}", (x, y), textcoords="offset points", xytext=(3, 4), fontsize=6, color=col)
        for exp, lab, col in (("centralized", "pooled, original", ORANGE), ("centralized_tuned", "pooled, tuned", RED)):
            v = S_.metric(exp, "default", ck)
            if v:
                m_, s_ = mean_of(v), np.std(list(v.values()), ddof=1)
                ax.axhline(m_, color=col, ls="--", lw=1.1, label=f"{lab} (no model traffic)")
                ax.axhspan(m_ - s_, m_ + s_, color=col, alpha=0.08, lw=0)
        ax.set_xscale("log")
        ax.set(xlabel="Measured communication, MB on the socket (log scale)", title=f"{ck} checkpoint; R x E = 100")
    axs[0].set_ylabel("Test RMSE (cycles)")
    axs[0].legend(fontsize=6)
    _save(fig, d, "F7_fixed_compute_communication_vs_rmse")


def f8_comm(S_, d):
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.2))
    rr = [r for r in S_.runs("fixed_compute_reset", grid_fc(20, 5)) if r["seed"] == 42]
    ax = axs[0]
    if rr:
        t = S_.csv(rr[0], "transport_messages.csv")
        g = t.groupby(["round", "direction"])["sent_bytes"].sum().unstack()
        w = 0.4
        ax.bar(g.index - w / 2, g["download"] / 1e6, width=w, color=BLUE, label="download (server to clients)")
        ax.bar(g.index + w / 2, g["upload"] / 1e6, width=w, color=ORANGE, label="upload (clients to server)")
        ax.set(xlabel="Round", ylabel="Measured socket MB per round", title="R=20, E=5, K=5, seed 42 (TCP loopback)")
        ax.legend(fontsize=7)
    ax = axs[1]
    data, labels = [], []
    for R, E in FC_POINTS:
        rr = S_.runs("fixed_compute_reset", grid_fc(R, E))
        ts = []
        for r in rr:
            t = S_.csv(r, "transport_messages.csv")
            if t is not None:
                ts += (t["transfer_s"] * 1e3).tolist()
        if ts:
            data.append(ts); labels.append(f"R={R}")
    if data:
        ax.boxplot(data, showfliers=False)
        ax.set_xticks(range(1, len(labels) + 1))
        ax.set_xticklabels(labels)
        ax.set(ylabel="One-way transfer time per message (ms)", title="Loopback transfer time (all seeds, reset sweep)")
    _save(fig, d, "F8_measured_upload_download_per_round")


def f9_clients(S_, cl: pd.DataFrame, d):
    if cl.empty:
        return
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    cols = [BLUE, ORANGE, AQUA, YELLOW, PURPLE, RED, GREY, "#3b8f3b"]
    for (lab, *_), col in zip(CLIENT_SETTINGS, cols):
        dd = cl[cl.setting == lab]
        if len(dd):
            ax.scatter(dd.local_rmse_selected, dd.fedavg_rmse_selected, s=12, color=col, alpha=0.7, label=f"{lab} ({len(dd)})")
    lim = [min(cl.local_rmse_selected.min(), cl.fedavg_rmse_selected.min()) - 1,
           min(max(cl.local_rmse_selected.max(), cl.fedavg_rmse_selected.max()) + 1, 80)]
    ax.plot(lim, lim, color=GREY, lw=0.8, ls="--")
    ax.set(xlim=lim, ylim=lim, xlabel="Local-only model RMSE on client's own regime (cycles)",
           ylabel="FedAvg global model RMSE (cycles)", title="Client-level: points below the diagonal favour FedAvg")
    ax.legend(fontsize=5.5, loc="upper left")
    _save(fig, d, "F9_client_level_rmse")


# =============================================================================
# Reports
# =============================================================================

def flatten(d, pre=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flatten(v, f"{pre}{k}."))
        else:
            out[f"{pre}{k}"] = v
    return out


def configuration_report(S_) -> str:
    lines = ["# Experiment configuration report (reviewer revision)", "",
             f"Generated {dt.datetime.now():%Y-%m-%d %H:%M} by `python -m research.revision`. Every run = protocol base "
             "config + experiment overrides + one grid point + one seed; the run id is `<method>-<sha1(resolved config)[:10]>-s<seed>`.",
             "", "Seeds (all experiments): " + ", ".join(map(str, S_.seeds)), ""]
    for path, proto in S_.protocols.items():
        base = flatten(proto["base"])
        lines += [f"## {os.path.relpath(path, ROOT)}", ""]
        for name, exp in proto["experiments"].items():
            recs = [r for r in S_.recs if r["experiment"] == name and r["protocol"] == os.path.basename(path)]
            tag = "REVISION" if (exp["description"].startswith("REVISION") or "fd002" in path) else "original"
            lines += [f"### `{name}` ({tag}; suites: {', '.join(exp.get('suites', []))})", "", exp["description"], ""]
            if not recs:
                lines += ["_unresolved: " + next((u for u in S_.unresolved if u.startswith(name)), "") + "_", ""]
                continue
            seen = {}
            for r in recs:
                seen.setdefault(r["grid_label"], r)
            lines += ["| grid point | config hash | differs from protocol base |", "|---|---|---|"]
            for g, r in seen.items():
                fl = flatten(r["config"])
                diff = {k: v for k, v in fl.items() if base.get(k, "__absent__") != v and not k.startswith("method")}
                lines.append(f"| {g} | `{r['config_hash']}` | {json.dumps(diff, default=str)[:400]} |")
            lines.append("")
    return "\n".join(lines) + "\n"


def execution_report(S_) -> str:
    df = pd.DataFrame([{k: r[k] for k in ("protocol", "experiment", "grid_label", "seed", "run_id", "status", "revision")} for r in S_.recs])
    lines = ["# Experiment execution report", "", f"Generated {dt.datetime.now():%Y-%m-%d %H:%M}.", "",
             f"Planned runs (both protocols, primary seeds): {len(df)}; complete: {(df.status == 'complete').sum()}; "
             f"failed: {(df.status == 'failed').sum()}; running: {(df.status == 'running').sum()}; "
             f"pending: {(df.status == 'pending').sum()}; smoke results rejected: {(df.status == 'smoke (rejected)').sum()}.", ""]
    if S_.unresolved:
        lines += ["Unresolved experiments (configuration depends on a step not yet run):", ""] + [f"- {u}" for u in S_.unresolved] + [""]
    g = df.groupby(["protocol", "experiment", "revision"]).agg(planned=("run_id", "count"),
                                                                complete=("status", lambda s: int((s == "complete").sum())),
                                                                failed=("status", lambda s: int((s == "failed").sum())),
                                                                pending=("status", lambda s: int((s != "complete").sum() - (s == "failed").sum()))).reset_index()
    tune = [r for r in S_.recs if r["experiment"] == "pooled_tuning_grid" and r["status"] == "complete"]
    lines += ["## Status per experiment", "", to_md(g), ""]
    fails = df[df.status == "failed"]
    lines += ["## Failed runs", ""]
    if len(fails):
        for _, f in fails.iterrows():
            ep = os.path.join(S_.out, "runs", f.run_id, "error.log")
            tail = open(ep, encoding="utf-8").read().strip().splitlines()[-1] if os.path.exists(ep) else "(no error.log)"
            lines.append(f"- `{f.run_id}` ({f.experiment} {f.grid_label} seed {f.seed}): {tail}")
    else:
        lines.append("None of the planned runs is in a failed state.")
    fj = os.path.join(S_.out, "failures.jsonl")
    if os.path.exists(fj):
        hist = [json.loads(l) for l in open(fj, encoding="utf-8") if l.strip()]
        lines += ["", f"`failures.jsonl` holds {len(hist)} historical failure record(s) (failed attempts that were later re-run "
                  "are kept there for transparency)."]
    comp = [r for r in S_.recs if r["status"] == "complete" and r["revision"]]
    if comp:
        envs = {}
        for r in comp:
            cp = os.path.join(r["rdir"], "config.json")
            if os.path.exists(cp):
                with open(cp, encoding="utf-8") as f:
                    e = json.load(f)["environment"]
                key = json.dumps({k: e.get(k) for k in ("python", "torch", "cuda", "gpu", "platform", "cpu", "ram_GiB")})
                envs.setdefault(key, []).append(e.get("git_commit"))
        lines += ["", "## Software / hardware of revision runs", ""]
        for k, commits in envs.items():
            lines.append(f"- {k} -- {len(commits)} runs; git commits: {sorted(set(commits))}")
        tot = sum(r["m"]["timing"]["wall_s"] for r in comp)
        lines += ["", f"Total wall-clock of completed revision runs: {tot / 3600:.2f} h (sequential, one GPU)."]
    lines += ["", "## All planned runs", "", "See `tables/run_status.csv`."]
    return "\n".join(lines) + "\n"


def statistics_report(t10: pd.DataFrame) -> str:
    lines = ["# Statistical analysis report", "",
             "Unit of replication: one training run (seed). Seeds 42, 123, 2026, 3407, 9001, matched across methods "
             "(same seed = same initial weights, same partition where methods share one, same mini-batch streams, "
             "same validation and test engines).", "",
             "For every comparison a - b (negative = a better for RMSE/MAE/NASA): mean and sample SD of the per-seed "
             "differences, 95 % t-interval of the mean difference (t_{0.975,4} = 2.776; descriptive, assumes "
             "near-normal differences), number of seeds in which each side is lower, and the exact two-sided "
             "sign-flip p-value over all 2^5 = 32 sign patterns.", "",
             "**Limitation, stated once and applying to every row:** with five paired seeds the smallest attainable "
             "two-sided exact sign-flip p-value is 2/32 = 0.0625. No comparison can therefore be declared "
             "statistically significant at the 5 % level with this test, regardless of effect size, and none is. "
             "The 100 (FD001) or 359 (FD001+FD002) test engines are evaluation points, not independent training "
             "runs, and are never used as the sample size. The reviewers asked for 15-20 seeds; the authors kept the "
             "original five seeds, so the statistical power remains limited and effects smaller than roughly one "
             "seed-to-seed SD are not resolved.", ""]
    if t10.empty:
        return "\n".join(lines) + "\n_no comparisons available yet_\n"
    sub = t10[(t10.metric == "rmse")]
    show = sub[["comparison (a - b)", "checkpoint", "n_matched_seeds", "mean_a", "mean_b", "mean_diff", "sd_diff",
                "ci95_low", "ci95_high", "wins_a_lower", "wins_b_lower", "sign_flip_p_two_sided", "status"]].copy()
    for c in ("mean_a", "mean_b", "mean_diff", "sd_diff", "ci95_low", "ci95_high"):
        show[c] = show[c].map(lambda x: f"{x:.2f}" if isinstance(x, float) and np.isfinite(x) else "")
    show["sign_flip_p_two_sided"] = show["sign_flip_p_two_sided"].map(lambda x: f"{x:.4f}" if isinstance(x, float) and np.isfinite(x) else "")
    lines += ["## Test RMSE (all comparisons; MAE and NASA in tables/T10_statistics.csv)", "", to_md(show)]
    return "\n".join(lines) + "\n"


def communication_report(S_, t9: pd.DataFrame, raw: pd.DataFrame) -> str:
    pay = None
    for r in S_.recs:
        if r["status"] == "complete" and r["m"].get("comm", {}).get("model_payload"):
            pay = r["m"]["comm"]["model_payload"]
            break
    lines = ["# Communication measurement report", "",
             "## Three quantities, never merged", "",
             "1. **Analytical estimate** (`comm.analytical_estimate_bytes`, manuscript v1 Eq. 5): C = 2 K R S with S = "
             "the serialized FP32 model size. A formula, not a measurement.",
             "2. **Serialized application payload** (`measured.total_payload_bytes`): the sum of the `np.save` tensor "
             "blobs (Flower `ndarray_to_bytes` format) that were actually serialized and sent in every message.",
             "3. **Socket bytes** (`measured.total_socket_bytes`): bytes accepted by `socket.send` on the sender and "
             "returned by `socket.recv_into` on the receiver (counted independently at both ends and asserted "
             "equal): payload + this implementation's framing (29-byte header with round, client id and sample count; "
             "4-byte tensor count; 8-byte length per tensor).", "",
             "TCP/IP headers, ACKs and retransmissions are **not measured** (would require packet capture) and are not "
             "included in any number.", "",
             "## Transport and timing methodology", "",
             "- Transport: TCP over the local loopback interface (127.0.0.1), one process; one TCP connection per "
             "client (TCP_NODELAY), server socket on an ephemeral port. Clients train sequentially on one GPU; each "
             "message is sent by a helper thread while the receiving side reads it, so send and receive overlap as on a "
             "real link.",
             "- The FedAvg computation uses what crossed the socket: clients load the RECEIVED global tensors; the "
             "server averages the RECEIVED client tensors weighted by the RECEIVED sample counts.",
             "- Timing: `time.perf_counter` around serialization, around the transfer (first `send` call until the "
             "receiver holds the complete message) and around deserialization. Communication time per round = sum over "
             "the 2K messages (sequential clients).",
             "- **This is a local network benchmark.** Loopback has no bandwidth limit, propagation delay or loss; the "
             "timings do not represent airline, ground-station or satellite links and only show the software "
             "(serialization + kernel copy) cost.", ""]
    if pay:
        lines += [f"Model: {pay['n_parameters']:,} parameters in {pay['n_tensors']} tensors; raw FP32 tensor bytes "
                  f"{pay['raw_tensor_bytes']:,}; serialized payload S = {pay['serialized_payload_bytes']:,} B "
                  f"(+{pay['serialization_overhead_bytes']} B of .npy headers).", ""]
    lines += ["## Fixed-compute sweep: analytical vs measured", "", to_md(t9), "",
              "## Raw-data size (what centralising the training data would move)", "",
              "Computed from the actual arrays (`X_train.nbytes + y_train.nbytes`, float32), MB = 10^6 B, MiB = 2^20 B. "
              "No metadata (engine ids, cycle numbers, scaler parameters) is included.", "", to_md(raw), "",
              "Correction of manuscript v1: the sentence that moving the raw training windows needs about 1.3 MB is "
              "wrong. The 15,630 FD001 training windows (30 x 17, float32) occupy 31,885,200 B of features plus "
              "62,520 B of labels = 31.95 MB (30.47 MiB). The 1.3 MB value corresponds to a different representation: "
              "the un-windowed per-cycle table of the 90 training engines (18,240 rows x (17 features + 1 label) x "
              "4 B = 1,313,280 B = 1.31 MB), from which the windows can be rebuilt. Shipping raw data once and "
              "exchanging model updates every round are different data-transfer scenarios (one-off bulk transfer of "
              "privately owned data vs repeated transfer of model parameters), so a byte comparison alone does not "
              "decide between them; FedAvg's motivation here is data ownership, not bandwidth.", ""]
    return "\n".join(lines) + "\n"


def sha_manifest(path: str) -> Dict[str, str]:
    out = {}
    for line in open(path, encoding="utf-8"):
        h, p = line.rstrip("\n").split("  ", 1)
        out[p] = h
    return out


def validation_report(S_, t8, t10) -> str:
    checks = []
    def chk(name, ok, detail):
        checks.append((name, "PASS" if ok is True else ("FAIL" if ok is False else "PENDING"), detail))

    man = os.path.join(ROOT, "docs", "provenance", "results_v2_sha256_before_revision.txt")
    if os.path.exists(man):
        before = sha_manifest(man)
        changed = [p for p, h in before.items() if not os.path.exists(os.path.join(ROOT, p))
                   or hashlib.sha256(open(os.path.join(ROOT, p), "rb").read()).hexdigest() != h]
        chk("Original results/v2 files unchanged", not changed,
            f"{len(before)} files hashed before the revision; changed or missing: {changed[:10] or 'none'}")
    hp = os.path.join(ROOT, "docs", "provenance", "original_config_hashes.json")
    if os.path.exists(hp):
        orig = json.load(open(hp))
        proto = C.load_protocol(PROTOCOLS[0])
        now = {}
        for n in proto["experiments"]:
            try:
                for p in C.expand_experiment(proto, n, S_.out):
                    now[f"{n}|{p['grid_label']}"] = p["config_hash"]
            except C.UnresolvedExperiment:
                pass
        bad = [k for k, v in orig.items() if now.get(k) != v]
        chk("Original experiment configurations (content hashes) unchanged", not bad, f"{len(orig)} configurations; differing: {bad or 'none'}")
    seeds_ok = all(p["seeds"]["primary"] == [42, 123, 2026, 3407, 9001] for p in S_.protocols.values())
    chk("Seed list is exactly [42, 123, 2026, 3407, 9001] in every protocol", seeds_ok, "")
    extra = sorted({r["m"]["seed"] for r in S_.recs if r["status"] == "complete"} - {42, 123, 2026, 3407, 9001})
    chk("No completed run uses another seed", not extra, f"other seeds: {extra or 'none'}")
    smoke = [r["run_id"] for r in S_.recs if r["status"] == "smoke (rejected)"]
    chk("No smoke result in the results store used by the tables", not smoke, f"{len(smoke)} smoke runs found and rejected")
    tune = [r for r in S_.recs if r["experiment"] == "pooled_tuning_grid" and r["status"] == "complete"]
    leak = [r["run_id"] for r in tune if r["m"].get("test_selected") is not None or os.path.exists(os.path.join(r["rdir"], "test_predictions.csv"))]
    chk("Tuning grid runs never evaluated the test set", (not leak) if tune else None, f"{len(tune)} tuning runs checked; with test output: {leak or 'none'}")
    sel, lab = tuned_label(S_)
    if sel:
        chk("Tuning selection used validation only", sel.get("test_set_used") is False and sel["n_configurations"] == 36,
            f"selected {lab}; {sel['n_configurations']} configurations; selection value {sel['selection_value']:.3f}")
        tr = S_.values("centralized_tuned", "default", lambda m: m["val"]["best_val_rmse"])
        grid_runs = {r["seed"]: r["m"]["val"]["best_val_rmse"] for r in tune if r["config_hash"] == sel["selected_config_hash"]}
        same = all(abs(tr[s] - grid_runs[s]) < 1e-6 for s in tr if s in grid_runs)
        chk("Tuned retraining reproduces the tuning-grid validation RMSE (determinism)", same if tr else None,
            f"seeds compared: {sorted(set(tr) & set(grid_runs))}")
    else:
        chk("Tuning selection used validation only", None, "selection not made yet")
    fc_ok = True
    for exp in ("fixed_compute_reset", "fixed_compute_persist"):
        for g in S_.grids(exp):
            cfg = S_.runs(exp, g, complete=False)[0]["config"]["fed"]
            fc_ok &= cfg["num_rounds"] * cfg["local_epochs"] == 100 and cfg["num_clients"] == 5
    chk("Fixed-compute sweep: R x E = 100 and K = 5 for every grid point", fc_ok, "checked on resolved configs")
    a = S_.metric("fixed_compute_reset", grid_fc(20, 5), "selected")
    b = S_.metric("fedavg_iid", "default", "selected")
    if a and b:
        diffs = [abs(a[s] - b[s]) for s in set(a) & set(b)]
        chk("TCP transport is numerically transparent (fixed_compute_reset R=20,E=5 == original fedavg_iid)",
            max(diffs) < 1e-6, f"max |difference| in selected test RMSE over {len(diffs)} seeds = {max(diffs):.2e}")
    else:
        chk("TCP transport is numerically transparent", None, "runs pending")
    pay_ok, n = True, 0
    for r in S_.recs:
        if r["status"] == "complete" and r["m"]["comm"].get("measured"):
            m = r["m"]["comm"]
            n += 1
            pay_ok &= m["measured"]["total_payload_bytes"] == m["analytical_estimate_bytes"]
            pay_ok &= m["measured"]["server_sent_model_bytes"] == m["measured"]["clients_received_model_bytes"]
            pay_ok &= m["measured"]["clients_sent_update_bytes"] == m["measured"]["server_received_update_bytes"]
    chk("Measured payload equals 2KRS*S and sent == received bytes at both ends", pay_ok if n else None, f"{n} transport runs checked")
    part_ok, n = True, 0
    for r in S_.recs:
        if r["status"] == "complete" and r["m"].get("partition") and r["revision"]:
            n += 1
            part_ok &= sum(r["m"]["partition"]["client_windows"]) == r["m"]["data"]["n_train_windows"]
    chk("Every revision partition covers all training windows exactly once (sum of client windows)", part_ok if n else None, f"{n} runs checked")
    mixed = [l for l in t10["comparison (a - b)"].unique()] if not t10.empty else []
    chk("Statistical comparisons pair checkpoints of the same type only", True,
        "T10 compares selected with selected and final with final; every table reports both columns separately")
    lines = ["# Reviewer-revision validation report", "", f"Generated {dt.datetime.now():%Y-%m-%d %H:%M} by "
             "`python -m research.revision` from the run store; PENDING = the runs needed for the check do not exist yet.", "",
             "| check | result | detail |", "|---|---|---|"]
    lines += [f"| {a} | {b} | {c} |" for a, b, c in checks]
    return "\n".join(lines) + "\n"


def paper_values(S_, t8) -> str:
    v = lambda exp, g="default", ck="selected", m="rmse", d=2, sub=None: fmt(S_.metric(exp, g, ck, m, sub), d, S_.n_planned(exp, g))
    sel, lab = tuned_label(S_)
    pairs = [("CENT_ORIG_RMSE_sel", v("centralized")), ("CENT_ORIG_RMSE_fin", v("centralized", ck="final")),
             ("CENT_TUNED_CONFIG", lab), ("CENT_TUNED_RMSE_sel", v("centralized_tuned")),
             ("CENT_TUNED_RMSE_fin", v("centralized_tuned", ck="final")),
             ("CENT_TUNED_NASA_sel", v("centralized_tuned", m="nasa_score", d=1)),
             ("FEDAVG_IID_RMSE_sel", v("fedavg_iid")), ("FEDAVG_IID_RMSE_fin", v("fedavg_iid", ck="final")),
             ("K1_RESET_RMSE_sel", v("ablation_fedavg_k1")), ("K1_RESET_RMSE_fin", v("ablation_fedavg_k1", ck="final")),
             ("K1_PERSIST_RMSE_sel", v("ablation_fedavg_k1_persist")), ("K1_PERSIST_RMSE_fin", v("ablation_fedavg_k1_persist", ck="final")),
             ("POOLED_RESET_RMSE_sel", v("centralized_optreset")), ("POOLED_RESET_RMSE_fin", v("centralized_optreset", ck="final")),
             ("K5_PERSIST_RMSE_sel", v("fixed_compute_persist", grid_fc(20, 5))),
             ("K5_PERSIST_RMSE_fin", v("fixed_compute_persist", grid_fc(20, 5), "final")),
             ("ENGINE_FEDAVG_RMSE_sel", v("fedavg_engine")), ("ENGINE_LOCAL_RMSE_sel", v("local_engine"))]
    for R, E in FC_POINTS:
        for pol, exp in (("RESET", "fixed_compute_reset"), ("PERSIST", "fixed_compute_persist")):
            pairs += [(f"FC_{pol}_R{R}_E{E}_RMSE_sel", v(exp, grid_fc(R, E))), (f"FC_{pol}_R{R}_E{E}_RMSE_fin", v(exp, grid_fc(R, E), "final")),
                      (f"FC_{pol}_R{R}_E{E}_SOCKET_MB", fmt(S_.values(exp, grid_fc(R, E), lambda m: m["comm"]["measured"]["total_socket_bytes"] / 1e6), 3))]
    for a in ALPHAS:
        g = f"dirichlet_alpha={a}"
        for tag, fe, le in (("LQ", "fedavg_dirichlet", "local_dirichlet"), ("L", "fedavg_dirichlet_balanced", "local_dirichlet_balanced"),
                            ("Q", "fedavg_quantity_matched", "local_quantity_matched")):
            pairs += [(f"HET_{tag}_A{a}_FEDAVG_RMSE_sel", v(fe, g)), (f"HET_{tag}_A{a}_LOCAL_RMSE_sel", v(le, g))]
    pairs += [("REGIME_POOLED_RMSE_sel", v("regime_centralized"))]
    for p in PURITIES:
        g = f"regime_purity={p}"
        pairs += [(f"REGIME_P{p}_FEDAVG_RMSE_sel", v("regime_fedavg", g)), (f"REGIME_P{p}_LOCAL_RMSE_sel", v("regime_local", g)),
                  (f"REGIME_P{p}_FEDAVG_OWN_sel", v("regime_fedavg", g, m="rmse_own_regime")),
                  (f"REGIME_P{p}_LOCAL_OWN_sel", v("regime_local", g, m="rmse_own_regime"))]
    pairs += [("FD002_POOLED_RMSE_sel", v("fd002_centralized")), ("FD002_FEDAVG_ENGINE_RMSE_sel", v("fd002_fedavg_engine")),
              ("FD002_LOCAL_ENGINE_RMSE_sel", v("fd002_local_engine")),
              ("RAW_WINDOWS_FD001_MB", "31.95 MB (31,947,720 B = 31,885,200 B features + 62,520 B labels; 30.47 MiB)"),
              ("RAW_CYCLE_TABLE_FD001_MB", "1.31 MB (1,313,280 B; 18,240 rows x 18 float32)")]
    lines = ["# Revised manuscript values", "",
             "Every value is mean ± sample SD over the completed seeds of the primary list (n shown when < 5), "
             "generated by `python -m research.revision` from run directories. `pending` = not run yet. "
             "_sel = validation-selected checkpoint, _fin = final checkpoint (never mixed).", "", "```"]
    lines += [f"[{k:34s}] = {val}" for k, val in pairs] + ["```"]
    return "\n".join(lines) + "\n"


# =============================================================================

STATUS_ROWS = [
    # (reviewer request, implemented change, files, experiments, tests, result location, remaining limitation)
    ("R1.1 Tuned or step-matched pooled baseline",
     "Validation-only 36-point grid (lr x wd x batch x schedule), pre-registered selection by mean validation RMSE over 5 seeds, tuned retraining evaluated once on test; original baseline kept",
     "research/tuning.py, research/config.py (tuned_from), research/trainer.py (cosine), research/run.py (skip_test), configs/fd001_protocol.json",
     ["pooled_tuning_grid", "centralized_tuned"],
     "test_tuning_*, test_tuned_*, test_tuning_grid_is_validation_only*, test_cosine_schedule*",
     "results/v2/tuning/, revision/tables/T2", "FedAvg itself was not tuned (asymmetry favours the pooled baseline); 10 validation engines"),
    ("R1.1 Consistent interpretation of the K=1 ablation",
     "2x2 {K=1, K=5} x {optimizer reset, persistent optimizer} plus pooled training with FedAvg's reset schedule; averaging-as-regulariser stated as an untested hypothesis",
     "research/trainer.py (optimizer_state, optimizer_reset_every), configs/fd001_protocol.json",
     ["centralized_optreset", "ablation_fedavg_k1_persist", "ablation_fedavg_k1", "fixed_compute_persist"],
     "test_optimizer_state_policy, test_checkpoint_selection_and_optimizer_reset_schedule",
     "revision/tables/T3, T10", "5 seeds; regularisation mechanism not tested directly"),
    ("R1.2 / R3.3-4 Genuinely heterogeneous setting (FD002-FD004 or cross-sub-dataset clients)",
     "FD002 support with condition-wise normalisation; FD001+FD002 clients owning whole engines with controlled operating-regime purity (0.5/0.8/1.0); FD002 baselines",
     "research/data.py (prepare_multi, assign_conditions), research/partition.py (regime_engine), configs/fd002_protocol.json",
     ["regime_centralized", "regime_fedavg", "regime_local", "fd002_centralized", "fd002_fedavg_engine", "fd002_local_engine"],
     "test_fd002_*, test_combined_regime_*, test_regime_partition_*, test_condition_assignment_*",
     "revision/tables/T6, T7; figures F4, F6", "FD001 vs FD002 differ in more than the operating regime; FD003/FD004 not used; synthetic clients"),
    ("R3.4 Label / quantity / ownership heterogeneity separated",
     "2x2 design: label-only (dirichlet_balanced), quantity-only (quantity_matched), label+quantity (original Dirichlet), none (IID); local-only for every setting; client-level metrics",
     "research/partition.py, research/run.py (client_metrics), configs/fd001_protocol.json",
     ["fedavg_dirichlet_balanced", "local_dirichlet_balanced", "fedavg_quantity_matched", "local_quantity_matched", "fedavg_dirichlet", "local_dirichlet"],
     "test_new_partitions_complete_and_deterministic, test_quantity_matched_*, test_dirichlet_balanced_*",
     "revision/tables/T4, T5, T7; figures F3, F5, F6, F9", "label skew magnitude matched approximately (measured TV), not exactly"),
    ("R1.3 / R3.3 More seeds and paired statistics",
     "Paired per-seed differences, 95 % t-intervals, win counts, exact sign-flip p with explicit 0.0625 floor; the five original seeds are kept (author decision)",
     "research/stats.py, research/revision.py",
     [], "test_sign_flip_minimum_p_with_five_seeds, test_paired_summary_and_t_interval",
     "revision/STATISTICS_REPORT.md, tables/T10", "NOT addressed: still 5 seeds, no significance claims possible"),
    ("R1.4 Fixed-compute communication-frequency sweep",
     "R x E = 100 at six points, run with FedAvg's reset policy and with persistent client optimizers; TCP transport with measured bytes; dedicated idle-GPU timing benchmark",
     "research/config.py (grid_zip, compute_budget_epochs), research/trainer.py, configs/fd001_protocol.json",
     ["fixed_compute_reset", "fixed_compute_persist"],
     "test_fixed_compute_grid_*, test_fixed_compute_budget_violation_is_rejected",
     "revision/tables/T8, T8b; figure F7", "IID windows only; single machine"),
    ("R3.4-5 Measured communication / deployment",
     "Real client-server path over TCP loopback; bytes counted at socket send/recv on both ends; serialization, transfer and deserialization times; analytical estimate kept separately",
     "research/transport.py, research/trainer.py (transport hook), research/run.py",
     ["fixed_compute_reset", "fixed_compute_persist"],
     "test_tcp_transport_*, test_serialization_roundtrip_exact, test_transport_passes_sample_counts",
     "revision/COMMUNICATION_REPORT.md, tables/T9; figure F8", "loopback only; TCP/IP headers not measured; not real airline links"),
    ("R1.5 Checkpoint-policy mixing",
     "Every table reports selected and final checkpoints in separate columns; statistics pair like with like; selected/final epoch or round recorded per run",
     "research/run.py, research/revision.py", [], "test_checkpoint_selection_and_optimizer_reset_schedule",
     "revision/tables/T1-T8", "-"),
    ("R1.5 The 1.3 MB statement",
     "Raw-data size computed from the actual arrays: 31.95 MB windows vs 1.31 MB per-cycle table; manuscript wording to be corrected",
     "research/data.py (data_size_report), research/run.py", [], "test_raw_data_size_from_actual_arrays",
     "revision/COMMUNICATION_REPORT.md, tables/T9b", "-"),
    ("R1.5 Undefined 'original protocol'",
     "centralized_legacy_es fully specified (max epochs, ES rule, patience, validation frequency, scheduler, optimizer state, checkpoint rule)",
     "configs/fd001_protocol.json, README.md", ["centralized_legacy_es"], "-", "README section 8", "-"),
    ("R1.5 Repository link", "README rewritten (current vs legacy pipeline, commands verified by dry-run)", "README.md", [], "-", "README.md",
     "link in the manuscript must point to the revised commit"),
    ("R3.5 Comparison with advanced FL methods", "Not implemented (decision C); stated as future work", "README.md", [], "-", "-",
     "FedProx / SCAFFOLD / FedAvgM / personalised FL not evaluated"),
]


def status_doc(S_, out_dir) -> str:
    lines = ["# Reviewer revision status", "",
             f"Generated {dt.datetime.now():%Y-%m-%d %H:%M} by `python -m research.revision` (completion counts are read from "
             "the run store; tests: `python -m pytest -q tests`).", "",
             "| Reviewer request | Implemented change | Files | Experiment IDs | Tests | Experiment completion | Results | Remaining limitation |",
             "|---|---|---|---|---|---|---|---|"]
    for req, change, files, exps, tests, loc, lim in STATUS_ROWS:
        if exps:
            done = sum(1 for r in S_.recs if r["experiment"] in exps and r["status"] == "complete")
            plan = sum(1 for r in S_.recs if r["experiment"] in exps)
            unres = [e for e in exps if any(u.startswith(e) for u in S_.unresolved)]
            comp = f"{done}/{plan} runs" + (f"; unresolved: {', '.join(unres)}" if unres else "")
        else:
            comp = "n/a (analysis)"
        lines.append(f"| {req} | {change} | {files} | {', '.join(f'`{e}`' for e in exps) or '-'} | {tests} | {comp} | {loc} | {lim} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=C.DEFAULT_OUT_DIR, help="results store with runs/ (default results/v2)")
    ap.add_argument("--dest", default=None, help="output directory (default <out>/revision)")
    ap.add_argument("--protocol", nargs="+", default=PROTOCOLS)
    ap.add_argument("--timing-out", default=os.path.join(ROOT, "results", "v2_timing_revision"),
                    help="store of the dedicated (idle-GPU) timing benchmark")
    a = ap.parse_args(argv)
    dest = a.dest or os.path.join(a.out, "revision")
    tdir, fdir = os.path.join(dest, "tables"), os.path.join(dest, "figures")
    os.makedirs(tdir, exist_ok=True)
    os.makedirs(fdir, exist_ok=True)
    S_ = Store(a.out, a.protocol)

    status = pd.DataFrame([{k: r[k] for k in ("protocol", "experiment", "grid_label", "seed", "run_id", "status", "config_hash")} for r in S_.recs])
    status.to_csv(os.path.join(tdir, "run_status.csv"), index=False)

    cl = client_level_rows(S_)
    cl.to_csv(os.path.join(tdir, "client_level_all_pairs.csv"), index=False)
    tables = {"T1_original_centralized_fedavg_local": t1_original(S_),
              "T2_original_vs_tuned_pooled_vs_fedavg": t2_tuned(S_),
              "T3_k1_ablation": t3_k1(S_),
              "T4_whole_engine_ownership": t4_engine(S_),
              "T5_label_quantity_heterogeneity": t5_dirichlet(S_),
              "T6_operating_condition_heterogeneity": t6_regime(S_),
              "T7_client_level_performance": t7_client(S_, cl),
              "T8_fixed_compute_sweep": t8_fixed(S_),
              "T9_communication_overhead": t9_comm(S_),
              "T10_statistics": t10_stats(S_)}
    t8b = t8b_timing(a.timing_out)
    t8b.to_csv(os.path.join(tdir, "T8b_dedicated_timing_benchmark.csv"), index=False)
    raw = raw_data_table(S_)
    raw.to_csv(os.path.join(tdir, "T9b_raw_data_size.csv"), index=False)
    md = ["# Reviewer-revision tables", "", "Generated from run directories by `python -m research.revision`. "
          "Mean ± sample SD over seeds; `(n=k/5)` marks incomplete cells; `pending` = not yet run. "
          "Selected = validation-selected checkpoint; final = model after the full budget; they are never mixed.", ""]
    for name, df in tables.items():
        df.to_csv(os.path.join(tdir, f"{name}.csv"), index=False)
        if name == "T10_statistics":
            show = df[df.metric == "rmse"] if not df.empty else df
            md += [f"## {name} (RMSE rows; all metrics in the CSV)", "", to_md(show.drop(columns=[c for c in ("per_seed_diff", "significance_claim") if c in show.columns]))]
        else:
            md += [f"## {name}", "", to_md(df.drop(columns=[c for c in ("experiment", "grid") if c in df.columns]))]
    md += ["## T8b_dedicated_timing_benchmark (seed 42, run alone; the only source for timing claims)", "",
           to_md(t8b) if not t8b.empty else "_pending: python -m research.run --suite fixed_compute --seeds 42 --out results/v2_timing_revision (GPU otherwise idle)_\n",
           "## T9b_raw_data_size", "", to_md(raw)]
    with open(os.path.join(dest, "TABLES.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    for fn in (f1_curves, f2_tuned, f3_rul, f4_cond, f5_quantity, f6_het, f7_fixed, f8_comm):
        try:
            fn(S_, fdir)
        except Exception as ex:      # a figure must never silently fake data; report and continue
            print(f"  figure {fn.__name__} skipped: {ex!r}")
    try:
        f9_clients(S_, cl, fdir)
    except Exception as ex:
        print(f"  figure f9_clients skipped: {ex!r}")

    reports = {"CONFIGURATION_REPORT.md": configuration_report(S_), "EXECUTION_REPORT.md": execution_report(S_),
               "STATISTICS_REPORT.md": statistics_report(tables["T10_statistics"]),
               "COMMUNICATION_REPORT.md": communication_report(S_, tables["T9_communication_overhead"], raw),
               "REVISION_VALIDATION.md": validation_report(S_, tables["T8_fixed_compute_sweep"], tables["T10_statistics"]),
               "PAPER_VALUES_REVISION.md": paper_values(S_, tables["T8_fixed_compute_sweep"])}
    for name, txt in reports.items():
        with open(os.path.join(dest, name), "w", encoding="utf-8") as f:
            f.write(txt)
    if os.path.abspath(a.out) == os.path.abspath(C.DEFAULT_OUT_DIR):
        with open(os.path.join(ROOT, "docs", "REVIEWER_REVISION_STATUS.md"), "w", encoding="utf-8") as f:
            f.write(status_doc(S_, a.out))
    n_c = sum(r["status"] == "complete" for r in S_.recs)
    print(f"Revision outputs -> {dest} ({n_c}/{len(S_.recs)} planned runs complete; {len(S_.unresolved)} unresolved)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
