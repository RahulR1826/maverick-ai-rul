"""
research/run.py
---------------
Command-line runner.

Examples
--------
python -m research.run --list
python -m research.run --suite essential                      # 5 primary seeds
python -m research.run --suite essential --seed-set fallback  # 3-seed fallback
python -m research.run --experiments centralized fedavg_iid --seeds 42 123
python -m research.run --suite sweeps --dry-run
python -m research.run --suite essential --smoke              # tiny budget, results/v2_smoke
python -m research.run --protocol configs/fd001_protocol.json configs/fd002_protocol.json --suite all_revision

Runs are resumable: a run whose ``metrics.json`` exists is skipped (use
``--force`` to recompute; the old directory is renamed, never deleted).
"""

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # before torch/CUDA init

import argparse
import datetime as dt
import json
import logging
import platform
import shutil
import subprocess
import sys
import traceback
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from research import config as C
from research import metrics as M
from research import trainer as TR
from research.comm import fedavg_traffic, payload_info
from research.data import data_size_report, get_data
from research.partition import client_stats, derive_seed, partition, partition_seed

log = logging.getLogger("research")


def _setup_logging(out_dir: str) -> str:
    os.makedirs(os.path.join(out_dir, "logs"), exist_ok=True)
    path = os.path.join(out_dir, "logs", f"run_{dt.datetime.now():%Y%m%d_%H%M%S}.log")
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%Y-%m-%d %H:%M:%S")
    log.setLevel(logging.INFO)
    log.handlers.clear()
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(path, encoding="utf-8")):
        h.setFormatter(fmt)
        log.addHandler(h)
    return path


def environment_info(device: torch.device) -> Dict:
    try:
        git = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                                      stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True,
                                             stderr=subprocess.DEVNULL).strip())
    except Exception:
        git, dirty = "unknown", None
    try:
        import psutil
        ram = round(psutil.virtual_memory().total / 2 ** 30, 1)
        cpus = psutil.cpu_count(logical=True)
    except Exception:
        ram, cpus = None, os.cpu_count()
    import hashlib
    h = hashlib.sha256()
    for sub in ("research", "configs", "models"):
        d = os.path.join(ROOT, sub)
        for fn in sorted(os.listdir(d)):
            if fn.endswith((".py", ".json")):
                with open(os.path.join(d, fn), "rb") as f:
                    h.update(fn.encode() + f.read())
    return {"code_sha256": h.hexdigest()[:16],
            "python": platform.python_version(), "platform": platform.platform(),
            "torch": torch.__version__, "numpy": np.__version__, "pandas": pd.__version__,
            "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "device": str(device),
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "cpu": platform.processor(), "logical_cpus": cpus, "ram_GiB": ram,
            "git_commit": git, "git_dirty": dirty}


def _by_subset(data, pred: np.ndarray) -> Dict:
    """Test metrics per source sub-dataset (multi-subset data only)."""
    subs = data.meta.get("subsets", [])
    if data.test.source is None or len(subs) < 2:
        return {}
    return {nm: M.error_summary(data.test.y[data.test.source == i], pred[data.test.source == i])
            for i, nm in enumerate(subs)}


def _client_mix_rmse(data, pred: np.ndarray, weights: Dict[str, float]) -> float:
    """RMSE on the client's own operating regime: per-subset test MSE weighted by the
    client's share of training windows from each subset (= overall RMSE for one subset)."""
    subs = data.meta.get("subsets", [])
    if data.test.source is None or len(subs) < 2:
        return M.rmse(data.test.y, pred)
    mse = sum(weights.get(nm, 0.0) * float(np.mean((pred[data.test.source == i] - data.test.y[data.test.source == i]) ** 2))
              for i, nm in enumerate(subs))
    return float(np.sqrt(mse))


def _client_weights(cs_row: Dict, subsets: List[str]) -> Dict[str, float]:
    return {nm: float(cs_row.get(f"frac_windows_{nm}", 1.0 if len(subsets) == 1 else 0.0)) for nm in subsets}


def _write_json(path: str, obj) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    os.replace(tmp, path)


def _save_ckpt(path: str, state, meta: Dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"model_state_dict": {k: v.cpu() for k, v in state.items()}, "meta": meta}, path)


def _test_rows(data, preds: Dict[str, np.ndarray]) -> pd.DataFrame:
    df = pd.DataFrame({"unit": data.test.unit, "last_cycle": data.test.cycle, "rul_true": data.test.y,
                       "rul_true_uncapped": data.test_rul_uncapped})
    for k, p in preds.items():
        df[f"pred_{k}"] = p
        df[f"err_{k}"] = p - data.test.y
    return df


def execute_run(entry: Dict, out_dir: str, ckpt_dir: str, smoke: bool, force: bool) -> str:
    rid = entry["run_id"]
    run_dir = os.path.join(out_dir, "runs", rid)
    done = os.path.join(run_dir, "metrics.json")
    if os.path.exists(done) and not force:
        log.info("SKIP %s (complete)", rid)
        return "skipped"
    if os.path.exists(run_dir):
        keep = f"{run_dir}.prev_{dt.datetime.now():%Y%m%d_%H%M%S}"
        shutil.move(run_dir, keep)
        log.info("Existing directory kept as %s", keep)
    os.makedirs(run_dir)
    _write_json(os.path.join(run_dir, "status.json"),
                {"status": "running", "started": dt.datetime.now().isoformat(timespec="seconds")})
    try:
        return _execute(entry, out_dir, ckpt_dir, smoke, run_dir, done)
    except BaseException as ex:
        _write_json(os.path.join(run_dir, "status.json"),
                    {"status": "failed", "error": repr(ex), "time": dt.datetime.now().isoformat(timespec="seconds")})
        with open(os.path.join(run_dir, "error.log"), "w", encoding="utf-8") as f:
            f.write(traceback.format_exc())
        raise


def _execute(entry: Dict, out_dir: str, ckpt_dir: str, smoke: bool, run_dir: str, done: str) -> str:
    rid = entry["run_id"]
    cfg = C.smoke_override(entry["config"]) if smoke else entry["config"]
    seed = int(entry["seed"])
    det = TR.setup_determinism(cfg["train"]["deterministic"])
    device = TR.resolve_device(cfg["train"]["device"])
    data = get_data(cfg["data"], C.DATA_DIR)
    T = TR.Tensors(data, device)
    nF = data.meta["n_features"]
    subsets = data.meta.get("subsets", [cfg["data"]["dataset_id"]])
    skip_test = bool(cfg.get("eval", {}).get("skip_test", False))
    meta = {"run_id": rid, "experiment": entry["experiment"], "grid_point": entry["grid_point"],
            "aliases": entry.get("aliases", []), "seed": seed, "config_hash": entry["config_hash"],
            "protocol": entry.get("protocol"),
            "smoke": smoke, "config": cfg, "determinism": det, "environment": environment_info(device),
            "seed_streams": {s: derive_seed(seed, *s.split(":")) for s in ("init", "train")},
            "started": dt.datetime.now().isoformat(timespec="seconds")}
    _write_json(os.path.join(run_dir, "config.json"), meta)
    log.info("RUN %s | %s %s | seed=%d", rid, entry["experiment"], entry["grid_label"], seed)

    method = cfg["method"]
    result: Dict = {"run_id": rid, "method": method, "seed": seed, "experiment": entry["experiment"],
                    "grid_point": entry["grid_point"], "config_hash": entry["config_hash"], "smoke": smoke,
                    "protocol": entry.get("protocol"),
                    "data": {k: v for k, v in data.meta.items()
                             if k not in ("scaler_data_min", "scaler_data_max", "split_per_subset")}
                            | {"scaler_data_min": None, "scaler_data_max": None}}
    say = lambda m: log.info(m)
    model = TR.init_model(cfg["model"], nF, seed, device)
    pinfo = payload_info(model)
    result["model"] = {"n_parameters": pinfo["n_parameters"]}

    def evaluate(states: Dict[str, Dict]) -> Dict[str, np.ndarray]:
        """Test predictions for each named checkpoint (after training only)."""
        preds = {}
        for name, st in states.items():
            model.load_state_dict(st)
            summ, p = TR.test_eval(model, T)
            result[f"test_{name}"] = summ
            bs = _by_subset(data, p)
            if bs:
                result[f"test_{name}_by_subset"] = bs
            preds[name] = p
        return preds

    if method == "centralized":
        cen = cfg["centralized"]
        torch.manual_seed(derive_seed(seed, "train"))
        gen = torch.Generator().manual_seed(derive_seed(seed, "shuffle", "central"))
        out = TR.train_single(model, T.Xtr, T.ytr, T, cfg["train"], cen["epochs"], cen["select_every"], gen,
                              device, early_stopping=cen["early_stopping"], patience=cen["patience"],
                              min_delta=cen["min_delta"], lr_plateau=cen["lr_plateau"], log=say,
                              optimizer_reset_every=cen.get("optimizer_reset_every"))
        pd.DataFrame(out["history"]).to_csv(os.path.join(run_dir, "history.csv"), index=False)
        _save_ckpt(os.path.join(ckpt_dir, rid, "selected.pt"), out["best_state"], {"epoch": out["best_epoch"]})
        if skip_test:
            result.update({"test_selected": None, "test_final": None,
                           "test_note": "Validation-only tuning run: the test set was NOT evaluated."})
        else:
            preds = evaluate({"selected": out["best_state"], "final": out["final_state"]})
            _test_rows(data, preds).to_csv(os.path.join(run_dir, "test_predictions.csv"), index=False)
            _save_ckpt(os.path.join(ckpt_dir, rid, "final.pt"), out["final_state"], {"epoch": out["epochs_run"]})
        result.update({
            "val": {"best_val_rmse": out["best_val_rmse"], "selected_at_epoch": out["best_epoch"],
                    "final_val_rmse": out["history"][-1]["val_rmse"], "epochs_run": out["epochs_run"],
                    "final_epoch": out["epochs_run"],
                    "early_stopped_at": out["early_stopped_at"],
                    "n_candidates": int(sum(h["candidate"] for h in out["history"])),
                    "sample_passes": out["epochs_run"]},
            "optimizer_policy": {"optimizer": "Adam", "reset_every_epochs": cen.get("optimizer_reset_every"),
                                 "lr_schedule": "ReduceLROnPlateau(0.5, patience 5)" if cen["lr_plateau"]
                                 else cfg["train"].get("lr_schedule", "constant")},
            "timing": {"wall_s": out["wall_s"], "train_compute_s": out["train_compute_s"]},
            "comm": {"model_payload": pinfo, "total_bytes": 0,
                     "note": "No model exchange. Raw training data would have to be centralised instead.",
                     "raw_training_data_float32_bytes_estimate": int(data.meta["raw_train_rows"] * (nF + 1) * 4),
                     "raw_training_data_float32_bytes_estimate_note":
                         "= per-cycle table rows x (features + label) x 4 B (NOT the windows); see data_transfer",
                     "data_transfer": data_size_report(data)},
        })

    else:
        fed = cfg["fed"]
        part = partition(data.train, fed, cfg["data"]["rul_cap"], seed)
        cs = client_stats(data.train, part["indices"], cfg["data"]["rul_cap"], fed["n_rul_bins"], subsets)
        pd.DataFrame(cs).to_csv(os.path.join(run_dir, "clients.csv"), index=False)
        _write_json(os.path.join(run_dir, "client_engines.json"),
                    {str(c): sorted(int(u) for u in np.unique(data.train.unit[i])) for c, i in enumerate(part["indices"])})
        sizes = np.array([c["n_windows"] for c in cs], float)
        tv = np.array([c["rul_bin_tv_vs_pool"] for c in cs])
        result["partition"] = {"kind": fed["partition"], "num_clients": fed["num_clients"],
                               "alpha": fed["dirichlet_alpha"], "quantity_alpha": fed.get("quantity_alpha"),
                               "regime_purity": fed.get("regime_purity"), "attempts": part["attempts"],
                               "min_client_windows": fed["min_client_windows"],
                               "partition_seed": partition_seed(seed, fed),
                               "client_windows": [c["n_windows"] for c in cs],
                               "client_engines": [c["n_engines"] for c in cs],
                               "client_rul_mean": [round(c["rul_mean"], 2) for c in cs],
                               "size_max_over_min": float(sizes.max() / sizes.min()),
                               "size_cv": float(sizes.std(ddof=0) / sizes.mean()),
                               "label_skew_tv_weighted": float((sizes * tv).sum() / sizes.sum()),
                               "client_cond_dist": [c.get("cond_dist") for c in cs],
                               "engine_groups": part["engine_groups"]}
        R, E = fed["num_rounds"], fed["local_epochs"]
        if method == "fedavg":
            torch.manual_seed(derive_seed(seed, "train"))
            transport = None
            if fed.get("transport", "inmemory") == "tcp_loopback":
                from research.transport import LoopbackFederation
                transport = LoopbackFederation(fed["num_clients"])
            try:
                out = TR.run_fedavg(model, part["indices"], T, cfg["train"], fed, seed, device, log=say,
                                    transport=transport)
            finally:
                if transport is not None:
                    transport.close()
            preds = evaluate({"selected": out["best_state"], "final": out["final_state"]})
            hist = pd.DataFrame(out["history"])
            traffic = fedavg_traffic(pinfo["serialized_payload_bytes"], [fed["num_clients"]] * R)
            tr = pd.DataFrame(traffic["per_round"])
            hist = hist.merge(tr, on="round")
            comm = {"model_payload": pinfo, "rounds": R, "clients_per_round": fed["num_clients"],
                    "precision": "float32", "protocol_overhead_included": False,
                    "total_upload_bytes": traffic["total_upload_bytes"],
                    "total_download_bytes": traffic["total_download_bytes"],
                    "total_bytes": traffic["total_bytes"], "label": traffic["label"],
                    "analytical_estimate_bytes": int(2 * fed["num_clients"] * R * pinfo["serialized_payload_bytes"]),
                    "transport": fed.get("transport", "inmemory")}
            if transport is not None:
                from research.transport import summarize_log
                tlog = pd.DataFrame(transport.log)
                tlog.to_csv(os.path.join(run_dir, "transport_messages.csv"), index=False)
                ts = summarize_log(transport.log)
                pr = pd.DataFrame(ts.pop("per_round"))
                wide = pr.pivot(index="round", columns="direction",
                                values=["sent_bytes", "received_bytes", "serialize_s", "transfer_s", "deserialize_s", "total_s"])
                wide.columns = [f"measured_{d}_{v}" for v, d in wide.columns]
                hist = hist.merge(wide.reset_index(), on="round")
                hist["measured_round_comm_s"] = hist["measured_download_total_s"] + hist["measured_upload_total_s"]
                hist["measured_cum_socket_bytes"] = (hist["measured_download_sent_bytes"] + hist["measured_upload_sent_bytes"]).cumsum()
                comm["measured"] = ts
            hist.to_csv(os.path.join(run_dir, "history.csv"), index=False)
            pd.DataFrame(out["client_rounds"]).to_csv(os.path.join(run_dir, "client_rounds.csv"), index=False)
            _test_rows(data, preds).to_csv(os.path.join(run_dir, "test_predictions.csv"), index=False)
            # client-level view of the (single) global model
            crow = []
            for c, row in enumerate(cs):
                w = _client_weights(row, subsets)
                crow.append({"client_id": c, "n_windows": row["n_windows"], **{f"w_{k}": v for k, v in w.items()},
                             "global_sel_rmse_own_regime": _client_mix_rmse(data, preds["selected"], w),
                             "global_fin_rmse_own_regime": _client_mix_rmse(data, preds["final"], w)})
            pd.DataFrame(crow).to_csv(os.path.join(run_dir, "client_metrics.csv"), index=False)
            _save_ckpt(os.path.join(ckpt_dir, rid, "selected.pt"), out["best_state"], {"round": out["best_round"]})
            _save_ckpt(os.path.join(ckpt_dir, rid, "final.pt"), out["final_state"], {"round": R})
            result.update({
                "val": {"best_val_rmse": out["best_val_rmse"], "selected_at_round": out["best_round"],
                        "final_val_rmse": out["history"][-1]["val_rmse"], "final_round": R, "n_candidates": R,
                        "sample_passes": R * E},
                "optimizer_policy": {"optimizer": "Adam", "client_state": fed.get("optimizer_state", "reset_each_round"),
                                     "lr_schedule": cfg["train"].get("lr_schedule", "constant")},
                "client_level": crow,
                "timing": {"wall_s": out["wall_s"],
                           "mean_round_wall_s": float(hist["round_wall_s"].mean()),
                           "total_client_train_s": float(hist["sum_client_train_s"].sum()),
                           "mean_client_local_train_s": float(pd.DataFrame(out["client_rounds"])["local_train_s"].mean()),
                           "total_aggregation_s": float(hist["aggregation_s"].sum()),
                           "total_server_val_s": float(hist["server_val_s"].sum()),
                           "parallel_estimate_total_s": float(hist["parallel_round_estimate_s"].sum()),
                           "note": "Clients run sequentially on one device; parallel_estimate = sum over rounds of (slowest client + aggregation), a derived estimate."},
                "comm": comm,
            })
        elif method == "local":
            rows, preds, hists = [], {}, []
            t0 = TR.now(device)
            for c, idx in enumerate(part["indices"]):
                model = TR.init_model(cfg["model"], nF, seed, device)     # same init for every client
                torch.manual_seed(derive_seed(seed, "train", "local", c))
                gen = torch.Generator().manual_seed(derive_seed(seed, "shuffle", "client", c))
                ii = torch.from_numpy(idx).to(device)
                say(f"  local client {c} ({len(idx)} windows)")
                out = TR.train_single(model, T.Xtr[ii], T.ytr[ii], T, cfg["train"], R * E, E, gen, device, log=None)
                model.load_state_dict(out["best_state"]); sel, p_sel = TR.test_eval(model, T)
                model.load_state_dict(out["final_state"]); fin, p_fin = TR.test_eval(model, T)
                preds[f"c{c}_selected"], preds[f"c{c}_final"] = p_sel, p_fin
                h = pd.DataFrame(out["history"]); h.insert(0, "client_id", c); hists.append(h)
                _save_ckpt(os.path.join(ckpt_dir, rid, f"client{c}_selected.pt"), out["best_state"], {"epoch": out["best_epoch"]})
                w = _client_weights(cs[c], subsets)
                extra = {"sel_rmse_own_regime": _client_mix_rmse(data, p_sel, w),
                         "fin_rmse_own_regime": _client_mix_rmse(data, p_fin, w), **{f"w_{k}": v for k, v in w.items()}}
                for nm, summ in _by_subset(data, p_sel).items():
                    extra[f"sel_rmse_{nm}"] = summ["rmse"]
                for nm, summ in _by_subset(data, p_fin).items():
                    extra[f"fin_rmse_{nm}"] = summ["rmse"]
                rows.append({"client_id": c, "n_windows": len(idx), "best_val_rmse": out["best_val_rmse"],
                             "selected_at_epoch": out["best_epoch"], "final_epoch": out["epochs_run"],
                             "train_compute_s": out["train_compute_s"],
                             **{f"sel_{k}": v for k, v in sel.items()}, **{f"fin_{k}": v for k, v in fin.items()},
                             **extra})
                say(f"    client {c}: val={out['best_val_rmse']:.2f} test_rmse(sel)={sel['rmse']:.2f}")
            cdf = pd.DataFrame(rows)
            cdf.to_csv(os.path.join(run_dir, "local_clients.csv"), index=False)
            pd.concat(hists).to_csv(os.path.join(run_dir, "history.csv"), index=False)
            _test_rows(data, preds).to_csv(os.path.join(run_dir, "test_predictions.csv"), index=False)
            mean_of = lambda pre: {k: float(cdf[f"{pre}_{k}"].mean()) for k in ("rmse", "mae", "nasa_score", "bias_mean_error")}
            result.update({
                "test_selected": mean_of("sel"), "test_final": mean_of("fin"),
                "test_aggregation_note": "Local-only metrics are the unweighted MEAN over the K client models, each evaluated on all test engines.",
                "local_client_spread": {"sel_rmse_min": float(cdf["sel_rmse"].min()), "sel_rmse_max": float(cdf["sel_rmse"].max()),
                                        "sel_rmse_std_across_clients": float(cdf["sel_rmse"].std(ddof=0))},
                "client_level": cdf[["client_id", "n_windows", "sel_rmse", "fin_rmse", "sel_rmse_own_regime",
                                     "fin_rmse_own_regime"]].to_dict(orient="records"),
                "val": {"best_val_rmse": float(cdf["best_val_rmse"].mean()), "sample_passes": R * E,
                        "final_epoch": R * E, "n_candidates": R},
                "optimizer_policy": {"optimizer": "Adam", "client_state": "one state per client for the whole run"},
                "timing": {"wall_s": TR.now(device) - t0, "train_compute_s": float(cdf["train_compute_s"].sum())},
                "comm": {"model_payload": pinfo, "total_bytes": 0, "note": "No communication."},
            })
            if len(subsets) > 1:
                result["test_selected"]["rmse_own_regime"] = float(cdf["sel_rmse_own_regime"].mean())
                result["test_final"]["rmse_own_regime"] = float(cdf["fin_rmse_own_regime"].mean())
                for nm in subsets:
                    result.setdefault("test_selected_by_subset", {})[nm] = {"rmse": float(cdf[f"sel_rmse_{nm}"].mean())}
                    result.setdefault("test_final_by_subset", {})[nm] = {"rmse": float(cdf[f"fin_rmse_{nm}"].mean())}
        if method == "fedavg" and len(subsets) > 1:
            cm = pd.DataFrame(crow)
            result["test_selected"]["rmse_own_regime"] = float(cm["global_sel_rmse_own_regime"].mean())
            result["test_final"]["rmse_own_regime"] = float(cm["global_fin_rmse_own_regime"].mean())
    result["finished"] = dt.datetime.now().isoformat(timespec="seconds")
    result["status"] = "complete"
    _write_json(done, result)
    _write_json(os.path.join(run_dir, "status.json"), {"status": "complete", "finished": result["finished"]})
    if result.get("test_selected"):
        log.info("DONE %s | test RMSE selected=%.3f final=%.3f | NASA selected=%.1f",
                 rid, result["test_selected"]["rmse"], result["test_final"]["rmse"], result["test_selected"]["nasa_score"])
    else:
        log.info("DONE %s | validation-only run | best val RMSE=%.3f", rid, result["val"]["best_val_rmse"])
    return "done"


def resolve_ckpt_dir(out_arg, smoke: bool) -> str:
    """checkpoints/v2 for the default results store, checkpoints/v2_smoke for smoke runs,
    <out>/checkpoints for any other output directory (never overwrites checkpoints/v2)."""
    if out_arg and os.path.abspath(out_arg) != os.path.abspath(C.DEFAULT_OUT_DIR):
        return os.path.join(out_arg, "checkpoints")
    return C.DEFAULT_CKPT_DIR + ("_smoke" if smoke else "")


def build_plan(protocol_paths: List[str], suites: List[str], experiments: List[str], seeds_arg, seed_set: str,
               out_dir: str):
    """Plan over one or more protocol files; run ids are content-addressed and de-duplicated globally."""
    plan, unresolved, seen, matched = [], [], set(), set()
    for path in protocol_paths:
        proto = C.load_protocol(path)
        names = [n for n in experiments if n in proto["experiments"]]
        if suites:
            names += [n for n, e in proto["experiments"].items() if set(e.get("suites", [])) & set(suites)]
        names = list(dict.fromkeys(names))
        matched |= set(names)
        seeds = seeds_arg if seeds_arg else proto["seeds"][seed_set]
        for e in C.plan_runs(proto, names, seeds, out_dir=out_dir, unresolved=unresolved):
            e["protocol"] = os.path.relpath(path, ROOT).replace("\\", "/")
            if e["run_id"] in seen:
                continue
            seen.add(e["run_id"])
            plan.append(e)
    unknown = [n for n in experiments if n not in matched]
    if unknown:
        raise KeyError(f"Unknown experiment(s) {unknown} in protocols {protocol_paths}")
    if not matched:
        raise ValueError(f"No experiments match suites {suites} in {protocol_paths}")
    return plan, unresolved


def main(argv: List[str] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--protocol", nargs="+", default=[C.DEFAULT_PROTOCOL],
                    help="one or more protocol JSON files (default: configs/fd001_protocol.json)")
    ap.add_argument("--suite", nargs="*", default=[])
    ap.add_argument("--experiments", nargs="*", default=[])
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--seed-set", default="primary", help="named seed list in the protocol (primary|fallback)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--smoke", action="store_true", help="tiny budget; writes to results/v2_smoke")
    ap.add_argument("--force", action="store_true", help="recompute complete runs (old directory is renamed, never deleted)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--stop-on-error", action="store_true")
    a = ap.parse_args(argv)

    out_dir = a.out or (C.DEFAULT_OUT_DIR + "_smoke" if a.smoke else C.DEFAULT_OUT_DIR)
    if a.list:
        for path in a.protocol:
            proto = C.load_protocol(path)
            print(f"== {os.path.relpath(path, ROOT)}")
            print("Suites:", ", ".join(C.all_suites(proto)))
            for n, e in proto["experiments"].items():
                try:
                    k = f"{len(C.expand_experiment(proto, n, out_dir))} config(s)"
                except C.UnresolvedExperiment:
                    k = "unresolved (needs tuning selection)"
                print(f"  {n:30s} [{','.join(e.get('suites', []))}] {k}: {e['description']}")
            print("Seed sets:", proto["seeds"])
        return 0
    if not (a.suite or a.experiments):
        ap.error("give --suite and/or --experiments (or --list)")
    ckpt_dir = resolve_ckpt_dir(a.out, a.smoke)
    plan, unresolved = build_plan(a.protocol, a.suite, a.experiments, a.seeds, a.seed_set, out_dir)
    if a.dry_run:          # no log file, nothing written
        print(f"{len(plan)} unique runs | out={out_dir} | ckpt={ckpt_dir}")
        for e in plan:
            status = "complete" if os.path.exists(os.path.join(out_dir, "runs", e["run_id"], "metrics.json")) else "pending"
            print(f"{e['run_id']:32s} {e['experiment']:30s} {e['grid_label']:40s} seed={e['seed']:<5d} {status}"
                  + (f"  (also: {e['aliases']})" if e["aliases"] else ""))
        for u in unresolved:
            print("UNRESOLVED:", u)
        return 0
    logpath = _setup_logging(out_dir)
    log.info("Protocols: %s | suites: %s | experiments: %s | %d unique runs | out=%s | ckpt=%s | log=%s",
             a.protocol, a.suite, a.experiments, len(plan), out_dir, ckpt_dir, logpath)
    for u in unresolved:
        log.warning("UNRESOLVED (skipped): %s", u)
    status = {"done": 0, "skipped": 0, "failed": 0}
    failures = []
    for i, e in enumerate(plan, 1):
        log.info("[%d/%d]", i, len(plan))
        try:
            status[execute_run(e, out_dir, ckpt_dir, a.smoke, a.force)] += 1
        except Exception as ex:   # record and continue; failed runs leave no metrics.json
            status["failed"] += 1
            failures.append({"run_id": e["run_id"], "experiment": e["experiment"], "grid": e["grid_label"],
                             "seed": e["seed"], "error": repr(ex), "time": dt.datetime.now().isoformat(timespec="seconds")})
            log.error("FAILED %s: %s\n%s", e["run_id"], ex, traceback.format_exc())
            if a.stop_on_error:
                break
    if failures:
        with open(os.path.join(out_dir, "failures.jsonl"), "a", encoding="utf-8") as f:
            for x in failures:
                f.write(json.dumps(x) + "\n")
    log.info("Finished: %s", status)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
