"""
research/config.py
------------------
Loads the JSON protocol file, expands experiments into concrete runs
(experiment x grid point x seed) and gives every run a content-addressed ID.

A run's ID is a hash of its *fully resolved* configuration plus its seed, so
two experiments that resolve to the same configuration (e.g. ``fedavg_iid`` and
the R=20 point of ``sweep_rounds``) share one run instead of training twice,
and changing any hyperparameter can never silently re-use stale results.
"""

import copy
import hashlib
import itertools
import json
import os
from typing import Any, Dict, List, Optional

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_PROTOCOL = os.path.join(BASE_DIR, "configs", "fd001_protocol.json")
DEFAULT_OUT_DIR = os.path.join(BASE_DIR, "results", "v2")
DEFAULT_CKPT_DIR = os.path.join(BASE_DIR, "checkpoints", "v2")
DATA_DIR = os.path.join(BASE_DIR, "CMAPSSData")

METHODS = ("centralized", "fedavg", "local")
# Original partitions (manuscript v1) + revision partitions.  New options are
# opt-in through experiment overrides only, so the resolved configuration -- and
# therefore the content hash -- of every original experiment is unchanged
# (asserted in tests/test_revision.py against docs/provenance/).
PARTITIONS = ("iid_window", "dirichlet_window", "engine",
              "quantity_window", "quantity_matched", "dirichlet_balanced", "regime_engine")
OPTIMIZER_STATE_POLICIES = ("reset_each_round", "persist_per_client")
TRANSPORTS = ("inmemory", "tcp_loopback")
LR_SCHEDULES = ("constant", "cosine")


def load_protocol(path: str = DEFAULT_PROTOCOL) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def deep_update(base: Dict[str, Any], upd: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge ``upd`` into a copy of ``base``."""
    out = copy.deepcopy(base)
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def set_dotted(cfg: Dict[str, Any], key: str, value: Any) -> None:
    """Set ``cfg["a"]["b"] = value`` for ``key == "a.b"``."""
    parts = key.split(".")
    d = cfg
    for p in parts[:-1]:
        d = d[p]
    if parts[-1] not in d:
        raise KeyError(f"Unknown config key in grid: {key}")
    d[parts[-1]] = value


def resolve_derived(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Fill derived values so that the stored config is fully explicit."""
    cfg = copy.deepcopy(cfg)
    fed, cen = cfg["fed"], cfg["centralized"]
    if cfg["method"] == "centralized":
        # Budget matching: centralized sees every training window R*E times,
        # exactly like FedAvg with full participation; selection granularity
        # (every E epochs) gives the same number of checkpoint candidates (R).
        if cen["early_stopping"]:
            cen["epochs"] = cen["max_epochs_es"]
        elif cen["epochs"] is None:
            cen["epochs"] = fed["num_rounds"] * fed["local_epochs"]
        if cen["select_every"] is None:
            cen["select_every"] = fed["local_epochs"]
        # Partition settings are irrelevant for the pooled baseline.
        cfg["fed"] = {k: fed[k] for k in ("num_rounds", "local_epochs")}
        if cen.get("optimizer_reset_every") is not None and int(cen["optimizer_reset_every"]) < 1:
            raise ValueError("centralized.optimizer_reset_every must be >= 1")
    else:
        cfg.pop("centralized", None)
        if fed["partition"] not in PARTITIONS:
            raise ValueError(f"Unknown partition {fed['partition']}")
        alpha_kinds = ("dirichlet_window", "dirichlet_balanced", "quantity_matched")
        if fed["partition"] in alpha_kinds and fed["dirichlet_alpha"] is None:
            raise ValueError(f"{fed['partition']} partition requires fed.dirichlet_alpha")
        if fed["partition"] not in alpha_kinds:
            fed["dirichlet_alpha"] = None
        if fed["partition"] == "quantity_window" and fed.get("quantity_alpha") is None:
            raise ValueError("quantity_window partition requires fed.quantity_alpha")
        if fed["partition"] == "regime_engine" and fed.get("regime_purity") is None:
            raise ValueError("regime_engine partition requires fed.regime_purity")
        if fed["fraction_fit"] != 1.0:
            raise NotImplementedError("Only full participation (fraction_fit=1.0) is implemented.")
        if fed.get("optimizer_state", "reset_each_round") not in OPTIMIZER_STATE_POLICIES:
            raise ValueError(f"Unknown fed.optimizer_state {fed.get('optimizer_state')}")
        if fed.get("transport", "inmemory") not in TRANSPORTS:
            raise ValueError(f"Unknown fed.transport {fed.get('transport')}")
        if fed.get("compute_budget_epochs") is not None:
            if fed["num_rounds"] * fed["local_epochs"] != fed["compute_budget_epochs"]:
                raise ValueError(f"Fixed-compute violation: R x E = {fed['num_rounds']} x {fed['local_epochs']} "
                                 f"!= {fed['compute_budget_epochs']}")
    if cfg["train"].get("lr_schedule", "constant") not in LR_SCHEDULES:
        raise ValueError(f"Unknown train.lr_schedule {cfg['train'].get('lr_schedule')}")
    if cfg["method"] not in METHODS:
        raise ValueError(f"Unknown method {cfg['method']}")
    return cfg


def config_hash(cfg: Dict[str, Any]) -> str:
    blob = json.dumps(cfg, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:10]


def grid_label(point: Dict[str, Any]) -> str:
    if not point:
        return "default"
    return ",".join(f"{k.split('.')[-1]}={v}" for k, v in point.items())


class UnresolvedExperiment(RuntimeError):
    """An experiment whose configuration depends on an output that does not exist yet
    (``centralized_tuned`` before the tuning grid has been run and selected)."""


def tuning_selection_path(out_dir: str, grid_experiment: str) -> str:
    return os.path.join(out_dir, "tuning", f"{grid_experiment}.selection.json")


def _grid_points(exp: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Cartesian product over ``grid``; ``grid_zip`` holds lists that vary TOGETHER
    (e.g. rounds and local epochs of the fixed-compute sweep)."""
    grid = exp.get("grid", {})
    keys = list(grid.keys())
    points = [dict(zip(keys, vals)) for vals in itertools.product(*[grid[k] for k in keys])] or [{}]
    z = exp.get("grid_zip")
    if z:
        if len({len(v) for v in z.values()}) != 1:
            raise ValueError("grid_zip lists must have equal length")
        zkeys = list(z.keys())
        zpoints = [dict(zip(zkeys, vals)) for vals in zip(*[z[k] for k in zkeys])]
        points = [dict(p, **zp) for p in points for zp in zpoints]
    return points


def expand_experiment(protocol: Dict[str, Any], name: str, out_dir: Optional[str] = None) -> List[Dict[str, Any]]:
    """Return one resolved config per grid point of experiment ``name``.

    ``tuned_from`` experiments take their training hyperparameters from the
    validation-only selection file written by ``research.tuning``; while that
    file does not exist the experiment is unresolved (``UnresolvedExperiment``).
    """
    exp = protocol["experiments"][name]
    base = deep_update(protocol["base"], exp.get("overrides", {}))
    base["method"] = exp["method"]
    if exp.get("tuned_from"):
        sel_path = tuning_selection_path(out_dir or DEFAULT_OUT_DIR, exp["tuned_from"])
        if not os.path.exists(sel_path):
            raise UnresolvedExperiment(f"{name}: selection file {sel_path} not found; run the "
                                       f"'{exp['tuned_from']}' grid and `python -m research.tuning` first")
        with open(sel_path, "r", encoding="utf-8") as f:
            sel = json.load(f)
        for k, v in sel["selected_grid_point"].items():
            set_dotted(base, k, v)
    points = _grid_points(exp)
    out = []
    for point in points:
        cfg = copy.deepcopy(base)
        for k, v in point.items():
            set_dotted(cfg, k, v)
        cfg = resolve_derived(cfg)
        out.append({"experiment": name, "grid_point": point, "grid_label": grid_label(point),
                    "config": cfg, "config_hash": config_hash(cfg)})
    return out


def run_id(method: str, cfg_hash: str, seed: int) -> str:
    return f"{method}-{cfg_hash}-s{seed}"


def experiments_for_suites(protocol: Dict[str, Any], suites: List[str]) -> List[str]:
    names = [n for n, e in protocol["experiments"].items() if set(e.get("suites", [])) & set(suites)]
    if not names:
        raise ValueError(f"No experiments match suites {suites}")
    return names


def all_suites(protocol: Dict[str, Any]) -> List[str]:
    return sorted({s for e in protocol["experiments"].values() for s in e.get("suites", [])})


def plan_runs(protocol: Dict[str, Any], experiments: List[str], seeds: List[int],
              out_dir: Optional[str] = None, unresolved: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    """Expand experiments x grid x seeds; identical resolved configs are de-duplicated.

    If ``unresolved`` is a list, experiments that cannot be resolved yet are
    reported in it and skipped; otherwise ``UnresolvedExperiment`` propagates.
    """
    plan, seen = [], {}
    for name in experiments:
        if name not in protocol["experiments"]:
            raise KeyError(f"Unknown experiment '{name}'. Known: {list(protocol['experiments'])}")
        try:
            points = expand_experiment(protocol, name, out_dir)
        except UnresolvedExperiment as ex:
            if unresolved is None:
                raise
            unresolved.append(str(ex))
            continue
        for point in points:
            for seed in seeds:
                rid = run_id(point["config"]["method"], point["config_hash"], seed)
                entry = seen.get(rid)
                if entry is None:
                    entry = dict(point, seed=seed, run_id=rid, aliases=[])
                    seen[rid] = entry
                    plan.append(entry)
                else:
                    entry["aliases"].append((name, point["grid_label"]))
    return plan


def smoke_override(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Shrink the budget for a quick end-to-end smoke test (never used for paper results)."""
    cfg = copy.deepcopy(cfg)
    if cfg["method"] == "centralized":
        cfg["centralized"]["epochs"] = 2
        cfg["centralized"]["max_epochs_es"] = 2
        cfg["centralized"]["select_every"] = 1
        if cfg["centralized"].get("optimizer_reset_every"):
            cfg["centralized"]["optimizer_reset_every"] = 1
        cfg["fed"] = {"num_rounds": 2, "local_epochs": 1}
    else:
        cfg["fed"]["num_rounds"] = 2
        cfg["fed"]["local_epochs"] = 1
        cfg["fed"].pop("compute_budget_epochs", None)   # smoke budget is not the paper budget
    return cfg
