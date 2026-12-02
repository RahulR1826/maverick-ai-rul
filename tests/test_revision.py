"""Tests for the reviewer-revision capabilities (research/ pipeline)."""

import copy
import hashlib
import json
import os

import numpy as np
import pandas as pd
import pytest
import torch

from research import config as C
from research import stats as S
from research import trainer as TR
from research.data import (CONDITIONS, WindowSet, assign_conditions, data_size_report, get_data)
from research.partition import PartitionError, client_stats, partition, partition_seed
from research.transport import LoopbackFederation, deserialize_arrays, serialize_arrays, summarize_log

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAVE_FD001 = os.path.exists(os.path.join(C.DATA_DIR, "train_FD001.txt"))
HAVE_FD002 = os.path.exists(os.path.join(C.DATA_DIR, "train_FD002.txt"))
P1 = C.load_protocol(os.path.join(ROOT, "configs", "fd001_protocol.json"))
P2 = C.load_protocol(os.path.join(ROOT, "configs", "fd002_protocol.json"))
SEEDS = [42, 123, 2026, 3407, 9001]
needs_fd001 = pytest.mark.skipif(not HAVE_FD001, reason="C-MAPSS FD001 not present")
needs_fd002 = pytest.mark.skipif(not (HAVE_FD001 and HAVE_FD002), reason="C-MAPSS FD002 not present")


def _multi_cfg(subsets, cap=None):
    return dict(P2["base"]["data"], dataset_id="+".join(subsets), subsets=subsets, train_engines_per_subset=cap)


# =============================================================== protocol / config
def test_original_configuration_hashes_unchanged():
    orig = json.load(open(os.path.join(ROOT, "docs", "provenance", "original_config_hashes.json")))
    now = {}
    for n in P1["experiments"]:
        try:
            for p in C.expand_experiment(P1, n, "/nonexistent"):
                now[f"{n}|{p['grid_label']}"] = p["config_hash"]
        except C.UnresolvedExperiment:
            pass
    assert {k: now.get(k) for k in orig} == orig


def test_seed_lists_are_the_original_five():
    for p in (P1, P2):
        assert p["seeds"]["primary"] == SEEDS


def test_fixed_compute_grid_keeps_budget_and_everything_else():
    for exp in ("fixed_compute_reset", "fixed_compute_persist"):
        pts = C.expand_experiment(P1, exp)
        assert [(p["config"]["fed"]["num_rounds"], p["config"]["fed"]["local_epochs"]) for p in pts] == \
            [(5, 20), (10, 10), (20, 5), (25, 4), (50, 2), (100, 1)]
        for p in pts:
            f, t = p["config"]["fed"], p["config"]["train"]
            assert f["num_rounds"] * f["local_epochs"] == 100 and f["num_clients"] == 5 and f["partition"] == "iid_window"
            assert f["transport"] == "tcp_loopback"
            assert (t["batch_size"], t["learning_rate"], t["weight_decay"], t["grad_clip"]) == (256, 0.001, 1e-05, 1.0)
            assert p["config"]["model"] == P1["base"]["model"] and p["config"]["data"] == P1["base"]["data"]


def test_fixed_compute_budget_violation_is_rejected():
    bad = copy.deepcopy(P1)
    bad["experiments"]["fixed_compute_reset"]["grid_zip"]["fed.local_epochs"][0] = 19
    with pytest.raises(ValueError, match="Fixed-compute"):
        C.expand_experiment(bad, "fixed_compute_reset")


def test_grid_zip_requires_equal_lengths():
    bad = copy.deepcopy(P1)
    bad["experiments"]["fixed_compute_reset"]["grid_zip"]["fed.local_epochs"].pop()
    with pytest.raises(ValueError):
        C.expand_experiment(bad, "fixed_compute_reset")


def test_tuning_grid_is_validation_only_and_architecture_fixed():
    pts = C.expand_experiment(P1, "pooled_tuning_grid")
    assert len(pts) == 36
    for p in pts:
        assert p["config"]["eval"]["skip_test"] is True
        assert p["config"]["model"] == P1["base"]["model"]
        assert p["config"]["centralized"]["epochs"] == 100 and p["config"]["centralized"]["select_every"] == 5


def test_tuned_experiment_is_unresolved_without_selection(tmp_path):
    with pytest.raises(C.UnresolvedExperiment):
        C.expand_experiment(P1, "centralized_tuned", str(tmp_path))
    un = []
    plan = C.plan_runs(P1, ["centralized_tuned", "centralized"], [42], str(tmp_path), un)
    assert len(plan) == 1 and len(un) == 1


def test_tuned_experiment_takes_selected_hyperparameters_without_skip_test(tmp_path):
    os.makedirs(tmp_path / "tuning")
    sel = {"selected_grid_point": {"train.learning_rate": 0.0003, "train.weight_decay": 0.001,
                                   "train.batch_size": 128, "train.lr_schedule": "cosine"}}
    (tmp_path / "tuning" / "pooled_tuning_grid.selection.json").write_text(json.dumps(sel))
    cfg = C.expand_experiment(P1, "centralized_tuned", str(tmp_path))[0]["config"]
    assert cfg["train"]["learning_rate"] == 0.0003 and cfg["train"]["lr_schedule"] == "cosine"
    assert "eval" not in cfg and cfg["model"] == P1["base"]["model"]


def test_unknown_policies_rejected():
    for key, val in (("optimizer_state", "magic"), ("transport", "carrier_pigeon")):
        bad = copy.deepcopy(P1)
        bad["experiments"]["fedavg_iid"]["overrides"]["fed"][key] = val
        with pytest.raises(ValueError):
            C.expand_experiment(bad, "fedavg_iid")


# =============================================================== data
@needs_fd001
def test_fd001_arrays_unchanged_by_revision():
    d = get_data(P1["base"]["data"], C.DATA_DIR)
    h = hashlib.sha256()
    for ws in (d.train, d.val, d.test):
        for a in (ws.X, ws.y, ws.unit, ws.cycle):
            h.update(a.tobytes())
    assert h.hexdigest() == open(os.path.join(ROOT, "docs", "provenance", "fd001_arrays_sha256.txt")).read().strip()
    assert np.allclose(d.train.cond_frac[:, 0], 1.0)      # FD001 = one operating condition


@needs_fd001
def test_raw_data_size_from_actual_arrays():
    r = data_size_report(get_data(P1["base"]["data"], C.DATA_DIR))
    assert r["windows_feature_bytes"] == 15630 * 30 * 17 * 4 == 31_885_200
    assert r["windows_label_bytes"] == 15630 * 4
    assert abs(r["windows_feature_MB"] - 31.8852) < 1e-9
    assert r["cycle_table_total_bytes"] == 18240 * 18 * 4      # the representation behind "1.3 MB"


def test_condition_assignment_uses_settings_and_rejects_unknown():
    df = pd.DataFrame({"os_1": [0.001, 42.003, 24.999, 10.0], "os_2": [0, 0.84, 0.62, 0.25], "os_3": [100, 100, 60, 100]})
    assert assign_conditions(df).tolist() == [0, 5, 3, 1]
    with pytest.raises(ValueError):
        assign_conditions(pd.DataFrame({"os_1": [5.0], "os_2": [0], "os_3": [100]}))


@needs_fd002
def test_fd002_preprocessing_compatible_and_leak_free():
    d = get_data(P2["base"]["data"], C.DATA_DIR)
    assert d.train.X.shape[1:] == (30, 17) and d.test.X.shape == (259, 30, 17)
    assert d.meta["n_features"] == 17 and d.meta["feature_cols"] == get_data(P1["base"]["data"], C.DATA_DIR).meta["feature_cols"]
    assert len(d.train_units) == 234 and len(d.val_units) == 26
    assert not set(d.train_units) & set(d.val_units)
    assert set(np.unique(d.train.unit)) == set(d.train_units)
    assert len(d.meta["test_engines_padded"]) == 6               # FD002 test engines shorter than 30 cycles
    # every FD002 engine visits all six conditions; z-scored sensors are ~N(0,1) per condition on training rows
    assert (d.train.cond_frac.mean(0) > 0.1).all()
    s_idx = [i for i, c in enumerate(d.feature_cols) if c.startswith("s_")]
    assert abs(float(d.train.X[:, -1, s_idx].mean())) < 0.1
    assert (d.train.y <= 125).all() and np.isfinite(d.test.X).all()


@needs_fd002
def test_combined_regime_data_balanced_and_engine_isolated():
    d = get_data(_multi_cfg(["FD001", "FD002"], {"FD002": 90}), C.DATA_DIR)
    sp = d.meta["split_per_subset"]
    assert len(sp["FD001"]["train_units"]) == 90 and len(sp["FD002"]["train_units"]) == 90
    assert sp["FD001"]["val_units"] == [1000 + u for u in get_data(P1["base"]["data"], C.DATA_DIR).val_units]
    allsets = [set(sp[s][k]) for s in sp for k in ("train_units", "val_units", "unused_train_units")]
    assert sum(len(x) for x in allsets) == len(set().union(*allsets))           # disjoint
    assert d.meta["windows_per_subset"]["FD001"] == 15630
    assert len(d.test) == 359 and set(np.unique(d.test.source)) == {0, 1}


# =============================================================== partitions
@needs_fd001
@pytest.mark.parametrize("kind,extra", [("quantity_window", {"quantity_alpha": 0.5}),
                                        ("quantity_matched", {"dirichlet_alpha": 0.1}),
                                        ("dirichlet_balanced", {"dirichlet_alpha": 0.1}),
                                        ("dirichlet_balanced", {"dirichlet_alpha": 1.0})])
def test_new_partitions_complete_and_deterministic(kind, extra):
    d = get_data(P1["base"]["data"], C.DATA_DIR)
    f = dict(P1["base"]["fed"], partition=kind, **extra)
    a, b = partition(d.train, f, 125, 42), partition(d.train, f, 125, 42)
    allidx = np.concatenate(a["indices"])
    assert len(allidx) == len(d.train) and len(np.unique(allidx)) == len(d.train)   # no duplicate / discarded window
    assert all(np.array_equal(x, y) for x, y in zip(a["indices"], b["indices"]))
    c = partition(d.train, f, 125, 123)
    assert not all(np.array_equal(x, y) for x, y in zip(a["indices"], c["indices"]))


@needs_fd001
def test_quantity_matched_copies_sizes_but_not_labels():
    d = get_data(P1["base"]["data"], C.DATA_DIR)
    f = dict(P1["base"]["fed"], dirichlet_alpha=0.1)
    lq = partition(d.train, dict(f, partition="dirichlet_window"), 125, 2026)
    q = partition(d.train, dict(f, partition="quantity_matched"), 125, 2026)
    assert [len(i) for i in q["indices"]] == [len(i) for i in lq["indices"]]
    tv = lambda p: np.mean([r["rul_bin_tv_vs_pool"] for r in client_stats(d.train, p["indices"], 125, 10)])
    assert tv(q) < 0.06 < 0.3 < tv(lq)


@needs_fd001
def test_dirichlet_balanced_has_equal_sizes_and_label_skew():
    d = get_data(P1["base"]["data"], C.DATA_DIR)
    p = partition(d.train, dict(P1["base"]["fed"], partition="dirichlet_balanced", dirichlet_alpha=0.1), 125, 42)
    sizes = [len(i) for i in p["indices"]]
    assert max(sizes) - min(sizes) <= 10
    cs = client_stats(d.train, p["indices"], 125, 10)
    assert np.mean([r["rul_bin_tv_vs_pool"] for r in cs]) > 0.4


@needs_fd002
@pytest.mark.parametrize("purity,dom", [(0.5, (15, 15)), (0.8, (24, 6)), (1.0, (30, 0))])
def test_regime_partition_engine_counts_and_condition_distributions(purity, dom):
    d = get_data(_multi_cfg(["FD001", "FD002"], {"FD002": 90}), C.DATA_DIR)
    f = dict(P2["base"]["fed"], num_clients=6, partition="regime_engine", regime_purity=purity)
    p = partition(d.train, f, 125, 42)
    cs = client_stats(d.train, p["indices"], 125, 10, ["FD001", "FD002"])
    assert sum(r["n_windows"] for r in cs) == len(d.train)
    assert all(r["n_engines"] == 30 and r["n_engines_exclusive"] == 30 for r in cs)
    assert [(r["n_engines_FD001"], r["n_engines_FD002"]) for r in cs[:3]] == [dom] * 3
    assert [(r["n_engines_FD002"], r["n_engines_FD001"]) for r in cs[3:]] == [dom] * 3
    if purity == 1.0:   # FD001-only clients run exclusively in condition 0; FD002-only clients see all six
        assert all(r["cond_dist"][0] == 1.0 for r in cs[:3])
        assert all(min(r["cond_dist"]) > 0.05 for r in cs[3:])


def test_regime_partition_requires_two_subsets():
    ws = WindowSet(np.zeros((4, 30, 17), np.float32), np.zeros(4, np.float32), np.arange(4, dtype=np.int32),
                   np.zeros(4, np.int32))
    with pytest.raises(PartitionError):
        partition(ws, dict(P2["base"]["fed"], num_clients=2, partition="regime_engine", regime_purity=1.0,
                           min_client_windows=1), 125, 1)


def test_original_partition_seed_unchanged():
    f = dict(P1["base"]["fed"], partition="dirichlet_window", dirichlet_alpha=0.5)
    from research.partition import derive_seed
    assert partition_seed(42, f) == derive_seed(42, "partition", "dirichlet_window", 5, 0.5)


# =============================================================== trainer (synthetic, CPU)
class _Data:
    def __init__(self, n=96, seed=0):
        g = np.random.default_rng(seed)
        mk = lambda m: WindowSet(g.normal(size=(m, 30, 17)).astype(np.float32), g.uniform(0, 125, m).astype(np.float32),
                                 np.arange(m, dtype=np.int32), np.zeros(m, np.int32))
        self.train, self.val, self.test = mk(n), mk(24), mk(10)


SMALL = {"hidden_size": 8, "num_layers": 1, "dropout": 0.0, "bidirectional": False}
TRAIN = {"batch_size": 32, "learning_rate": 0.01, "weight_decay": 0.0, "grad_clip": 1.0}
CPU = torch.device("cpu")


def _fed(T, policy="reset_each_round", transport=None, R=3, E=2, K=3):
    model = TR.init_model(SMALL, 17, 7, CPU)
    torch.manual_seed(1)
    idx = np.array_split(np.arange(96), K)
    return TR.run_fedavg(model, idx, T, TRAIN, {"num_rounds": R, "local_epochs": E, "optimizer_state": policy},
                         7, CPU, transport=transport)


def test_optimizer_state_policy(monkeypatch):
    T = TR.Tensors(_Data(), CPU)
    calls = {"n": 0}
    orig = TR.make_optimizer
    def counting(m, cfg):
        calls["n"] += 1
        return orig(m, cfg)
    monkeypatch.setattr(TR, "make_optimizer", counting)
    _fed(T, "reset_each_round")
    assert calls["n"] == 3 * 3            # K x R fresh optimizers
    calls["n"] = 0
    a = _fed(T, "persist_per_client")
    assert calls["n"] == 3                # one per client for the whole run
    monkeypatch.setattr(TR, "make_optimizer", orig)
    b = _fed(T, "reset_each_round")
    assert not all(torch.equal(a["final_state"][k], b["final_state"][k]) for k in a["final_state"])


def test_tcp_transport_is_numerically_transparent_and_counts_bytes():
    T = TR.Tensors(_Data(), CPU)
    ref = _fed(T)
    with LoopbackFederation(3) as tp:
        got = _fed(T, transport=tp)
        log = list(tp.log)
    assert all(torch.equal(ref["final_state"][k], got["final_state"][k]) for k in ref["final_state"])
    assert ref["best_val_rmse"] == got["best_val_rmse"]
    s = summarize_log(log)
    assert s["n_messages"] == 2 * 3 * 3
    assert s["server_sent_model_bytes"] == s["clients_received_model_bytes"]
    assert s["clients_sent_update_bytes"] == s["server_received_update_bytes"]
    from research.comm import payload_info
    S_ = payload_info(TR.init_model(SMALL, 17, 7, CPU))["serialized_payload_bytes"]
    assert s["total_payload_bytes"] == 2 * 3 * 3 * S_
    n_t = len(TR.init_model(SMALL, 17, 7, CPU).state_dict())
    assert s["total_framing_bytes"] == 18 * (29 + 4 + 8 * n_t)
    assert s["total_socket_bytes"] == s["total_payload_bytes"] + s["total_framing_bytes"]


def test_serialization_roundtrip_exact():
    arrs = [np.random.default_rng(0).normal(size=(3, 4)).astype(np.float32), np.arange(5, dtype=np.float32)]
    body, payload = serialize_arrays(arrs)
    back = deserialize_arrays(body)
    assert all(np.array_equal(a, b) and a.dtype == b.dtype for a, b in zip(arrs, back))
    assert payload == len(body) - 4 - 8 * len(arrs)


def test_transport_passes_sample_counts():
    with LoopbackFederation(2) as tp:
        out, n = tp.upload(1, 1, [np.ones(3, np.float32)], 1234)
        assert n == 1234 and np.array_equal(out[0], np.ones(3, np.float32))


def test_checkpoint_selection_and_optimizer_reset_schedule(monkeypatch):
    T = TR.Tensors(_Data(), CPU)
    model = TR.init_model(SMALL, 17, 7, CPU)
    out = TR.train_single(model, T.Xtr, T.ytr, T, TRAIN, 10, 5, torch.Generator().manual_seed(0), CPU)
    cand = [h for h in out["history"] if h["candidate"]]
    assert [h["epoch"] for h in cand] == [5, 10]
    assert out["best_epoch"] == min(cand, key=lambda h: h["val_rmse"])["epoch"]
    assert out["best_val_rmse"] == min(h["val_rmse"] for h in cand)
    calls = {"n": 0}
    orig = TR.make_optimizer
    monkeypatch.setattr(TR, "make_optimizer", lambda m, c: (calls.__setitem__("n", calls["n"] + 1), orig(m, c))[1])
    TR.train_single(TR.init_model(SMALL, 17, 7, CPU), T.Xtr, T.ytr, T, TRAIN, 10, 5,
                    torch.Generator().manual_seed(0), CPU, optimizer_reset_every=5)
    assert calls["n"] == 1 + 2


def test_cosine_schedule_decays_to_zero():
    T = TR.Tensors(_Data(), CPU)
    out = TR.train_single(TR.init_model(SMALL, 17, 7, CPU), T.Xtr, T.ytr, T, dict(TRAIN, lr_schedule="cosine"), 4, 2,
                          torch.Generator().manual_seed(0), CPU)
    lrs = [h["lr"] for h in out["history"]]
    assert lrs[0] == 0.01 and lrs == sorted(lrs, reverse=True) and lrs[-1] < 0.01


# =============================================================== statistics
def test_sign_flip_minimum_p_with_five_seeds():
    assert S.sign_flip_p([-1, -2, -3, -1.5, -0.5]) == pytest.approx(0.0625)
    assert S.min_attainable_p(5) == 0.0625


def test_paired_summary_and_t_interval():
    a = {42: 13.0, 123: 13.5, 2026: 12.8, 3407: 13.2, 9001: 13.1, 7: 99.0}
    b = {42: 14.0, 123: 14.1, 2026: 14.5, 3407: 13.9, 9001: 14.2}
    ps = S.paired_summary(a, b)
    assert ps["n_matched_seeds"] == 5 and ps["seeds"] == [42, 123, 2026, 3407, 9001]
    d = np.array([-1.0, -0.6, -1.7, -0.7, -1.1])
    assert ps["mean_diff"] == pytest.approx(d.mean()) and ps["sd_diff"] == pytest.approx(d.std(ddof=1))
    half = 2.7764451051977987 * d.std(ddof=1) / np.sqrt(5)
    assert ps["ci95_low"] == pytest.approx(d.mean() - half) and ps["ci95_high"] == pytest.approx(d.mean() + half)
    assert ps["wins_a_lower"] == 5 and ps["sign_flip_p_two_sided"] == pytest.approx(0.0625)


# =============================================================== tuning / runner / outputs
def _fake_tuning_store(tmp_path, with_test=False, drop=None):
    for p in C.expand_experiment(P1, "pooled_tuning_grid"):
        for s in SEEDS:
            if drop and (p["grid_label"], s) == drop:
                continue
            rid = C.run_id("centralized", p["config_hash"], s)
            d = tmp_path / "runs" / rid
            d.mkdir(parents=True)
            lr = p["grid_point"]["train.learning_rate"]
            m = {"status": "complete", "smoke": False, "val": {"best_val_rmse": 12 + abs(lr - 0.001) * 100 + s / 1e5},
                 "test_selected": {"rmse": 1.0} if with_test else None, "test_final": None}
            (d / "metrics.json").write_text(json.dumps(m))


def test_tuning_selects_by_mean_validation(tmp_path):
    from research.tuning import select
    _fake_tuning_store(tmp_path)
    sel = select(P1, "pooled_tuning_grid", SEEDS, str(tmp_path), C.DEFAULT_PROTOCOL)
    assert sel["selected_grid_point"]["train.learning_rate"] == 0.001 and sel["test_set_used"] is False
    assert sel["selected_grid_label"].startswith("learning_rate=0.001,weight_decay=1e-05,batch_size=128")   # tie -> grid order


def test_tuning_refuses_incomplete_grid_or_test_metrics(tmp_path):
    from research.tuning import TuningError, select
    _fake_tuning_store(tmp_path / "a", drop=("learning_rate=0.003,weight_decay=0.001,batch_size=256,lr_schedule=cosine", 9001))
    with pytest.raises(TuningError, match="lack seeds"):
        select(P1, "pooled_tuning_grid", SEEDS, str(tmp_path / "a"), C.DEFAULT_PROTOCOL)
    _fake_tuning_store(tmp_path / "b", with_test=True)
    with pytest.raises(TuningError, match="test metrics"):
        select(P1, "pooled_tuning_grid", SEEDS, str(tmp_path / "b"), C.DEFAULT_PROTOCOL)


def test_runner_resumes_and_never_overwrites(tmp_path):
    from research.run import execute_run
    entry = dict(C.plan_runs(P1, ["fedavg_iid"], [42])[0])
    d = tmp_path / "runs" / entry["run_id"]
    d.mkdir(parents=True)
    (d / "metrics.json").write_text("{}")
    assert execute_run(entry, str(tmp_path), str(tmp_path / "ck"), False, False) == "skipped"
    assert (d / "metrics.json").read_text() == "{}"


def test_runner_failure_is_recorded(tmp_path):
    from research.run import execute_run
    entry = copy.deepcopy(C.plan_runs(P1, ["fedavg_iid"], [42])[0])
    entry["config"]["data"]["dataset_id"] = "FD999"
    with pytest.raises(Exception):
        execute_run(entry, str(tmp_path), str(tmp_path / "ck"), True, False)
    d = tmp_path / "runs" / entry["run_id"]
    assert json.loads((d / "status.json").read_text())["status"] == "failed"
    assert (d / "error.log").exists() and not (d / "metrics.json").exists()


def test_checkpoint_dir_never_defaults_to_paper_store_for_custom_out(tmp_path):
    from research.run import resolve_ckpt_dir
    assert resolve_ckpt_dir(str(tmp_path), False) == os.path.join(str(tmp_path), "checkpoints")
    assert resolve_ckpt_dir(None, True).endswith("v2_smoke")


def test_revision_store_rejects_smoke_runs(tmp_path):
    from research.revision import Store
    p = C.expand_experiment(P1, "fedavg_iid")[0]
    d = tmp_path / "runs" / C.run_id("fedavg", p["config_hash"], 42)
    d.mkdir(parents=True)
    (d / "metrics.json").write_text(json.dumps({"status": "complete", "smoke": True}))
    st = Store(str(tmp_path), [C.DEFAULT_PROTOCOL])
    rec = [r for r in st.recs if r["experiment"] == "fedavg_iid" and r["seed"] == 42][0]
    assert rec["status"] == "smoke (rejected)" and st.metric("fedavg_iid") == {}
