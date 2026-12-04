"""Null test executor path (NOTES D-068): the work list, the recount and the equality with the serial loop.

The executor here runs IN PROCESS (it calls the same record functions a worker calls), so the test needs no subprocess; the process-level
pool is covered by tests/test_hardware.py (toy worker) and by scripts/compare_null_runs.py on a real run folder.
Owner command: ``pytest tests/test_null_executor.py -q``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from edge_research.atoms.atoms import AtomSet
from edge_research.config import load_config
from edge_research.nulltest import null
from edge_research.nulltest import worker as nw

FP = "basefp0123456789"
N, TRAIN = 1600, 1200


def _labels():
    idx = pd.date_range("2021-01-04", periods=N, freq="h", name="time")
    y = np.random.default_rng(3).normal(size=N).astype("float32")
    return pd.DataFrame({"y": y}, index=idx)


@pytest.fixture()
def world(monkeypatch):
    """Deterministic stand-in for the search: the statistic depends only on WHICH label rows sit at the start of the train segment."""
    def fake_search(aset, lab, cfg, rows, feature_table=None):
        v = float(lab.iloc[rows]["y"].to_numpy()[:100].mean() * 100)
        return {"n_surv": 3, "n_deep": 0, "n_cand": 3, "S_cont": v, "S": max(v, 0.0), "n_pass_f2": 1, "n_pass_all": 1, "deep_used": "none", "deep_note": ""}
    monkeypatch.setattr(null, "search_statistic", fake_search)
    cfg = load_config(overrides={"nulltest": {"replicates": 5}, "seed": 9})
    return cfg, AtomSet((0, TRAIN)), _labels(), slice(0, TRAIN)


def _executor_in_process(cfg, aset, labels, rows, calls):
    def ex(work, info):
        calls.append((list(work), dict(info)))
        for w in work:
            if w["kind"] == "real":
                rec = null.compute_real_record(aset, labels, cfg, rows, None, FP)
            else:
                rec = null.compute_replicate_record(aset, labels, cfg, rows, None, w["variant"], w["rep"], w["offset"], w["fingerprint"])
            Path(w["path"]).write_text(json.dumps(rec), encoding="utf-8")
        return {"paused": False}
    return ex


def _records(out):
    d = {}
    for f in sorted((Path(out) / "replicates").glob("*.json")):
        j = json.loads(f.read_text())
        j.pop("seconds", None)
        d[f.name] = j
    return d


def test_executor_path_gives_the_serial_result(world, tmp_path):
    cfg, aset, labels, rows = world
    s = null.run_null(aset, labels, cfg, rows, tmp_path / "serial", FP)
    calls: list = []
    p = null.run_null(aset, labels[["y"]], cfg, rows, tmp_path / "par", FP, executor=_executor_in_process(cfg, aset, labels, rows, calls))
    assert _records(tmp_path / "serial") == _records(tmp_path / "par")
    assert p["complete"] and p["n_done"] == p["n_expected"] == s["n_expected"] and p["real"]["S"] == s["real"]["S"]
    assert (p["week_bars"], p["embargo"]) == (s["week_bars"], s["embargo"])


def test_work_list_is_real_first_then_pending_replicates_in_plan_order(world, tmp_path):
    cfg, aset, labels, rows = world
    calls: list = []
    null.run_null(aset, labels, cfg, rows, tmp_path / "o", FP, executor=_executor_in_process(cfg, aset, labels, rows, calls))
    work, info = calls[0]
    plan, _, _ = null.null_plan(cfg, labels.index, rows, FP)
    assert [w["key"] for w in work] == ["real"] + [f"{it['variant']}_{it['rep']:04d}" for it in plan]
    assert info["expected"] == len(plan) and info["done_before"] == 0 and info["deadline"] is None


def test_resume_queues_only_what_is_missing_and_a_complete_run_starts_no_pool(world, tmp_path):
    cfg, aset, labels, rows = world
    calls: list = []
    ex = _executor_in_process(cfg, aset, labels, rows, calls)
    null.run_null(aset, labels, cfg, rows, tmp_path / "o", FP, executor=ex)
    (tmp_path / "o" / "replicates" / "random_0002.json").unlink()
    (tmp_path / "o" / "replicates" / "calendar_0004.json").write_text("{not json", encoding="utf-8")        # debris of a crash counts as missing
    calls.clear()
    r = null.run_null(aset, labels, cfg, rows, tmp_path / "o", FP, executor=ex)
    assert [w["key"] for w in calls[0][0]] == ["random_0002", "calendar_0004"] and r["complete"] and calls[0][1]["done_before"] == 8
    calls.clear()
    assert null.run_null(aset, labels, cfg, rows, tmp_path / "o", FP, executor=ex)["n_computed"] == 0 and not calls


def test_max_replicates_limits_replicates_but_never_the_real_statistic(world, tmp_path):
    cfg, aset, labels, rows = world
    calls: list = []
    r = null.run_null(aset, labels, cfg, rows, tmp_path / "o", FP, max_replicates_this_call=3, executor=_executor_in_process(cfg, aset, labels, rows, calls))
    assert [w["kind"] for w in calls[0][0]] == ["real", "rep", "rep", "rep"] and not r["complete"] and r["n_computed"] == 3


def test_a_changed_fingerprint_recomputes_everything(world, tmp_path):
    cfg, aset, labels, rows = world
    calls: list = []
    ex = _executor_in_process(cfg, aset, labels, rows, calls)
    null.run_null(aset, labels, cfg, rows, tmp_path / "o", FP, executor=ex)
    calls.clear()
    null.run_null(aset, labels, cfg, rows, tmp_path / "o", "otherfp000000000", executor=ex)
    assert len(calls[0][0]) == 1 + 2 * 5                      # real + both variants x 5 replicates (stale files are never reused)


def test_pause_before_dispatch_starts_nothing_and_reports_incomplete(world, tmp_path):
    cfg, aset, labels, rows = world
    out = tmp_path / "run" / "09_null"
    (tmp_path / "run").mkdir(parents=True)
    (tmp_path / "run" / "PAUSE").write_text("x")
    calls: list = []
    r = null.run_null(aset, labels, cfg, rows, out, FP, executor=_executor_in_process(cfg, aset, labels, rows, calls))
    assert not calls and r["paused"] and not r["complete"] and r["real"] is None


def test_null_plan_is_deterministic_and_prefix_stable(world):
    cfg, aset, labels, rows = world
    a, _, _ = null.null_plan(cfg, labels.index, rows, FP)
    b, _, _ = null.null_plan(cfg, labels.index, rows, FP)
    assert a == b
    cfg3 = load_config(overrides={"nulltest": {"replicates": 3}, "seed": 9})
    short, _, _ = null.null_plan(cfg3, labels.index, rows, FP)
    assert [x for x in a if x["variant"] == "random"][:3] == [x for x in short if x["variant"] == "random"]


def test_worker_config_gives_each_worker_its_cap_and_a_cache_inside_it():
    cfg = {"resources": {"max_ram_gb": 40, "mask_cache_bytes": 2_000_000_000}, "deep": {"trees": {"enabled": True, "include_in_null": True}}}
    w = nw.worker_config(cfg, 4.0)
    assert w["resources"]["max_ram_gb"] == 4.0 and w["resources"]["mask_cache_bytes"] == 1_000_000_000 and cfg["resources"]["max_ram_gb"] == 40
    assert nw.worker_config(cfg, 100.0)["resources"]["mask_cache_bytes"] == 2_000_000_000          # a roomy cap never RAISES the configured cache


@pytest.mark.parametrize("deep,expect", [({"trees": {"enabled": True, "include_in_null": True}}, True), ({"trees": {"enabled": True, "include_in_null": False}}, False),
                                         ({"trees": {"enabled": False, "include_in_null": True}}, False), ({}, False)])
def test_feature_table_is_loaded_only_when_the_tree_engine_runs_in_the_null(deep, expect):
    assert nw.needs_feature_table({"deep": deep}) is expect
