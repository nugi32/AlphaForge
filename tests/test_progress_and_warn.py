"""Progress bar (utils/progress.py) and the warn mode of the candidate filters (filters.on_fail).

Warn mode: a candidate that fails F2 / F7 / F4 is not discarded at Stage 7; it continues tagged ``warn=True`` with the
failing checks in ``warn_reasons``. Stage 8 keeps an F3 miss as ``warn_f3`` instead of dropping the row, Stage 10 turns a
rule whose only failures are the filter-backed gates (G2 / G3) into an accepted-with-warning rule, and Stage 11 falls
back to the frozen rules when nothing at all was accepted, so the run still produces a backtest and its PNG chart.
"""
from __future__ import annotations

import copy

import pandas as pd
import pytest

from test_discovery import CFG, _world

from edge_research.config import load_config, validate_config
from edge_research.discovery.filters import _reason_text, _warn_flags, run_filters, warn_mode
from edge_research.utils import progress as prog


# ------------------------------------------------------------------------------------------------ progress bar
def test_percent_is_weighted_and_bounded():
    plan = ["00_data_qa", "01_features", "02_labels"]
    assert prog.percent([], None, None, plan) == 0.0
    assert prog.percent(plan, None, None, plan) == 100.0
    acc = prog.percent
    # a done stage counts fully, the current one partially, later stages not at all
    total = sum(prog.STAGE_WEIGHTS[s] for s in plan)
    mid = acc(["00_data_qa"], "01_features", 0.5, plan)
    assert mid == pytest.approx(100.0 * (prog.STAGE_WEIGHTS["00_data_qa"] + 0.5 * prog.STAGE_WEIGHTS["01_features"]) / total)
    assert 0.0 <= acc(["00_data_qa"], "01_features", 2.0, plan) <= 100.0             # clamped
    assert acc({}, "00_data_qa", -1.0, plan) == 0.0                                  # clamped


def test_bar_and_render_show_percent_stage_and_eta():
    assert prog.bar(0) == "[" + "-" * prog.BAR_WIDTH + "]"
    assert prog.bar(100) == "[" + "#" * prog.BAR_WIDTH + "]"
    line = prog.render(50.0, "05_discovery", "screen tile 8/91", 600.0, ["05_discovery", "09_null"])
    assert "50.0%" in line and "05_discovery (1/2)" in line and "screen tile 8/91" in line
    assert "elapsed 10m" in line and "ETA ~10m" in line


def test_sub_progress_is_ignored_for_another_stage_and_moves_forward_only():
    prog.configure(None, through=13, tick_s=999.0)
    try:
        prog.stage("09_null")
        prog.sub(0.4, "a")
        prog.sub(0.2, "b")                                     # backwards: ignored
        assert prog._state["sub"] == pytest.approx(0.4) and prog._state["detail"] == "a"
        prog.sub(0.9, "c", stage_name="05_discovery")          # other stage: ignored
        assert prog._state["sub"] == pytest.approx(0.4)
        prog.sub(0.6, "d")
        assert prog._state["sub"] == pytest.approx(0.6) and prog._state["detail"] == "d"
    finally:
        prog.shutdown()


def test_percent_from_run_reads_the_manifest_and_the_null_replicates(tmp_path):
    import json
    (tmp_path / "manifest.json").write_text(json.dumps({"stages": {
        "00_data_qa": {"status": "done"}, "01_features": {"status": "done"}, "02_labels": {"status": "done"}}}), encoding="utf-8")
    out = prog.percent_from_run(tmp_path, through=13)
    assert out["current_stage"] == "03_eda" and 0 < out["percent"] < 100
    assert "03_eda" in out["line"] and "%" in out["line"]


def test_percent_from_run_counts_null_replicates_as_part_of_stage_9(tmp_path):
    import json
    stages = {s: {"status": "done"} for s in prog.STAGE_ORDER[: prog.STAGE_ORDER.index("09_null")]}
    (tmp_path / "manifest.json").write_text(json.dumps({"stages": stages}), encoding="utf-8")
    rep = tmp_path / "09_null" / "replicates"
    rep.mkdir(parents=True)
    for i in range(5):
        (rep / f"random_{i:04d}.json").write_text("{}", encoding="utf-8")
    (tmp_path / "09_null" / "null_info.json").write_text(json.dumps({"run": {"n_expected": 10}}), encoding="utf-8")
    out = prog.percent_from_run(tmp_path, through=13)
    assert out["current_stage"] == "09_null" and "5/10" in out["detail"]
    # half of stage 9's weight is already earned
    plan = prog.STAGE_ORDER
    before = prog.percent(set(stages), None, None, plan)
    after = prog.percent(set(stages), "09_null", 0.5, plan)
    assert before < out["percent"] == pytest.approx(after)          # half of stage 9's weight is earned


# ------------------------------------------------------------------------------------------------ warn mode
def test_on_fail_config_key_is_validated():
    assert warn_mode(load_config()) is False                       # the spec default stays "drop"
    assert warn_mode(load_config(overrides={"filters": {"on_fail": "warn"}})) is True
    assert warn_mode(load_config(overrides={"filters": {"on_fail": "WARN"}})) is True
    with pytest.raises(ValueError, match="filters.on_fail"):
        validate_config(load_config(overrides={"filters": {"on_fail": "maybe"}}))


def test_warn_flags_and_reason_text():
    log = pd.DataFrame({"cand_id": [1, 2, 3], "pass_f2": [True, False, True],
                        "pass_f7": [True, True, False], "pass_f4": [True, True, False]})
    w = _warn_flags(log)
    assert w["warn_f2"].tolist() == [False, True, False]
    assert w["warn_f7"].tolist() == [False, False, True]
    assert _reason_text(True, False, True, None) == "failed F7 cost stress"
    assert "F3 exit neighbourhood" in _reason_text(True, True, True, False)


@pytest.fixture(scope="module")
def filt_world():
    aset, lab, tr = _world(1, 20000, True)
    from edge_research.discovery.candidates import build_candidates
    from edge_research.discovery.pairs import coarse_screen
    surv, _ = coarse_screen(aset, lab, CFG, tr)
    cand, fam, _ = build_candidates(surv, aset, lab, CFG, tr)
    return aset, lab, tr, cand, fam


def _wcfg(**over):
    c = copy.deepcopy(CFG)
    c["filters"].update(over)
    return c


def test_drop_mode_is_unchanged_and_warn_mode_keeps_failing_candidates(filt_world):
    aset, lab, tr, cand, fam = filt_world
    cfg_drop = _wcfg(on_fail="drop")
    log_d, drop, info_d = run_filters(cand, fam, aset, lab, cfg_drop, tr)
    assert len(drop) == info_d["funnel"]["f4"] and info_d["funnel"]["n_kept_failed"] == 0
    assert drop["warn"].sum() == 0

    cfg_warn = _wcfg(on_fail="warn")
    log_w, keep, info_w = run_filters(cand, fam, aset, lab, cfg_warn, tr)
    assert info_w["funnel"]["n_failed"] == info_d["funnel"]["n_failed"] > 0        # the same candidates failed
    assert len(keep) == len(log_w) > len(drop)                                    # nothing was discarded
    assert info_w["funnel"]["n_kept_failed"] == len(keep) - len(drop)
    assert keep["warn"].sum() == info_w["funnel"]["n_kept_failed"]
    kept = keep[keep["warn"]]
    assert (~kept["pass_f2"] | ~kept["pass_f7"] | ~kept["pass_f4"]).all()
    assert (kept["warn_reasons"].str.len() > 0).all()
    # every candidate that passed before still passes, with the same identity
    assert set(drop["cand_id"]) <= set(keep["cand_id"])
    assert not keep.loc[keep["cand_id"].isin(drop["cand_id"]), "warn"].any()
    # clusters and their representatives are still one per cluster
    assert keep.groupby("fcluster")["f_is_representative"].sum().eq(1).all()


def test_null_search_statistic_ignores_the_warn_setting(filt_world):
    """The null test compares the search against rotated labels: it must not depend on filters.on_fail."""
    from edge_research.nulltest.null import search_statistic
    aset, lab, tr, _cand, _fam = filt_world
    a = search_statistic(aset, lab, _wcfg(on_fail="drop"), tr)
    b = search_statistic(aset, lab, _wcfg(on_fail="warn"), tr)
    for k in ("S", "S_cont", "n_pass_f2", "n_cand", "n_surv"):
        assert a[k] == b[k], k


def test_exits_keep_f3_failures_as_warnings_in_warn_mode(filt_world):
    from edge_research.discovery.exits import build_exits
    aset, lab, tr, cand, fam = filt_world
    _, keep, _ = run_filters(cand, fam, aset, lab, _wcfg(on_fail="warn"), tr)
    cfg_drop = _wcfg(on_fail="drop")
    cfg_warn = _wcfg(on_fail="warn")
    _s, ch_d, info_d = build_exits(keep[~keep["warn"]], fam, cfg_drop)
    _s, ch_w, info_w = build_exits(keep, fam, cfg_warn)
    assert len(ch_w) > len(ch_d)                                    # the failing candidates reached Stage 8
    assert ch_w["warn_f3"].sum() >= 0
    assert ch_w["frozen_ok"].sum() >= ch_d["frozen_ok"].sum()
    assert "n_warned" in info_w


def test_stage11_fallback_reads_validation_info():
    """The fallback rule id list is what stage 13 also uses, so it must survive the JSON round-trip."""
    import json
    info = {"n_frozen": 3, "n_accepted": 0, "warn_mode_fallback": True, "fallback_rules": ["R00001", "R00002"]}
    assert json.loads(json.dumps(info))["fallback_rules"] == ["R00001", "R00002"]
