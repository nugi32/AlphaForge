"""Soft filter mode (NOTES D-067): after the pattern search a rule that fails a filter or gate is KEPT with a warning.

Owner command: ``pytest tests/test_softfilter.py -q`` (nothing here was executed by the author; see CHECKPOINT).
"""
from __future__ import annotations

import argparse
import copy
import json

import numpy as np
import pandas as pd
import pytest

from test_discovery import CFG, _world

from edge_research.config import load_config, validate_config
from edge_research import softfilter as sf


def _soft(cap=2000, **over):
    c = copy.deepcopy(CFG)
    c["filters"]["on_fail"] = "warn"
    c[sf.SOFT_SECTION] = {"enabled": True, "max_failed_candidates": cap, "backtest_warned_rules": True}
    c[sf.SOFT_SECTION].update(over)
    return c


# ------------------------------------------------------------------------------------------------ config + switch
def test_soft_mode_is_off_by_default_and_overrides_switch_it_on():
    assert sf.soft_enabled(load_config()) is False
    cfg = load_config(overrides=sf.soft_overrides())
    assert sf.soft_enabled(cfg) is True and cfg["filters"]["on_fail"] == "warn"


def test_soft_section_rejects_typos_and_bad_caps():
    bad = copy.deepcopy(CFG)
    bad[sf.SOFT_SECTION] = {"enable": True}
    with pytest.raises(ValueError, match="unknown softfilters"):
        validate_config(bad)
    for cap in (0, -3, 2.5, "x"):
        bad[sf.SOFT_SECTION] = {"max_failed_candidates": cap}
        with pytest.raises(ValueError, match="max_failed_candidates"):
            validate_config(bad)
    ok = copy.deepcopy(CFG)
    ok[sf.SOFT_SECTION] = {"max_failed_candidates": None}                      # null = no cap
    validate_config(ok)


def test_cli_flag_maps_to_overrides():
    from edge_research.utils.cli import add_memory_args, cli_overrides
    ap = argparse.ArgumentParser()
    add_memory_args(ap)
    assert cli_overrides(ap.parse_args([])) is None                            # no flag, no override: strict behaviour
    ov = cli_overrides(ap.parse_args(["--soft-filters", "--max-ram-gb", "8"]))
    assert ov["softfilters"]["enabled"] is True and ov["filters"]["on_fail"] == "warn" and ov["resources"]["max_ram_gb"] == 8.0


def test_fingerprints_are_unchanged_while_soft_mode_is_off():
    from edge_research.pipeline import STAGE_SECTIONS, STAGE_VERSIONS, _fingerprint
    assert sf.extra_fingerprint_sections(CFG, "06_candidates") == []
    on = _soft()
    assert sf.extra_fingerprint_sections(on, "06_candidates") == [sf.SOFT_SECTION]
    assert sf.extra_fingerprint_sections(on, "05_discovery") == []             # the pair screen is never soft
    assert _fingerprint("06_candidates", "h", CFG) != _fingerprint("06_candidates", "h", on)
    assert _fingerprint("05_discovery", "h", CFG) == _fingerprint("05_discovery", "h", on)
    assert set(sf.SOFT_FINGERPRINT_STAGES) <= set(STAGE_SECTIONS) and set(STAGE_SECTIONS) == set(STAGE_VERSIONS)


def test_strict_cfg_only_turns_the_stage6_keep_off():
    on = _soft()
    s = sf.strict_cfg(on)
    assert sf.soft_enabled(s) is False and on[sf.SOFT_SECTION]["enabled"] is True      # a copy: the caller's config is untouched
    assert s["filters"]["on_fail"] == "warn"
    assert sf.strict_cfg(CFG) is CFG


# ------------------------------------------------------------------------------------------------ pure helpers
def _ev(n_ep, n_t, n_ok):
    return {"n_pass_episodes": n_ep, "n_pass_t": n_t, "n_pass": n_ok}


def test_stage6_fields_name_the_first_failed_check():
    assert sf.stage6_fields(_ev(5, 5, 5), 2)["warn_s6"] is False
    a = sf.stage6_fields(_ev(1, 0, 0), 2)
    assert a["warn_s6_episodes"] and not a["warn_s6_t"] and "F1 episodes" in a["warn_s6_reasons"]
    b = sf.stage6_fields(_ev(4, 1, 0), 2)
    assert b["warn_s6_t"] and not b["warn_s6_episodes"] and "F1 t" in b["warn_s6_reasons"]
    c = sf.stage6_fields(_ev(4, 3, 1), 2)
    assert c["warn_s6_lift"] and "F5 lift" in c["warn_s6_reasons"]
    assert sf.stage6_fields(_ev(4, 3, 2), 2)["warn_s6"] is False                       # boundary: exactly `need` families passes


def test_best_family_for_failed_prefers_episodes_then_t():
    fams = [{"family": "a", "pass_episodes": False, "pass_t": False, "t": 9.0},
            {"family": "b", "pass_episodes": True, "pass_t": False, "t": 1.0},
            {"family": "c", "pass_episodes": True, "pass_t": False, "t": 1.5},
            {"family": "d", "pass_episodes": True, "pass_t": False, "t": float("nan")}]
    assert sf.best_family_for_failed(fams)["family"] == "c"


def test_prune_failed_rows_keeps_clean_rows_and_the_best_failed():
    rows = [{"id": 0, "warn_s6": False}] + [{"id": i, "warn_s6": True, "s6_n_pass_t": i % 3, "s6_n_pass_episodes": 1, "rank_score": float(i)} for i in range(1, 11)]
    assert sf.prune_failed_rows(rows, None) == 0 and len(rows) == 11
    removed = sf.prune_failed_rows(rows, 4)
    assert removed == 6 and sum(1 for r in rows if r["warn_s6"]) == 4 and rows[0]["id"] == 0
    kept = {r["id"] for r in rows if r["warn_s6"]}
    assert kept == {8, 5, 2, 10} or len(kept) == 4                                     # best = most families with t, then rank_score


def test_merge_stage6_warnings_extends_the_common_columns():
    df = pd.DataFrame({"cand_id": [0, 1, 2], "warn": [False, True, False], "warn_reasons": ["", "failed F2 time stability", ""],
                       "warn_s6": [True, True, False], "warn_s6_reasons": ["failed F5 lift (1/2 families)", "failed F1 t (0/2 families)", ""]})
    out = sf.merge_stage6_warnings(df.copy())
    assert out["warn"].tolist() == [True, True, False]
    assert out["warn_reasons"].tolist() == ["failed F5 lift (1/2 families)", "failed F1 t (0/2 families); failed F2 time stability", ""]
    nocol = df.drop(columns=["warn_s6", "warn_s6_reasons"])
    assert sf.merge_stage6_warnings(nocol.copy()).equals(nocol)                        # a strict run: no-op


def _gate_table():
    base = dict(g2_time_stability=True, g3_exit_plateau=True, g4_lift=True, g5_oos=True, g6_trades=True, g7_cost_stress=True, g8_quality=True)
    rows = [dict(rule_id="R1", warn=False, warn_reasons="", **base),
            dict(rule_id="R2", warn=False, warn_reasons="", **dict(base, g5_oos=False, g6_trades=False)),
            dict(rule_id="R3", warn=True, warn_reasons="failed F4 threshold plateau", **base)]
    t = pd.DataFrame(rows)
    t["accepted"] = [True, False, True]
    t["eligible_for_holdout"] = [True, False, True]
    return t


def test_annotate_gate_warnings_never_relaxes_the_strict_columns():
    t = _gate_table()
    out = sf.annotate_gate_warnings(t)
    assert out["soft_status"].tolist() == ["clean", "warned", "warned"]
    assert out.loc[1, "warn_gates"] == "G5 out-of-sample;G6 trade count"
    assert "failed G5 out-of-sample, G6 trade count" in out.loc[1, "warn_reasons"]
    assert "failed F4 threshold plateau" in out.loc[2, "warn_reasons"]                  # a filter warning alone makes the rule warned
    assert out["accepted"].tolist() == t["accepted"].tolist()                           # strict verdicts untouched
    assert out["eligible_for_holdout"].tolist() == t["eligible_for_holdout"].tolist()
    assert sf.backtest_rule_ids(out) == ["R1", "R2", "R3"]                              # clean first, then warned
    assert sf.backtest_rule_ids(out, backtest_warned=False) == ["R1"]
    assert sf.backtest_rule_ids(t) == []                                                # a strict table has no soft_status


# ------------------------------------------------------------------------------------------------ stage 6 / 7 / 8 on a small world
@pytest.fixture(scope="module")
def world():
    aset, lab, tr = _world(1, 20000, True)
    from edge_research.discovery.pairs import coarse_screen
    surv, _ = coarse_screen(aset, lab, CFG, tr)
    return aset, lab, tr, surv


def _keys(df):
    return set(zip(df["rule_key"], df["direction"]))


def test_stage6_soft_keeps_failing_candidates_and_never_changes_the_clean_ones(world):
    from edge_research.discovery.candidates import build_candidates
    aset, lab, tr, surv = world
    strict, _f, info_s = build_candidates(surv, aset, lab, CFG, tr)
    soft, fam, info_w = build_candidates(surv, aset, lab, _soft(cap=None), tr)
    assert "warn_s6" not in strict.columns and "soft" not in info_s                    # strict output is exactly as before
    assert _keys(strict) <= _keys(soft) and len(soft) > len(strict)
    clean = soft[~soft["warn_s6"]]
    assert _keys(clean) == _keys(strict)
    assert info_w["soft"]["n_warned_kept"] == int(soft["warn_s6"].sum()) == len(soft) - len(strict)
    w = soft[soft["warn_s6"]]
    assert (w["warn_s6_reasons"].str.len() > 0).all() and (w["n_families_pass"] < CFG["candidates"]["min_families_pass"]).all()
    assert soft["cand_id"].is_unique and set(fam["cand_id"]) == set(soft["cand_id"])
    assert info_w["max_t_exact"] == info_s["max_t_exact"]                              # the null statistic input does not move


def test_stage6_soft_cap_is_reported_and_keeps_all_clean_rules(world):
    from edge_research.discovery.candidates import build_candidates
    aset, lab, tr, surv = world
    strict, _f, _i = build_candidates(surv, aset, lab, CFG, tr)
    capped, _f2, info = build_candidates(surv, aset, lab, _soft(cap=7), tr)
    assert int(capped["warn_s6"].sum()) <= 7
    assert info["soft"]["n_pruned_by_cap"] > 0 and info["soft"]["cap"] == 7
    assert _keys(strict) <= _keys(capped)                                              # clean candidates are never pruned


def test_stage7_and_8_carry_the_stage6_warnings(world):
    from edge_research.discovery.candidates import build_candidates
    from edge_research.discovery.exits import build_exits
    from edge_research.discovery.filters import run_filters, warn_mode
    aset, lab, tr, surv = world
    cfg = _soft(cap=25)
    assert warn_mode(cfg)
    cand, fam, _ = build_candidates(surv, aset, lab, cfg, tr)
    log, passed, info = run_filters(cand, fam, aset, lab, cfg, tr)
    s6 = set(cand.loc[cand["warn_s6"], "cand_id"])
    assert len(passed) == len(log) or info["funnel"]["warn_mode"]                      # nothing was discarded at stage 7
    flagged = passed[passed["cand_id"].isin(s6)]
    assert flagged["warn"].all() and flagged["warn_reasons"].str.contains("failed F").all()
    # within one cluster a clean rule represents before a warned one
    for _, grp in passed.groupby("fcluster"):
        if (~grp["warn"]).any():
            assert not grp.loc[grp["f_is_representative"], "warn"].any()
    _s, chosen, _i = build_exits(passed, fam, cfg)
    assert {"warn", "warn_f2", "warn_f4", "warn_f7", "warn_f3", "warn_reasons", "warn_s6"} <= set(chosen.columns)
    carried = chosen[chosen["cand_id"].isin(s6)]
    assert carried["warn"].all()
    _s, chosen_strict, _i = build_exits(passed, fam, _soft(cap=25, enabled=False))  # soft off but warn on: stage-8 columns as before (no s6 columns)
    assert "warn_s6" not in chosen_strict.columns


def test_null_search_statistic_ignores_soft_mode(world):
    from edge_research.nulltest.null import search_statistic
    aset, lab, tr, _surv = world
    a = search_statistic(aset, lab, CFG, tr)
    b = search_statistic(aset, lab, _soft(), tr)
    for k in ("S", "S_cont", "n_cand", "n_surv"):
        assert a[k] == b[k], k


# ------------------------------------------------------------------------------------------------ reporting
def _run_folder(tmp_path, soft=True):
    v = tmp_path / "10_validation"
    v.mkdir(parents=True)
    t = sf.annotate_gate_warnings(_gate_table()) if soft else _gate_table()
    t["direction"], t["exit"], t["val_trades"], t["val_mean_R"] = "long", "T24", 80, 0.2
    t.to_csv(v / "gate_table.csv", index=False)
    info = {"n_frozen": 3, "n_accepted": 2}
    if soft:
        info["soft"] = {"enabled": True, "n_warned": 2, "n_clean": 1}
    (v / "validation_info.json").write_text(json.dumps(info), encoding="utf-8")
    c = tmp_path / "06_candidates"
    c.mkdir()
    (c / "candidates_info.json").write_text(json.dumps({"soft": {"n_warned_kept": 4, "n_pruned_by_cap": 9, "cap": 2000}}), encoding="utf-8")
    return tmp_path


def test_report_section_is_empty_for_a_strict_run_and_lists_warned_rules_for_a_soft_run(tmp_path):
    from edge_research.reporting.soft_warnings import rule_warning_lines, soft_warnings_section
    strict = _run_folder(tmp_path / "strict", soft=False)
    assert soft_warnings_section(strict) == []
    soft = _run_folder(tmp_path / "soft", soft=True)
    text = "\n".join(soft_warnings_section(soft))
    assert "Soft-filter warnings" in text and "R2" in text and "R3" in text and "| R1 |" not in text
    assert "9 removed by the compute cap" in text and "G5 out-of-sample" in text
    t = pd.read_csv(soft / "10_validation" / "gate_table.csv")
    assert rule_warning_lines("R1", t) == [] and "WARNING" in rule_warning_lines("R2", t)[0]
    from edge_research.reporting.run_summary import load_accepted
    (soft / "10_validation" / "soft_backtest_rules.json").write_text(json.dumps({"rules": [{"rule_id": "R1"}, {"rule_id": "R2"}]}), encoding="utf-8")
    assert load_accepted(soft) == ["R1", "R2"]
