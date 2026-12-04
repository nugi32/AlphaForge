"""Soft filter mode (NOTES D-067): after the pattern search, a rule that fails a filter or a gate is KEPT and tagged with a warning.

Scope (everything AFTER the pair screen of stage 5, i.e. once the label table with the exit families exists):

* stage 6 candidate gates (F1 episodes / t, F5 lift): a failing rule stays a candidate with ``warn_s6`` + reasons;
* stage 7 filters F2 / F4 / F7 and stage 8 F3: already soft through ``filters.on_fail: warn``; soft mode switches that on as well;
* stage 10 gates G2-G8: a rule that fails a gate is still backtested (stage 11) and reported, tagged ``soft_status = warned``.
  The strict ``accepted`` / ``eligible_for_holdout`` columns are NEVER relaxed, so a warned rule can never open the holdout.

Switch: the launcher flag ``--soft-filters`` (see ``utils/cli.py``), which sets ``softfilters.enabled: true`` and ``filters.on_fail: warn``.
With the switch OFF nothing in the pipeline changes and no fingerprint changes (``extra_fingerprint_sections`` returns nothing).

This module holds only pure helpers; the pipeline hooks are one-line guarded calls into it.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

SOFT_SECTION = "softfilters"
SOFT_KEYS = {"enabled", "max_failed_candidates", "backtest_warned_rules"}
SOFT_DEFAULTS: Dict[str, Any] = {"enabled": False, "max_failed_candidates": 2000, "backtest_warned_rules": True}

# stages whose fingerprint must change when the soft switch changes (stage 7 / 8 / 9 already see ``filters.on_fail``)
SOFT_FINGERPRINT_STAGES = ("06_candidates", "07_filters", "08_exits", "09_null", "10_validation", "11_backtest", "13_report")

WARN_FLAG_COLS = ["warn", "warn_f2", "warn_f7", "warn_f4", "warn_f3", "warn_reasons"]
S6_COLS = ["warn_s6", "warn_s6_episodes", "warn_s6_t", "warn_s6_lift", "warn_s6_reasons", "s6_n_pass_episodes", "s6_n_pass_t"]
GATE_NAMES = {"g2_time_stability": "G2 time stability", "g3_exit_plateau": "G3 exit plateau", "g4_lift": "G4 lift over parents",
              "g5_oos": "G5 out-of-sample", "g6_trades": "G6 trade count", "g7_cost_stress": "G7 cost stress", "g8_quality": "G8 quality"}
SOFT_RULES_FILE = "soft_backtest_rules.json"       # stage 10 output: clean accepted rules first, then the warned ones
WARNED_RULES_FILE = "warned_rules.json"


# ------------------------------------------------------------------------------------------------------------------ config
def soft_settings(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """The ``softfilters:`` section merged over the defaults. An unknown key is an error (typos)."""
    sec = dict(cfg.get(SOFT_SECTION) or {})
    unknown = sorted(set(sec) - SOFT_KEYS)
    if unknown:
        raise ValueError(f"unknown softfilters settings: {unknown} (allowed: {sorted(SOFT_KEYS)})")
    out = dict(SOFT_DEFAULTS)
    out.update(sec)
    return out


def soft_enabled(cfg: Dict[str, Any]) -> bool:
    return bool(soft_settings(cfg)["enabled"])


def validate_soft_section(cfg: Dict[str, Any]) -> None:
    s = soft_settings(cfg)
    cap = s["max_failed_candidates"]
    if cap is not None and (not isinstance(cap, (int, np.integer)) or isinstance(cap, bool) or int(cap) < 1):
        raise ValueError(f"softfilters.max_failed_candidates must be a positive integer or null (no cap), got {cap!r}")
    if not isinstance(s["enabled"], bool) or not isinstance(s["backtest_warned_rules"], bool):
        raise ValueError("softfilters.enabled and softfilters.backtest_warned_rules must be true or false")


def soft_overrides() -> Dict[str, Any]:
    """Config overrides implied by the launcher flag ``--soft-filters``."""
    return {"filters": {"on_fail": "warn"}, SOFT_SECTION: {"enabled": True}}


def strict_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """A copy of ``cfg`` with the stage-6 soft keep switched off (used by the null test, whose search statistic must stay cheap and unchanged)."""
    if not soft_enabled(cfg):
        return cfg
    out = copy.deepcopy(cfg)
    out[SOFT_SECTION] = dict(out.get(SOFT_SECTION) or {}, enabled=False)
    return out


def extra_fingerprint_sections(cfg: Dict[str, Any], stage: str) -> List[str]:
    """Config sections to append to a stage fingerprint. Empty while soft mode is OFF, so existing runs keep every fingerprint."""
    return [SOFT_SECTION] if (stage in SOFT_FINGERPRINT_STAGES and soft_enabled(cfg)) else []


# ------------------------------------------------------------------------------------------------------------------ stage 6
def stage6_fields(ev: Dict[str, Any], need: int) -> Dict[str, Any]:
    """Warning fields of one candidate from the ``evaluate_rule`` result: which stage-6 check failed and by how much."""
    n_ep, n_t, n_ok = int(ev["n_pass_episodes"]), int(ev["n_pass_t"]), int(ev["n_pass"])
    f_ep, f_t, f_lift = n_ep < need, (n_ep >= need and n_t < need), (n_t >= need and n_ok < need)
    reasons: List[str] = []
    if f_ep:
        reasons.append(f"failed F1 episodes ({n_ep}/{need} families)")
    if f_t:
        reasons.append(f"failed F1 t ({n_t}/{need} families)")
    if f_lift:
        reasons.append(f"failed F5 lift ({n_ok}/{need} families)")
    failed = bool(f_ep or f_t or f_lift)
    return {"warn_s6": failed, "warn_s6_episodes": bool(f_ep), "warn_s6_t": bool(f_t), "warn_s6_lift": bool(f_lift),
            "warn_s6_reasons": "; ".join(reasons), "s6_n_pass_episodes": n_ep, "s6_n_pass_t": n_t}


def best_family_for_failed(families: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Representative family of a rule that passed no family: prefer families with enough episodes, then the highest finite t."""
    def key(x: Dict[str, Any]):
        t = x.get("t", float("nan"))
        return (bool(x.get("pass_episodes")), bool(x.get("pass_t")), float(t) if t == t and np.isfinite(t) else -np.inf)
    return max(families, key=key)


def prune_failed_rows(rows: List[Dict[str, Any]], max_failed: Optional[int]) -> int:
    """In place: keep at most ``max_failed`` rows with ``warn_s6`` (best first: more families passing, then rank_score). Returns the number removed.

    The cap exists for compute only (a loose survivor list can hold 100k rules); the number removed is reported, never hidden."""
    if max_failed is None:
        return 0
    failed = [i for i, r in enumerate(rows) if r.get("warn_s6")]
    if len(failed) <= int(max_failed):
        return 0
    order = sorted(failed, key=lambda i: (rows[i].get("s6_n_pass_t", 0), rows[i].get("s6_n_pass_episodes", 0), rows[i].get("rank_score", -np.inf)), reverse=True)
    drop = set(order[int(max_failed):])
    rows[:] = [r for i, r in enumerate(rows) if i not in drop]
    return len(drop)


def merge_stage6_warnings(passed: pd.DataFrame) -> pd.DataFrame:
    """Fold the stage-6 flags into the common ``warn`` / ``warn_reasons`` columns (called by stage 7 in soft mode)."""
    if "warn_s6" not in passed.columns or passed.empty:
        return passed
    s6 = passed["warn_s6"].eq(True)
    passed["warn"] = passed["warn"].eq(True) | s6
    prev = passed["warn_reasons"].fillna("").astype(str) if "warn_reasons" in passed.columns else pd.Series("", index=passed.index)
    s6_txt = passed["warn_s6_reasons"].fillna("").astype(str)
    passed["warn_reasons"] = [("; ".join(x for x in (a, b) if x)) for a, b in zip(s6_txt, prev)]
    return passed


# ------------------------------------------------------------------------------------------------------------------ stage 10
def annotate_gate_warnings(table: pd.DataFrame) -> pd.DataFrame:
    """Adds ``warn_gates`` (failed G2-G8, from the RAW gate columns), ``soft_status`` (clean | warned) and extends ``warn_reasons``.

    Pure view over the gate table: ``accepted`` and ``eligible_for_holdout`` are not touched."""
    if table is None or table.empty:
        return table
    out = table.copy()
    cols = [c for c in GATE_NAMES if c in out.columns]
    failed = [[GATE_NAMES[c] for c in cols if not bool(row[c])] for _, row in out[cols].iterrows()] if cols else [[] for _ in range(len(out))]
    out["warn_gates"] = [";".join(f) for f in failed]
    prior = out["warn_reasons"].fillna("").astype(str) if "warn_reasons" in out.columns else pd.Series("", index=out.index)
    prior_flag = out["warn"].eq(True) if "warn" in out.columns else pd.Series(False, index=out.index)
    out["warn_reasons"] = [("; ".join(x for x in (p, ("failed " + ", ".join(f)) if f else "") if x)) for p, f in zip(prior, failed)]
    warned = pd.Series([bool(f) for f in failed], index=out.index) | prior_flag
    out["soft_status"] = np.where(warned, "warned", "clean")
    return out


def backtest_rule_ids(table: pd.DataFrame, backtest_warned: bool = True) -> List[str]:
    """Rule ids stage 11 backtests in soft mode: the clean ones first (gate-table order), then the warned ones."""
    if table is None or table.empty or "soft_status" not in table.columns:
        return []
    clean = table.loc[table["soft_status"] == "clean", "rule_id"].astype(str).tolist()
    warned = table.loc[table["soft_status"] == "warned", "rule_id"].astype(str).tolist() if backtest_warned else []
    return clean + warned
