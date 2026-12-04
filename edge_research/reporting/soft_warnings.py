"""Soft filter mode (NOTES D-067): the warning summary of a run, as a pure view over the stage outputs (computes nothing new).

``soft_warnings_section`` returns the lines of a RUN_SUMMARY section; it returns an empty list for a run that did not use ``--soft-filters``,
so a strict run's summary is unchanged. ``rule_warning_lines`` returns the warning lines of one rule page (empty for a clean rule).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _clean(x: Any) -> str:
    return "" if x is None or (isinstance(x, float) and x != x) else str(x).replace("|", "/")


def is_soft_run(run: Path) -> bool:
    info = _read_json(Path(run) / "10_validation" / "validation_info.json") or {}
    return bool(info.get("soft"))


def soft_warnings_section(run: Path, max_rows: int = 50) -> List[str]:
    """Section ``5b. Soft-filter warnings``: counts per stage and the table of warned rules. Empty list when the run was strict."""
    run = Path(run)
    if not is_soft_run(run):
        return []
    L = ["## 5b. Soft-filter warnings (stages 6-10)", "",
         "- Soft mode keeps a rule that fails a filter or gate and tags it with a warning. A warned rule is NOT a clean pass: read the reasons below before trusting it.",
         "- The strict `accepted` and holdout-eligibility columns of the gate table are unchanged; a warned rule never opens the holdout."]
    c6 = (_read_json(run / "06_candidates" / "candidates_info.json") or {}).get("soft") or {}
    if c6:
        L += [f"- Stage 6 (F1 / F5): {c6.get('n_warned_kept', 0)} warned candidate(s) kept; {c6.get('n_pruned_by_cap', 0)} removed by the compute cap "
              f"`softfilters.max_failed_candidates` = {c6.get('cap')} (the cap is the only silent-looking removal: raise it or set it to null to keep all)."]
    f7 = ((_read_json(run / "07_filters" / "filters_info.json") or {}).get("funnel")) or {}
    if f7:
        L += [f"- Stage 7 (F2 / F7 / F4): {f7.get('n_failed', 0)} candidate(s) failed a filter and continued with a warning."]
    f8 = _read_json(run / "08_exits" / "exits_info.json") or {}
    if f8:
        L += [f"- Stage 8 (F3): {f8.get('n_warned', 0)} candidate(s) carry a warning after exit selection."]
    v10 = (_read_json(run / "10_validation" / "validation_info.json") or {}).get("soft") or {}
    L += [f"- Stage 10 (G2-G8): {v10.get('n_clean', 0)} clean rule(s), {v10.get('n_warned', 0)} warned rule(s)."]
    table = None
    p = run / "10_validation" / "gate_table.csv"
    if p.exists():
        try:
            table = pd.read_csv(p)
        except pd.errors.EmptyDataError:
            table = None
    if table is None or table.empty or "soft_status" not in table.columns:
        return L
    warned = table[table["soft_status"] == "warned"]
    if warned.empty:
        return L + ["", "No frozen rule carries a warning."]
    L += ["", f"Warned rules ({len(warned)}; first {min(len(warned), max_rows)} shown, full list in `10_validation/gate_table.csv`, columns `soft_status`, `warn_gates`, `warn_reasons`):", "",
          "| rule | dir | exit | val trades | val mean R | failed gates | warning reasons |", "|---|---|---|---|---|---|---|"]
    for _, r in warned.head(max_rows).iterrows():
        L.append(f"| {r['rule_id']} | {_clean(r.get('direction'))} | {_clean(r.get('exit'))} | {_clean(r.get('val_trades'))} | "
                 f"{_clean(round(float(r['val_mean_R']), 3)) if 'val_mean_R' in r and r['val_mean_R'] == r['val_mean_R'] else ''} | "
                 f"{_clean(r.get('warn_gates'))} | {_clean(r.get('warn_reasons'))} |")
    return L


def rule_warning_lines(rule_id: str, table: pd.DataFrame) -> List[str]:
    """Warning lines for one rule page; empty for a clean rule or a strict run."""
    if table is None or table.empty or "soft_status" not in table.columns:
        return []
    rows = table[table["rule_id"] == rule_id]
    if rows.empty or str(rows.iloc[0]["soft_status"]) != "warned":
        return []
    r = rows.iloc[0]
    return ["> **WARNING (soft filter mode): this rule did not pass every filter / gate and is reported anyway.**",
            f"> Failed gates: {_clean(r.get('warn_gates')) or 'none (a filter warning only)'}.",
            f"> Reasons: {_clean(r.get('warn_reasons')) or 'n/a'}.", ""]
