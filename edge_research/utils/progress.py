"""One live percent progress bar for a pipeline run (stages + sub-stage work).

The pipeline is a sequence of stages with very different costs (stage 5 screen and stage 9 null dominate), so a plain
"stage 7 of 15" is misleading. This module keeps a WEIGHTED overall percentage and lets the expensive stages report a
sub-stage fraction (screen tiles, null replicates). The bar is redrawn in place on a TTY (``\\r``) and rate-limited to
one line every ``line_every_s`` seconds when the output is a pipe or a log file.

State is process-global: the pipeline runs in one process (the queue starts one child per job). A background thread
reads ``manifest.json`` for the stages that are DONE and redraws every ``tick_s``; stage / sub-stage calls only update
the in-memory state, so a hook costs a few microseconds and never touches the disk.

``configure()`` is optional: with no plan the module assumes every stage runs up to 13. ``percent_from_run()`` computes
the same percentage from the run folder alone (manifest + null_info.json), which is what the queue parent and the
``status`` subcommand use (they cannot see the child's memory).
"""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# The stages in execution order and their share of the total runtime (sum = 100). Stage 5 = the pair screen over every
# atom pair, stage 9 = the null test (replicates x a full re-search), so together they are most of a real run.
STAGE_WEIGHTS: Dict[str, int] = {
    "00_data_qa": 1, "01_features": 8, "02_labels": 3, "03_eda": 2, "04_atoms": 4,
    "05_discovery": 22, "05b_deep": 6, "06_candidates": 6, "07_filters": 8, "08_exits": 2,
    "09_null": 30, "10_validation": 4, "11_backtest": 2, "12_ea": 1, "13_report": 1,
}
STAGE_ORDER: List[str] = list(STAGE_WEIGHTS)

# ``--through N`` -> the last stage that actually runs (the run_stages_0_N orchestrators).
THROUGH_LAST_STAGE = {2: "02_labels", 3: "03_eda", 4: "04_atoms", 5: "05_discovery", 6: "06_candidates",
                      7: "07_filters", 8: "08_exits", 9: "09_null", 10: "10_validation", 11: "11_backtest",
                      12: "12_ea", 13: "13_report"}

BAR_WIDTH = 24
_state_lock = threading.Lock()
_state: Dict[str, Any] = {"plan": list(STAGE_ORDER), "current": None, "sub": None, "detail": "",
                          "run_dir": None, "t0": time.time(), "thread": None, "stop": None,
                          "tick_s": 0.5, "line_every_s": 30.0, "last_line": 0.0, "started": False}


def configure(run_dir: Optional[str | Path] = None, through: Optional[int] = None, tick_s: float = 0.5,
              line_every_s: float = 30.0) -> None:
    """Set the run folder and the stage plan for ``--through`` and start the renderer thread (idempotent)."""
    with _state_lock:
        last = THROUGH_LAST_STAGE.get(int(through), STAGE_ORDER[-1]) if through else STAGE_ORDER[-1]
        _state["plan"] = STAGE_ORDER[: STAGE_ORDER.index(last) + 1]
        _state["run_dir"] = Path(run_dir) if run_dir is not None else None
        _state["tick_s"] = float(tick_s)
        _state["line_every_s"] = float(line_every_s)
        _state["t0"] = time.time()
        if not _state["started"]:
            _state["started"] = True
            _state["stop"] = threading.Event()
            t = threading.Thread(target=_render_loop, args=(_state["stop"],), daemon=True, name="pipeline-progress")
            _state["thread"] = t
            t.start()


def shutdown() -> None:
    """Stop the renderer and terminate the bar line so later output starts on a fresh line."""
    stop = _state.get("stop")
    if stop is not None:
        stop.set()
    th = _state.get("thread")
    if th is not None:
        th.join(timeout=2.0)
    if _state.get("started"):
        _emit(_render_line(force_final=True) + "\n", final=True)
        _state["started"] = False


def stage(name: str) -> None:
    """A stage is starting (call it from the stage checkpoint): everything before it counts as done."""
    with _state_lock:
        _state["current"] = str(name)
        _state["sub"] = None
        _state["detail"] = ""


def sub(fraction: Optional[float], detail: str = "", stage_name: Optional[str] = None) -> None:
    """Sub-stage progress of ``stage_name`` (default: the current stage); ignored when the stage is not current."""
    with _state_lock:
        cur = _state["current"]
        if cur is None or (stage_name is not None and stage_name != cur):
            return
        if fraction is None:
            return
        f = max(0.0, min(1.0, float(fraction)))
        if _state["sub"] is not None and f < _state["sub"] - 1e-9:
            return                                    # a nested call must not move the bar backwards
        _state["sub"] = f
        if detail:
            _state["detail"] = str(detail)


# -------------------------------------------------------------------------------------------------------------- pure math
def percent(done: List[str] | set[str] | Dict[str, Any], current: Optional[str], sub_frac: Optional[float],
            plan: List[str] | None = None) -> float:
    """Weighted overall percentage in [0, 100] of the plan, with ``sub_frac`` of ``current`` counted partially."""
    plan = list(plan or STAGE_ORDER)
    total = sum(STAGE_WEIGHTS.get(s, 1) for s in plan) or 1
    acc = 0.0
    done_set = set(done) if not isinstance(done, dict) else {k for k, v in done.items() if str(v) == "done"}
    for s in plan:
        w = STAGE_WEIGHTS.get(s, 1)
        if s in done_set:
            acc += w
        elif s == current and sub_frac is not None:
            acc += w * max(0.0, min(1.0, float(sub_frac)))
    return 100.0 * acc / total


def bar(pct: float, width: int = BAR_WIDTH) -> str:
    filled = int(round(width * max(0.0, min(100.0, pct)) / 100.0))
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def _fmt_duration(seconds: float) -> str:
    s = max(0, int(seconds))
    h, rem = divmod(s, 3600)
    m, _ = divmod(rem, 60)
    return f"{h}h{m:02d}m" if h else f"{m}m"


def render(pct: float, current: Optional[str], detail: str, elapsed: float, plan: List[str] | None = None) -> str:
    """One line: bar + percent + stage + detail + elapsed + ETA."""
    plan = plan or STAGE_ORDER
    label = "done" if pct >= 99.95 else (current if current else "starting")
    if current and current in plan:
        label = f"stage {current} ({plan.index(current) + 1}/{len(plan)})"
    head = f"{bar(pct)} {pct:5.1f}%  {label}"
    bits = [head]
    if detail:
        bits.append(detail)
    bits.append(f"elapsed {_fmt_duration(elapsed)}")
    if pct > 0.5:
        eta = elapsed * (100.0 - pct) / pct
        bits.append(f"ETA ~{_fmt_duration(eta)}")
    return "  ".join(bits)


# -------------------------------------------------------------------------------------------------------------- renderer
def _manifest_done(run_dir: Optional[Path]) -> Dict[str, str]:
    if run_dir is None:
        return {}
    p = Path(run_dir) / "manifest.json"
    try:
        m = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {str(k): str(v.get("status", "")) for k, v in (m.get("stages") or {}).items()}


def _render_line(force_final: bool = False) -> str:
    done = _manifest_done(_state.get("run_dir"))
    cur = _state.get("current")
    pct = percent(done, cur, _state.get("sub"), _state.get("plan"))
    if force_final and pct >= 99.0:
        pct = 100.0
    return render(pct, cur, _state.get("detail") or "", time.time() - _state["t0"], _state.get("plan"))


_tty = None


def _emit(text: str, final: bool = False) -> None:
    global _tty
    if _tty is None:
        try:
            _tty = bool(sys.stderr.isatty())
        except (AttributeError, ValueError):
            _tty = False
    try:
        if _tty:
            sys.stderr.write("\r" + text.rstrip("\n") + ("\n" if final else ""))
        else:
            sys.stderr.write(text if text.endswith("\n") else text + "\n")
        sys.stderr.flush()
    except (OSError, ValueError):
        pass


def _render_loop(stop: threading.Event) -> None:
    while not stop.wait(float(_state["tick_s"])):
        with _state_lock:
            started = _state["started"]
            cur = _state["current"]
        if not started or cur is None:
            continue
        line = _render_line()
        if _tty:
            _emit(line)
        elif time.time() - _state["last_line"] >= float(_state["line_every_s"]):
            _state["last_line"] = time.time()
            _emit("[progress] " + line)


# -------------------------------------------------------------------------------------------------------------- file-based
def percent_from_run(run_dir: str | Path, through: Optional[int] = None) -> Dict[str, Any]:
    """Percentage computed from the run folder alone (manifest done stages + null replicates on disk)."""
    from edge_research.utils.pause import run_progress
    prog = run_progress(run_dir)
    done = prog["stages_done"]
    last = THROUGH_LAST_STAGE.get(int(through), STAGE_ORDER[-1]) if through else STAGE_ORDER[-1]
    plan = STAGE_ORDER[: STAGE_ORDER.index(last) + 1]
    done_in_plan = {k for k, v in done.items() if v == "done" and k in plan}
    current = next((s for s in plan if s not in done_in_plan), None)
    sub_frac = None
    detail = ""
    if current == "09_null":
        reps, exp = prog.get("null_replicates_done") or 0, prog.get("null_replicates_expected")
        if exp:
            sub_frac = min(1.0, reps / exp)
            detail = f"null replicates {reps}/{exp}"
    pct = percent(done_in_plan, current, sub_frac, plan)
    return {"percent": pct, "current_stage": current, "detail": detail,
            "line": render(pct, current, detail, elapsed=0.0, plan=plan).split("  elapsed")[0]}
