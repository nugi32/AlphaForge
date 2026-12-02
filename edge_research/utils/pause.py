"""Cooperative pause for long runs: a sentinel file checked at safe checkpoints.

A long pipeline run (hours, mostly the null test) can be paused without losing
finished work: everything a stage produces is written to disk as it goes (the
per-stage manifest, one JSON file per null replicate), so a paused run resumes
where it stopped when the same command is re-run. Two mechanisms, both of them
safe on Linux / macOS and Windows (no signals needed):

* a **pause sentinel**: create the file (default ``<run_dir>/PAUSE``) while the
  run is active — the run stops at the next safe checkpoint: the end of the
  current stage, and between two null replicates. The queue stops before
  starting the next job.
* ``KeyboardInterrupt`` (Ctrl+C): the CLI catches it and reports it as a
  pause, so the in-flight work is abandoned but everything already on disk
  stays and a resume picks it up.

Where the run stopped is recorded in ``<run_dir>/pause_state.json`` (the stage
that was about to run, the replicate counts reached, a timestamp) — that is
what the ``status`` subcommands and ``--resume`` print.

Pausing is different from ``nulltest.max_seconds`` (a time budget per call,
config-only): the sentinel works on any run, live, from outside the process.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Optional, Union

PAUSE_FILE_NAME = "PAUSE"
STATE_FILE_NAME = "pause_state.json"

# Null replicates of a run: one JSON file per replicate in <run>/09_null/replicates
REPLICATES_DIR = Path("09_null") / "replicates"


class PauseRequested(RuntimeError):
    """Raised at a checkpoint when the pause sentinel exists (or Ctrl+C was caught upstream)."""

    def __init__(self, stage: str, pause_file: Union[str, Path], *args: Any) -> None:
        super().__init__(f"pause requested via {pause_file} before stage {stage}; resume by re-running the same command")
        self.stage = stage
        self.pause_file = str(pause_file)


def pause_file_for(run_dir: Union[str, Path], cfg: Optional[Dict[str, Any]] = None) -> Path:
    """The sentinel path: ``resources.pause_file`` from the config when set, else ``<run_dir>/PAUSE``."""
    p = ((cfg or {}).get("resources", {}) or {}).get("pause_file")
    return Path(p) if p else Path(run_dir) / PAUSE_FILE_NAME


def pause_requested(run_dir: Union[str, Path], cfg: Optional[Dict[str, Any]] = None) -> bool:
    """True when the sentinel exists: the run must stop at the next safe checkpoint."""
    return pause_file_for(run_dir, cfg).exists()


def request_pause(run_dir: Union[str, Path]) -> Path:
    """Create the sentinel (used by the ``pause`` subcommand; works from another terminal while the run is active)."""
    p = Path(run_dir) / PAUSE_FILE_NAME
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"requested_at": time.strftime("%Y-%m-%d %H:%M:%S")}), encoding="utf-8")
    return p


def clear_pause(run_dir: Union[str, Path]) -> bool:
    """Remove the sentinel (used by ``--resume`` so a resumed run does not stop again immediately)."""
    p = Path(run_dir) / PAUSE_FILE_NAME
    if p.exists():
        p.unlink()
        return True
    return False


def write_pause_state(run_dir: Union[str, Path], stage: str, **info: Any) -> Dict[str, Any]:
    """Record where the run stopped (called when a pause takes effect, so ``status`` can report it)."""
    state = {"stage": stage, "paused": True, "paused_at": time.strftime("%Y-%m-%d %H:%M:%S"), **info}
    Path(run_dir).mkdir(parents=True, exist_ok=True)
    (Path(run_dir) / STATE_FILE_NAME).write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")
    return state


def read_pause_state(run_dir: Union[str, Path]) -> Optional[Dict[str, Any]]:
    p = Path(run_dir) / STATE_FILE_NAME
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return None


def run_progress(run_dir: Union[str, Path]) -> Dict[str, Any]:
    """A resume plan for ``--resume`` / ``status``: stages done (from the manifest) and null replicates done/expected."""
    run = Path(run_dir)
    stages: Dict[str, str] = {}
    data_hash = seed = None
    mpath = run / "manifest.json"
    if mpath.exists():
        try:
            manifest = json.loads(mpath.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            manifest = {}
        stages = {k: str(v.get("status", "?")) for k, v in manifest.get("stages", {}).items()}
        data_hash, seed = manifest.get("data_hash"), manifest.get("seed")
    rep_dir = run / REPLICATES_DIR
    done_rep = sum(1 for f in rep_dir.glob("*_*.json")) if rep_dir.is_dir() else 0
    expected_rep = None
    info = run / "09_null" / "null_info.json"
    if info.exists():
        try:
            expected_rep = int(json.loads(info.read_text(encoding="utf-8"))["run"]["n_expected"])
        except (ValueError, KeyError, OSError):
            expected_rep = None
    paused = pause_requested(run)
    state = read_pause_state(run)
    return {"run_dir": str(run), "stages_done": stages, "null_replicates_done": done_rep,
            "null_replicates_expected": expected_rep, "data_hash": data_hash, "seed": seed,
            "pause_requested": paused, "pause_state": state}


def progress_bar_line(prog: Dict[str, Any], width: int = 20) -> str:
    """A text progress bar for the queue's live ``[progress]`` line: null replicates with a bar, plus the stages done."""
    reps = int(prog.get("null_replicates_done") or 0)
    exp = prog.get("null_replicates_expected")
    if exp:
        exp = int(exp)
        frac = min(1.0, reps / exp) if exp > 0 else 1.0
        filled = int(round(width * frac))
        base = f"null replicates [{'#' * filled}{'-' * (width - filled)}] {reps}/{exp} ({int(round(100 * frac))}%)"
    else:
        base = f"null replicates {reps} on disk"
    stages = prog.get("stages_done") or {}
    return base + " | stages done: " + (", ".join(sorted(stages)) or "none yet")


def progress_line(prog: Dict[str, Any]) -> str:
    """One human line for ``--resume`` / ``status``: what is done and what is left."""
    stages = prog["stages_done"]
    done = ("done: " + ", ".join(sorted(stages))) if stages else "done: none (fresh run)"
    reps = prog["null_replicates_done"]
    exp = prog["null_replicates_expected"]
    rep = f"null replicates on disk: {reps}" + (f"/{exp}" if exp is not None else "")
    bits = [done, rep]
    if prog["pause_requested"]:
        bits.append("PAUSE REQUEST PENDING (remove the sentinel or pass --resume)")
    state = prog.get("pause_state")
    if state and state.get("stage"):
        bits.append(f"last pause before stage {state['stage']}")
    return "; ".join(bits)
