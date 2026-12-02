"""
Sequential, memory-bounded job queue.

WHY THIS EXISTS
---------------
The pipeline is single-process and CPU-bound.  Its RAM problem is not many
workers running at once: it is one stage allocating several large arrays at
the same time.  A queue therefore helps only when it also bounds each job:

* exactly ONE job runs at a time (no parallel workers);
* every job runs in its own child process, so all of its memory is returned to
  the OS when it exits (on Windows too, where a long-lived process keeps its
  working set even after Python frees objects);
* the child installs the ``resources:`` MemoryGuard first, so a job that would
  exceed the RAM cap stops cleanly and reports ``memory_guard`` instead of
  making the machine swap.

A job is plain JSON: ``{"target": "edge_research.pipeline.run_stages_0_13",
"kwargs": {...}, "config": null, "overrides": {...}, "cwd": null, "name": "..."}``.
The child loads the config itself (``config`` path + ``overrides``), so no big
array or DataFrame is ever pickled across the process boundary.

Everything here is optional: the stock scripts keep working without a queue.
"""

from __future__ import annotations

import importlib
import json
import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional


CHILD_CODE = (
    "import sys;"
    "from edge_research.utils.jobqueue import run_job_file;"
    "run_job_file(sys.argv[1], sys.argv[2])"
)


def _import_target(target: str):
    """Import ``package.module.function`` and return the callable."""
    module_name, _, func_name = target.rpartition(".")
    if not module_name:
        raise ValueError(f"target {target!r} is not 'package.module.function'")
    module = importlib.import_module(module_name)
    return getattr(module, func_name)


def _jsonable(value: Any) -> Any:
    """Best-effort conversion of a result to JSON (DataFrames become summaries)."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    try:
        import numpy as np

        if isinstance(value, np.generic):
            return value.item()
    except Exception:
        pass
    try:
        import pandas as pd

        if isinstance(value, pd.DataFrame):
            return {"dataframe_rows": int(len(value)), "columns": list(map(str, value.columns))}
        if isinstance(value, pd.Series):
            return {"series_len": int(len(value))}
    except Exception:
        pass
    return repr(value)


def run_job_file(job_path: str, result_path: str) -> None:
    """Child-process entry point: run ONE job file and write the JSON result.

    Import errors are reported as a job error, not as a silent crash.  A
    MemoryBudgetExceeded stops this child only; the parent decides whether to
    continue with the next job.
    """
    from edge_research.config import load_config
    from edge_research.utils.memory import MemoryBudgetExceeded, install_guard_from_config, rss_gb
    from edge_research.pipeline import PipelinePaused

    # the child's stderr is inherited by the queue parent, so INFO logs ([MEM] watchdog,
    # [screen] tiles, [null] replicates) appear LIVE in the caller's terminal while the job runs
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S", stream=sys.stderr)

    job = json.loads(Path(job_path).read_text(encoding="utf-8"))
    started = time.time()
    try:
        cfg = load_config(job.get("config"), job.get("overrides"))
        guard = install_guard_from_config(cfg)
        target = _import_target(str(job["target"]))
        out = target(**dict(job.get("kwargs") or {}))
        if isinstance(out, dict) and out.get("status") == "paused":          # e.g. run_pipeline_batch stopped mid-null on the sentinel
            result = {"status": "paused", "result": _jsonable(out), "seconds": round(time.time() - started, 2),
                      "rss_gb": rss_gb(), "max_rss_gb": guard.max_rss_gb}
        else:
            result = {"status": "ok", "result": _jsonable(out), "seconds": round(time.time() - started, 2),
                      "rss_gb": rss_gb(), "max_rss_gb": guard.max_rss_gb}
    except PipelinePaused as exc:                                            # stage-boundary checkpoint inside the child
        from edge_research.utils.pause import write_pause_state
        try:
            write_pause_state(Path(exc.sentinel).parent, exc.stage, sentinel=exc.sentinel)
        except OSError:
            pass
        result = {"status": "paused", "error": str(exc), "seconds": round(time.time() - started, 2), "rss_gb": rss_gb()}
    except MemoryBudgetExceeded as exc:
        result = {"status": "memory_guard", "error": str(exc), "seconds": round(time.time() - started, 2), "rss_gb": rss_gb()}
    except PipelinePaused as exc:
        result = {"status": "paused", "error": str(exc), "seconds": round(time.time() - started, 2), "rss_gb": rss_gb()}
    except Exception as exc:  # a failed job must not take the queue down
        result = {"status": "error", "error": repr(exc), "traceback": traceback.format_exc(),
                  "seconds": round(time.time() - started, 2), "rss_gb": rss_gb()}
    Path(result_path).write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")


@dataclass
class Job:
    """One queued unit of work. ``target`` is a dotted import path of a callable."""

    target: str
    kwargs: Dict[str, Any] = field(default_factory=dict)
    name: str = ""
    config: Optional[str] = None
    overrides: Optional[Dict[str, Any]] = None
    cwd: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.name:
            self.name = self.target.rsplit(".", 1)[-1]

    def to_dict(self) -> Dict[str, Any]:
        return {"target": self.target, "kwargs": self.kwargs, "name": self.name, "config": self.config,
                "overrides": self.overrides, "cwd": self.cwd}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Job":
        unknown = set(d) - {"target", "kwargs", "name", "config", "overrides", "cwd"}
        if unknown:
            raise ValueError(f"unknown job keys: {sorted(unknown)}")
        return cls(**d)


def load_jobs(path: str | Path) -> List[Job]:
    """Read a JSON job list (``[{"target": ...}, ...]`` or ``{"jobs": [...]}``)."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    items = raw.get("jobs") if isinstance(raw, dict) else raw
    if not isinstance(items, list):
        raise ValueError("the job file must hold a list of jobs or {'jobs': [...]}")
    return [Job.from_dict(x) for x in items]


def wait_for_free_memory(min_free_gb: float, timeout_s: float = 1800.0, poll_s: float = 5.0, echo=print) -> bool:
    """Block until system-available memory reaches ``min_free_gb`` (True), or the timeout passes (False).

    Used between queue jobs: the previous child has just exited and its RAM is returned to the OS; if something
    else on the machine still holds memory, the queue WAITS instead of starting the next heavy job into a nearly
    full machine (the scenario that ends in the kernel OOM killer).
    """
    from edge_research.utils.memory import available_gb
    if min_free_gb is None or min_free_gb <= 0:
        return True
    deadline = time.time() + float(timeout_s)
    waited = False
    while True:
        a = available_gb()
        if a is None or a >= float(min_free_gb):
            if waited:
                echo(f"[queue] RAM free again: {a:.2f}GB available (>= {float(min_free_gb):.2f}GB), starting the next job")
            return True
        if not waited:
            echo(f"[queue] waiting for RAM: {a:.2f}GB available < {float(min_free_gb):.2f}GB needed - polling every {int(poll_s)}s (timeout {int(timeout_s / 60)} min)")
            waited = True
        if time.time() >= deadline:
            echo(f"[queue] WARNING: still only {a:.2f}GB free after {int(timeout_s / 60)} min - starting the next job anyway")
            return False
        time.sleep(float(poll_s))


def _job_fingerprint(job: "Job") -> str:
    """Stable key of one job definition (used by the queue state file for --resume)."""
    import hashlib
    return hashlib.sha256(json.dumps(job.to_dict(), sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]


def _load_queue_state(state_file: Optional[Path]) -> Dict[str, Any]:
    if state_file is not None and Path(state_file).exists():
        try:
            return json.loads(Path(state_file).read_text(encoding="utf-8"))
        except ValueError:
            return {"jobs": {}}
    return {"jobs": {}}


def _progress_line(run_dir) -> str:
    from edge_research.utils.progress import percent_from_run
    try:
        return percent_from_run(run_dir)["line"]
    except Exception:
        return "-"


def _progress_printer(stop: "threading.Event", run_dir: Path, every_s: float, echo=print) -> None:
    """Background thread: while a job runs, print the weighted percent bar of ``run_dir`` every ``every_s`` s.

    The job's own logs ([screen], [null]) already stream live; this adds the queue-level view (which stage is
    running, how many null replicates are on disk, ETA) computed from the run folder, so a multi-hour run always
    shows how far it has got even when the child writes nothing new.
    """
    from edge_research.utils.progress import percent_from_run
    while not stop.wait(every_s):
        try:
            echo("[progress] " + percent_from_run(run_dir)["line"])
        except Exception:
            pass                                                                     # progress must never kill the queue


def run_sequential(jobs: Iterable[Job], python: Optional[str] = None, env: Optional[Dict[str, str]] = None,
                   echo=print, continue_on_error: bool = False, pause_file: Optional[Path] = None,
                   state_file: Optional[Path] = None, resume: bool = False,
                   wait_free_gb: Optional[float] = None, progress_dir: Optional[Path] = None,
                   progress_every_s: float = 60.0) -> List[Dict[str, Any]]:
    """Run the jobs ONE AT A TIME, each in its own child process.

    Returns one result dict per job: ``{name, target, status, error?, result?, seconds}``.
    Sequential by construction: the loop waits for a child to exit before the
    next one starts, so the peak RAM is the largest single job, never the sum.

    ``pause_file`` (optional): a sentinel checked BEFORE each job — create the file and the queue
    stops without starting further jobs (already reported as "paused"; status "paused" of a child has the same effect).
    ``state_file`` + ``resume``: finished jobs are recorded in the state file and skipped on a resumed run
    (their own fingerprints inside the run folders make a re-run safe either way; this only avoids the restart).
    ``wait_free_gb``: before every job, WAIT until this much system memory is free (default of the ``resources:``
    min_free_gb) - one job at a time means the machine always has room before the next heavy job starts.
    """
    exe = python or sys.executable
    base_env = dict(os.environ)
    if env:
        base_env.update({str(k): str(v) for k, v in env.items()})
    results: List[Dict[str, Any]] = []
    state = _load_queue_state(state_file)
    if resume and state_file is not None and state.get("jobs"):
        echo(f"[queue] resume: {sum(1 for v in state['jobs'].values() if v.get('status') == 'ok')} job(s) already done are skipped")
    with tempfile.TemporaryDirectory(prefix="edge_queue_") as tmp:
        tmp_path = Path(tmp)
        for index, job in enumerate(jobs):
            fp = _job_fingerprint(job)
            done = state["jobs"].get(fp, {})
            if resume and done.get("status") == "ok":
                echo(f"[queue] {index + 1}: {job.name} already done (state file), skipped")
                results.append(dict(done, name=job.name, target=job.target, seconds=0, skipped=True))
                continue
            wait_for_free_memory(wait_free_gb, echo=echo)
            if pause_file is not None and Path(pause_file).exists():
                echo(f"[queue] paused before job {index + 1}/{len(jobs)}: sentinel {pause_file} exists")
                results.append({"status": "paused", "name": job.name, "target": job.target, "seconds": 0,
                                "error": f"pause sentinel {pause_file} exists; re-run with --resume"})
                break
            job_file = tmp_path / f"job_{index:04d}.json"
            res_file = tmp_path / f"result_{index:04d}.json"
            job_file.write_text(json.dumps(job.to_dict(), default=str), encoding="utf-8")
            echo(f"[queue] {index + 1}: {job.name} ({job.target})")
            started = time.time()
            stop_evt: Optional[threading.Event] = None
            watcher: Optional[threading.Thread] = None
            if progress_dir is not None and progress_every_s and progress_every_s > 0:
                stop_evt = threading.Event()
                watcher = threading.Thread(target=_progress_printer,
                                           args=(stop_evt, Path(progress_dir), float(progress_every_s), echo), daemon=True)
                watcher.start()
            try:
                proc = subprocess.run([exe, "-c", CHILD_CODE, str(job_file), str(res_file)],
                                      cwd=job.cwd or os.getcwd(), env=base_env, stdout=subprocess.PIPE, text=True)
            finally:
                if stop_evt is not None:
                    stop_evt.set()
                    if watcher is not None:
                        watcher.join()
            # NB: the child's STDERR is inherited (not captured) on purpose: its INFO logs ([MEM], [screen],
            # [null]) stream live to this terminal, so a multi-hour job no longer looks "stuck".  Only the
            # (usually empty) stdout is captured for the crash report.
            if res_file.exists():
                payload = json.loads(res_file.read_text(encoding="utf-8"))
            else:
                payload = {"status": "crash",
                           "error": (proc.stdout or "(no output; the child's logs are on the terminal above)")[-4000:]}
            payload.update(name=job.name, target=job.target, seconds=round(time.time() - started, 2))
            results.append(payload)
            rss = payload.get("rss_gb")
            echo(f"[queue] {index + 1}: {payload['status']} in {payload['seconds']}s"
                 + (f", child rss at exit {rss:.2f}GB" if isinstance(rss, (int, float)) else ""))
            if progress_dir is not None:
                echo("[progress] " + _progress_line(progress_dir))
            if state_file is not None:
                state["jobs"][fp] = {k: payload.get(k) for k in ("status", "error") if k in payload}
                state["jobs"][fp]["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                Path(state_file).parent.mkdir(parents=True, exist_ok=True)
                Path(state_file).write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")
            if payload["status"] == "paused":
                echo(f"[queue] run paused; {len(jobs) - index - 1} job(s) not started - resume with --resume")
                break
            if payload["status"] != "ok" and not continue_on_error:
                break
    return results


def null_batch_jobs(csv: str, out: str, through: int = 13, batches: int = 1, config: Optional[str] = None,
                    symbol: str = "SYMBOL", spread_csv: Optional[str] = None,
                    overrides: Optional[Dict[str, Any]] = None,
                    timeframe: Optional[str] = None) -> List[Job]:
    """Split the null test of ONE run into ``batches`` sequential jobs on the SAME run folder.

    Each job runs the pipeline with ``max_replicates_this_call`` set, so the
    finished replicates stay on disk and the next job resumes from there.  Every
    job is a fresh process, so the RAM of one batch is returned to the OS before
    the next batch starts.  Stages before the null test are skipped through the
    stage fingerprints, so batching adds almost no CPU work.
    """
    if int(through) not in (9, 10, 11, 13):
        raise ValueError("null batching supports --through in [9, 10, 11, 13]")
    n = max(1, int(batches))
    return [Job(target="edge_research.utils.jobqueue.run_pipeline_batch",
                name=f"pipeline_batch_{k + 1}_of_{n}",
                kwargs={"csv_path": csv, "run_dir": out, "through": int(through), "batches": n,
                        "batch_index": k, "config": config, "symbol": symbol,
                        "spread_csv": spread_csv, "overrides": overrides, "timeframe": timeframe})
            for k in range(n)]


def run_pipeline_batch(csv_path: str, run_dir: str, through: int, batches: int, batch_index: int,
                       config: Optional[str] = None, symbol: str = "SYMBOL", spread_csv: Optional[str] = None,
                       overrides: Optional[Dict[str, Any]] = None,
                       timeframe: Optional[str] = None) -> Dict[str, Any]:
    """Queue child: run one batch of the null replicates of a pipeline run.

    Each batch computes up to ``ceil(replicates x variants / batches)`` NEW replicates (finished ones are reused
    through their fingerprints); the LAST batch is uncapped, so one pass always completes the null test even after
    a pause.  The first batch also runs the stages before the null test; later batches reuse them through the
    fingerprints.  A pause sentinel stops the batch between replicates; the job then reports status "paused".
    """
    from edge_research.config import load_config
    from edge_research.pipeline import run_stages_0_9, run_stages_0_10, run_stages_0_11, run_stages_0_13
    from edge_research.utils.pause import pause_requested

    cfg = load_config(config, overrides)
    from edge_research.config import symbol_config
    tf = str(timeframe) if timeframe else (cfg.get("data", {}).get("timeframe") or "H1")   # explicit --timeframe wins, else the config
    cfg = symbol_config(cfg, symbol, tf)                                            # per-pair / per-TF costs, engine, backtest overrides
    cfg = {**cfg, "backtest": {**cfg.get("backtest", {}), "symbol": str(symbol).upper()}}   # chart / report label
    total = int(cfg["nulltest"]["replicates"]) * max(1, len(cfg["nulltest"]["variants"]))   # one replicate file per (variant, rep); `computed` in run_null counts across variants
    per_batch = max(1, -(-total // max(1, int(batches))))  # ceil: the last batch may get fewer
    first_rep = int(batch_index) * per_batch
    left = max(0, total - first_rep)
    take = min(per_batch, left)
    runners = {9: run_stages_0_9, 10: run_stages_0_10, 11: run_stages_0_11, 13: run_stages_0_13}
    runner = runners[int(through)]
    if int(batch_index) >= max(1, int(batches)) - 1:                    # LAST batch: no cap - it finishes whatever is still missing,
        take = max(take, total)                                         # so one pass always completes the null even after pauses
    if take <= 0:                                   # all replicates are done: let the stage decide (it will skip)
        return {"batch": batch_index, "max_replicates": 0, "status": "no-op"}
    from edge_research.utils.progress import configure as _progress_configure
    _progress_configure(run_dir, through=int(through))                        # the child draws the same weighted bar (stderr is inherited)
    out = runner(csv_path, run_dir, cfg, symbol, spread_csv, take)
    paused = bool(out.get("null_complete") is False and pause_requested(run_dir, cfg))   # the null stopped at a replicate boundary because of the sentinel
    if paused:
        from edge_research.utils.pause import write_pause_state
        write_pause_state(run_dir, "09_null", batch=batch_index, replicates_done=out.get("n_done") if isinstance(out, dict) else None)
    status = "paused" if paused else "ran"
    return {"batch": batch_index, "max_replicates": take, "status": status, "pipeline": out}
