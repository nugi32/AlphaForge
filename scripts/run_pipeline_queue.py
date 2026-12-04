"""Run the pipeline as a SEQUENTIAL, memory-bounded job queue (recommended for machines with limited RAM).

One job at a time, each in its own child process: the RAM of a job is returned to the OS before the next
job starts, and every child installs the ``resources:`` MemoryGuard first (Linux, macOS and Windows), so a
job that would cross the RAM cap stops cleanly instead of making the machine swap. The queue also WAITS
before every job until at least ``resources.min_free_gb`` of system RAM is free, so nothing ever starts
into a nearly full machine. On Linux every child additionally caps its own address space (``resources.rlimit_as``):
an oversized allocation fails with MemoryError inside the child instead of drawing the kernel OOM killer, and a
background watchdog re-checks RAM continuously, not only at fixed checkpoints. CPU work is unchanged:
the same search, the same number of null replicates, run in batches.

Examples
--------
Split the null test of one run into 4 sequential batches (stages before stage 9 run once, in the first batch):

    python scripts/run_pipeline_queue.py stages --csv data/EURUSD_H1_export.csv --out output/run1 \
        --through 13 --null-batches 4 --symbol EURUSD --timeframe H1

Run an explicit job list (one process per job, strictly sequential):

    python scripts/run_pipeline_queue.py jobs --jobs jobs/eurusd_h1.json

Pause and resume (nothing computed is ever lost; both work on Windows too, no signals needed):
    python scripts/run_pipeline_queue.py pause --out output/run1        # stop at the next checkpoint / before the next batch
    python scripts/run_pipeline_queue.py status --out output/run1       # stages done, null replicates on disk
    python scripts/run_pipeline_queue.py stages --csv ... --out output/run1 --through 13 --resume   # continue where it stopped
A ``--resume`` run skips batches already recorded ok in ``<out>/queue_state.json``; inside a run folder the
finished stages and null replicates are skipped through the fingerprints either way.

Example job file (``jobs/eurusd_h1.json``)::

    {"jobs": [
      {"target": "edge_research.pipeline.run_stages_0_8",
       "config": "config/eurusd_h1.yaml",
       "kwargs": {"csv_path": "data/EURUSD_H1_export.csv", "run_dir": "output/run1/08", "cfg": null,
                  "symbol": "EURUSD", "spread_csv": null}},
      {"target": "edge_research.pipeline.run_stages_0_13",
       "config": "config/eurusd_h1.yaml",
       "kwargs": {"csv_path": "data/EURUSD_H1_export.csv", "run_dir": "output/run1", "cfg": null,
                  "symbol": "EURUSD", "spread_csv": null}}
    ]}

The child builds the config itself (``config`` + ``resources`` overrides), so no DataFrame is pickled.
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))        # run from a checkout without `pip install -e .`

from edge_research.utils.hardware import bootstrap_threads          # stdlib + yaml only; BEFORE numpy: cpu_max_thread of config/hardware.yaml -> every child inherits it (NOTES D-068)
bootstrap_threads()

from edge_research.utils.jobqueue import Job, load_jobs, null_batch_jobs, run_pipeline_batch, run_sequential


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("stages", help="split the run into sequential batches of the null test")
    s.add_argument("--csv", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--through", type=int, default=13, help="last stage: 9, 10, 11 or 13")
    s.add_argument("--null-batches", type=int, default=None,
                   help="number of sequential null batches (>=1). Default (auto): with config/hardware.yaml ONE job whose null stage runs as many parallel workers as the "
                        "RAM / core / thread budget allows (NOTES D-068); without a hardware file 4 sequential batches as before")
    s.add_argument("--config", default=None)
    s.add_argument("--symbol", default="SYMBOL")
    s.add_argument("--timeframe", default=None, help="e.g. M1; merges config/MT5_TESTER/<SYMBOL>/<TF>.yaml (costs / engine / backtest of that pair+TF); default: data.timeframe from the config")
    s.add_argument("--spread-csv", default=None)
    s.add_argument("--max-ram-gb", type=float, default=None, help="per-process cap; default: resources.max_ram_fraction of the RAM")
    s.add_argument("--min-free-gb", type=float, default=None, help="stop a job when system-available memory drops below this")
    s.add_argument("--continue-on-error", action="store_true", help="keep going after a failed job (default: stop)")
    s.add_argument("--soft-filters", action="store_true", help="soft filter mode (D-067): after the pattern search a rule failing a filter / gate is kept with a warning instead of dropped")
    s.add_argument("--resume", action="store_true", help="continue a paused run in --out: batches recorded ok in <out>/queue_state.json are skipped, the pause sentinel is removed")
    s.add_argument("--pause-file", default=None, help="custom pause sentinel (default: <out>/PAUSE); create it while the queue is active to stop before the next batch / at the next replicate")

    j = sub.add_parser("jobs", help="run a JSON job list strictly sequentially")
    j.add_argument("--jobs", required=True)
    j.add_argument("--continue-on-error", action="store_true")
    j.add_argument("--resume", action="store_true", help="skip jobs already recorded ok in the state file (default: <jobs>.state.json)")
    j.add_argument("--pause-file", default=None, help="optional pause sentinel checked before each job")
    j.add_argument("--state-file", default=None, help="queue state file (default: <jobs>.state.json)")
    j.add_argument("--min-free-gb", type=float, default=None, help="wait before each job until this much system RAM is free (default: resources.min_free_gb)")
    pp = sub.add_parser("pause", help="request a pause of the active queue run (creates the sentinel)")
    pp.add_argument("--out", required=True, help="the run folder the queue works on")
    pp.add_argument("--pause-file", default=None, help="custom sentinel path (default: <out>/PAUSE)")
    st = sub.add_parser("status", help="print the progress of the run in --out")
    st.add_argument("--out", required=True)
    st.add_argument("--pause-file", default=None, help="custom sentinel path (default: <out>/PAUSE)")
    args = ap.parse_args()

    if args.cmd == "status":
        from edge_research.utils.progress import percent_from_run
        from edge_research.utils.pause import progress_line, run_progress
        prog = run_progress(args.out)
        print(json.dumps(prog, indent=2, default=str))
        print(percent_from_run(args.out)["line"], file=sys.stderr)
        print(progress_line(prog), file=sys.stderr)
        return 0
    if args.cmd == "pause" or args.cmd == "status":
        from edge_research.utils.pause import (progress_line, request_pause, run_progress)
        sentinel = Path(args.pause_file) if getattr(args, "pause_file", None) else Path(args.out) / "PAUSE"
        if args.cmd == "pause":
            if args.pause_file:
                sentinel.parent.mkdir(parents=True, exist_ok=True)
                sentinel.write_text(json.dumps({"requested_at": time.strftime("%Y-%m-%d %H:%M:%S")}), encoding="utf-8")
            else:
                request_pause(args.out)
            print(f"pause requested via {sentinel}: the active run stops at the next checkpoint / before the next batch; resume with --resume", file=sys.stderr)
            return 0
        prog = run_progress(args.out)
        print(json.dumps(prog, indent=2, default=str))
        print(progress_line(prog), file=sys.stderr)
        return 0

    if args.cmd == "jobs":
        import hashlib
        jobs_path = Path(args.jobs)
        state_file = Path(args.state_file) if args.state_file else jobs_path.with_suffix(".state.json")
        if args.resume and state_file.exists():
            state = json.loads(state_file.read_text(encoding="utf-8"))
            print(f"[queue] resume: {sum(1 for v in state.get('jobs', {}).values() if v.get('status') == 'ok')} job(s) already done are skipped", file=sys.stderr)
        from edge_research.config import load_config
        from edge_research.utils.memory import resource_settings
        wait_free_gb = args.min_free_gb if args.min_free_gb is not None else resource_settings(load_config())["min_free_gb"]
        results = run_sequential(load_jobs(args.jobs), continue_on_error=args.continue_on_error,
                                 pause_file=Path(args.pause_file) if args.pause_file else None,
                                 state_file=state_file, resume=args.resume, wait_free_gb=wait_free_gb)
        print(json.dumps(results, indent=2, default=str))
        if any(r["status"] == "paused" for r in results):
            print("PAUSED: the queue stopped at a checkpoint; resume with: run_pipeline_queue.py jobs --jobs ... --resume", file=sys.stderr)
            return 3
        return 0 if all(r["status"] == "ok" for r in results) else 1

    overrides = {"resources": {}}
    if args.max_ram_gb is not None:
        overrides["resources"]["max_ram_gb"] = float(args.max_ram_gb)
    if args.min_free_gb is not None:
        overrides["resources"]["min_free_gb"] = float(args.min_free_gb)
    if getattr(args, "soft_filters", False):
        from edge_research.softfilter import soft_overrides
        overrides.update(soft_overrides())
    from edge_research.utils.hardware import hardware_overrides, limits_from_cfg, merge_overrides
    hw = hardware_overrides(ram_max_gb=args.max_ram_gb)                  # config/hardware.yaml: RAM cap + resolved limits for the parallel null stage of every child
    overrides = merge_overrides(hw, overrides) if hw else overrides
    overrides = overrides if (overrides["resources"] or getattr(args, "soft_filters", False) or hw) else None
    if hw:
        print(f"[hardware] budget: {limits_from_cfg(hw).describe()}", file=sys.stderr, flush=True)
    if args.null_batches is None:
        args.null_batches = 1 if hw else 4
        print(f"[queue] --null-batches auto = {args.null_batches}" + (" (the null stage runs parallel workers inside the hardware budget)" if hw else " (no config/hardware.yaml)"), file=sys.stderr, flush=True)
    if args.null_batches <= 1:
        # A single batch is just the normal run; the guard is still installed by the child.
        job = Job(target="edge_research.utils.jobqueue.run_pipeline_batch", name="pipeline",
                  kwargs={"csv_path": args.csv, "run_dir": args.out, "through": args.through, "batches": 1,
                          "batch_index": 0, "config": args.config, "symbol": args.symbol,
                          "spread_csv": args.spread_csv, "overrides": overrides,
                          "timeframe": args.timeframe})                 # same kwargs as null_batch_jobs: without it --timeframe was dropped for a single batch
        jobs = [job]
    else:
        jobs = null_batch_jobs(args.csv, args.out, through=args.through, batches=args.null_batches,
                               config=args.config, symbol=args.symbol, spread_csv=args.spread_csv,
                               overrides=overrides, timeframe=args.timeframe)
    state_file = Path(args.out) / "queue_state.json"
    from edge_research.config import load_config
    from edge_research.utils.memory import resource_settings
    wait_free_gb = resource_settings(load_config(args.config, overrides))["min_free_gb"]       # wait before every job until this much RAM is free
    if args.resume:
        from edge_research.utils.pause import clear_pause
        if not state_file.exists() and not (Path(args.out) / "manifest.json").exists() and not (Path(args.out) / "pause_state.json").exists():
            print(f"ERROR: --resume needs a previous run in {args.out}; start without --resume", file=sys.stderr)
            return 2
        clear_pause(args.out)
        print(f"[queue] resume: clearing the pause sentinel, batches recorded ok in {state_file} are skipped", file=sys.stderr)
    results = run_sequential(jobs, continue_on_error=args.continue_on_error, pause_file=Path(args.pause_file) if args.pause_file else Path(args.out) / "PAUSE",
                             state_file=state_file, resume=args.resume, wait_free_gb=wait_free_gb,
                             progress_dir=Path(args.out), progress_every_s=60.0)
    print(json.dumps(results, indent=2, default=str))
    if any(r["status"] == "paused" for r in results):
        print("PAUSED: the queue stopped at a checkpoint; everything computed is on disk - resume with: run_pipeline_queue.py stages ... --resume", file=sys.stderr)
        return 3
    return 0 if all(r["status"] == "ok" for r in results) else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("interrupted (Ctrl+C): finished jobs/stages/replicates are on disk - resume with --resume", file=sys.stderr)
        sys.exit(130)
