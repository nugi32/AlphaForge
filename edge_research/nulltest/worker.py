"""Parallel null test (NOTES D-068): the worker process and the executor that ``run_null(executor=...)`` uses.

``python -m edge_research.nulltest.worker`` is started by :func:`edge_research.utils.parallel_queue.run_pool`, never by hand. Each worker loads the inputs
once (atoms, label table, and the feature table only when the tree engine runs inside the null), then takes work items from the queue: the real statistic
and the null replicates. Every item calls the SAME functions as the serial loop (``compute_real_record`` / ``compute_replicate_record``), so the number of
workers can never change a result.
"""

from __future__ import annotations

import copy
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from edge_research.utils.hardware import HardwareLimits
from edge_research.utils.parallel_queue import EXIT_MEMORY, PoolSettings, QueueDir, parse_worker_args, run_pool, worker_loop
from edge_research.utils.pause import pause_requested

WORKER_MODULE = "edge_research.nulltest.worker"
PROBE_FILE = "hardware_probe.json"


def _say(msg: str) -> None:
    """One write per line, so lines of parallel workers never run into each other on the shared terminal."""
    sys.stderr.write(msg + "\n")
    sys.stderr.flush()


def worker_config(cfg: Dict[str, Any], cap_gb: float) -> Dict[str, Any]:
    """The config of ONE worker: its own RAM cap, and a mask cache that fits inside that cap (it never RAISES the configured cache)."""
    out = copy.deepcopy(cfg)
    res = out.setdefault("resources", {})
    res["max_ram_gb"] = float(cap_gb)
    cache = int(res.get("mask_cache_bytes") or 0)
    res["mask_cache_bytes"] = int(min(cache, cap_gb * 1e9 * 0.25)) if cache else int(cap_gb * 1e9 * 0.25)
    return out


def needs_feature_table(cfg: Dict[str, Any]) -> bool:
    """The feature table is read only when the tree engine runs INSIDE the null (spec 13.3); otherwise a worker saves that RAM."""
    t = (cfg.get("deep", {}) or {}).get("trees", {}) or {}
    return bool(t.get("enabled")) and bool(t.get("include_in_null"))


def _is_memory_failure(exc: BaseException) -> bool:
    return isinstance(exc, MemoryError) or type(exc).__name__ == "MemoryBudgetExceeded"


def main() -> int:
    a = parse_worker_args()
    q = QueueDir(a.queue_dir)
    spec = q.load_spec()
    t0 = time.time()
    try:
        import pandas as pd

        from edge_research.atoms.atoms import load_atoms
        from edge_research.nulltest.null import compute_real_record, compute_replicate_record
        from edge_research.utils.memory import install_guard_from_config, release_memory

        cfg = worker_config(spec["cfg"], a.ram_cap_gb)
        install_guard_from_config(cfg)                                   # the cap of THIS worker (all caps together stay inside ram_max_gb)
        run = Path(spec["run"])
        aset = load_atoms(run / "04_atoms")
        labels = pd.read_parquet(run / "02_labels" / "label_table.parquet")
        feats = pd.read_parquet(run / "01_features" / "feature_table.parquet") if needs_feature_table(cfg) else None
        rows = slice(*aset.train)
        _say(f"[null {a.worker_id}] inputs loaded in {time.time() - t0:.1f}s; cap {a.ram_cap_gb:.1f} GB, {a.threads} thread(s)")

        def compute(item: Dict[str, Any]) -> Dict[str, Any]:
            if item["kind"] == "real":
                rec = compute_real_record(aset, labels, cfg, rows, feats, spec["base_fp"])
                _say(f"[null {a.worker_id}] real S={rec['S']:.2f} S_cont={rec['S_cont']:.2f}")
                return rec
            rec = compute_replicate_record(aset, labels, cfg, rows, feats, item["variant"], item["rep"], item["offset"], item["fingerprint"])
            release_memory()
            _say(f"[null {a.worker_id}] {item['variant']} {item['rep'] + 1} S={rec['S']:.2f} S_cont={rec['S_cont']:.2f} ({rec['seconds']}s)")
            return rec

        worker_loop(q, compute, a.worker_id, max_items=a.max_items or None, deadline=a.deadline or None)
    except BaseException as exc:                                         # a RAM-cap stop is not a crash: the item is back in the queue, the pool plans again
        if _is_memory_failure(exc):
            _say(f"[null {a.worker_id}] RAM cap reached: {exc}")
            return EXIT_MEMORY
        raise
    return 0


def make_pool_executor(run_dir: str | Path, cfg: Dict[str, Any], base_fp: str, limits: HardwareLimits,
                       progress: Optional[Callable[..., None]] = None) -> Callable[[List[Dict[str, Any]], Dict[str, Any]], Dict[str, Any]]:
    """The ``executor`` for ``run_null``: runs the pending work items in parallel worker processes inside ``limits`` (RAM, cores, threads)."""
    run = Path(run_dir)

    def executor(work: List[Dict[str, Any]], info: Dict[str, Any]) -> Dict[str, Any]:
        out = run / "09_null"
        _say(f"[hardware] null test: {len(work)} work item(s) in the queue; budget {limits.describe()}")

        def on_progress(done: int, total: int) -> None:
            if progress is not None:
                progress(f"parallel null {info['done_before'] + done}/{info['expected']}", info["done_before"] + done, info["expected"])

        settings = PoolSettings(queue=QueueDir(out / "_queue"), limits=limits, worker_module=WORKER_MODULE, probe_path=out / PROBE_FILE, probe_key=base_fp,
                                peak_fallback_gb=max(1.0, limits.ram_max_gb / max(1, limits.cpu_max_cores) / 1.25), deadline=info.get("deadline"),
                                pause_check=lambda: bool(pause_requested(run, cfg)), on_progress=on_progress, log=_say)
        res = run_pool(settings, work, {"run": str(run), "cfg": cfg, "base_fp": base_fp})
        _say(f"[hardware] null test pool finished: {res['done']}/{len(work)} item(s) this call, peak {res['peak_gb']:.2f} GB per worker")
        return {"paused": res["paused"]}

    return executor


if __name__ == "__main__":
    sys.exit(main())
