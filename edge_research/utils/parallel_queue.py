"""Generic process pool over a claim-file work queue (NOTES D-068): one coordinator, N worker processes, all state in files.

Protocol (everything lives in one queue directory, so a crash or a pause never loses finished work):

* ``items.json`` / ``spec.json``  the work items (each has a unique ``key`` and the ``path`` of its result file) and a spec shared by all workers;
* ``claims/<key>``                created with O_EXCL by the worker that takes the item (two workers can never take the same item);
* ``done/<key>``                  created AFTER the result file was written atomically;
* ``stop``                        sentinel written by the coordinator: workers finish the current item and exit (pause / RAM re-plan);
* ``workers/<id>.json``           status of a worker (items done, peak RAM of the process).

Coordinator (:func:`run_pool`): 1) measure the peak RAM of ONE item with ONE worker that gets the whole budget (stored in ``probe_path`` and reused on
resume), 2) plan workers with :func:`edge_research.utils.hardware.plan_workers`, 3) start them with the planned thread limits in the environment,
4) when a worker stops because its RAM cap was reached (exit code ``EXIT_MEMORY``) the item returns to the queue and the pool is planned again with a
larger per-worker RAM (fewer workers); any other failure stops the pool with a clear error. The results are identical for any number of workers because the
work items are independent and each one writes its own file.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from edge_research.utils.hardware import DEFAULT_COORDINATOR_GB, HardwareLimits, peak_rss_gb, plan_workers, thread_env

EXIT_MEMORY = 75                     # a worker stopped because its RAM cap was reached (the item was released back to the queue)
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class PoolError(RuntimeError):
    """The pool cannot finish the work (a worker crashed, or one item does not fit in the RAM budget)."""


def atomic_write_json(path: str | Path, obj: Any) -> None:
    """Write JSON so that a reader (or a crash) never sees a half-written file: temp file in the same folder, then rename."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, default=float), encoding="utf-8")
    for attempt in range(8):                                  # Windows refuses to replace a file another process has open for a moment
        try:
            os.replace(tmp, p)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(0.05 * (attempt + 1))


class QueueDir:
    """The files of one queue (see the module docstring)."""

    def __init__(self, path: str | Path):
        self.root = Path(path)
        self.claims = self.root / "claims"
        self.done = self.root / "done"
        self.workers = self.root / "workers"

    def reset(self, items: List[Dict[str, Any]], spec: Dict[str, Any]) -> None:
        keys = [it["key"] for it in items]
        if len(set(keys)) != len(keys):
            raise ValueError("work item keys must be unique")
        for d in (self.claims, self.done, self.workers):
            d.mkdir(parents=True, exist_ok=True)
            for f in d.iterdir():
                f.unlink()
        (self.root / "stop").unlink(missing_ok=True)
        atomic_write_json(self.root / "items.json", items)
        atomic_write_json(self.root / "spec.json", spec)

    def load_items(self) -> List[Dict[str, Any]]:
        return json.loads((self.root / "items.json").read_text(encoding="utf-8"))

    def load_spec(self) -> Dict[str, Any]:
        return json.loads((self.root / "spec.json").read_text(encoding="utf-8"))

    def stop_requested(self) -> bool:
        return (self.root / "stop").exists()

    def request_stop(self) -> None:
        (self.root / "stop").write_text("stop", encoding="utf-8")

    def clear_stop(self) -> None:
        (self.root / "stop").unlink(missing_ok=True)

    def claim(self, key: str, worker_id: str) -> bool:
        """Take an item; False when another worker already has it or it is done."""
        if (self.done / key).exists():
            return False
        try:
            fd = os.open(str(self.claims / key), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            return False
        with os.fdopen(fd, "w") as fh:
            fh.write(worker_id)
        return True

    def release(self, key: str) -> None:
        (self.claims / key).unlink(missing_ok=True)

    def mark_done(self, key: str) -> None:
        (self.done / key).write_text("ok", encoding="utf-8")

    def n_done(self) -> int:
        return sum(1 for _ in self.done.iterdir()) if self.done.exists() else 0

    def release_unfinished_claims(self, worker_id: Optional[str] = None) -> None:
        """Return the items that a (dead) worker had claimed but not finished to the queue."""
        for c in self.claims.iterdir():
            if (self.done / c.name).exists():
                continue
            if worker_id is None or c.read_text(encoding="utf-8").strip() == worker_id:
                c.unlink(missing_ok=True)

    def write_worker_status(self, worker_id: str, **fields: Any) -> None:
        """Merge ``fields`` into the worker's status file (the final write keeps the item count of the last progress write)."""
        path = self.workers / f"{worker_id}.json"
        try:
            cur = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cur = {}
        cur.update({"worker": worker_id, "pid": os.getpid()})
        cur.update({k: v for k, v in fields.items() if v is not None or k not in cur})
        atomic_write_json(path, cur)

    def read_worker_status(self, worker_id: str) -> Dict[str, Any]:
        try:
            return json.loads((self.workers / f"{worker_id}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}


# ------------------------------------------------------------------------------------------------ worker side
def parse_worker_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Command line shared by every worker module started by :func:`run_pool`."""
    ap = argparse.ArgumentParser(description="queue worker (started by the pool coordinator, not by hand)")
    ap.add_argument("--queue-dir", required=True)
    ap.add_argument("--worker-id", required=True)
    ap.add_argument("--ram-cap-gb", type=float, required=True, help="RAM cap of THIS worker (MemoryGuard)")
    ap.add_argument("--threads", type=int, required=True, help="BLAS / OpenMP threads of this worker")
    ap.add_argument("--deadline", type=float, default=0.0, help="epoch seconds after which no new item is taken (0 = none)")
    ap.add_argument("--max-items", type=int, default=0, help="stop after this many items (0 = unlimited; the probe worker uses 1)")
    return ap.parse_args(argv)


def worker_loop(q: QueueDir, compute: Callable[[Dict[str, Any]], Dict[str, Any]], worker_id: str, max_items: Optional[int] = None,
                deadline: Optional[float] = None) -> int:
    """Take items until none is left, ``stop`` is requested, the deadline passed or ``max_items`` were done. ``compute(item)`` returns the record, which is
    written atomically to ``item["path"]``. A ``MemoryError`` (or any exception the caller maps to it) releases the claim and propagates, so the item is never lost."""
    n = 0
    for item in q.load_items():
        if (max_items and n >= max_items) or q.stop_requested() or (deadline and time.time() > deadline):
            break
        if not q.claim(item["key"], worker_id):
            continue
        try:
            rec = compute(item)
            atomic_write_json(item["path"], rec)
        except BaseException:
            q.release(item["key"])
            q.write_worker_status(worker_id, items=n, peak_gb=peak_rss_gb())
            raise
        q.mark_done(item["key"])
        n += 1
        q.write_worker_status(worker_id, items=n)
    q.write_worker_status(worker_id, items=n, peak_gb=peak_rss_gb())
    return n


# ------------------------------------------------------------------------------------------------ coordinator side
@dataclass
class PoolSettings:
    queue: QueueDir
    limits: HardwareLimits
    worker_module: str                                    # started as ``python -m <module> --queue-dir ... (parse_worker_args)``
    probe_path: Optional[Path] = None                     # where the measured peak RAM of one item is stored (reused on resume)
    probe_key: str = ""                                   # the stored measurement is reused only when it carries this key
    peak_fallback_gb: float = 2.0                         # used when the OS cannot report the peak RSS of the probe worker
    poll_s: float = 0.5
    deadline: Optional[float] = None                      # epoch seconds: no worker takes a new item after it
    pause_check: Optional[Callable[[], bool]] = None      # True = stop between items, keep everything done
    on_progress: Optional[Callable[[int, int], None]] = None      # (items done in this call, items of this call)
    log: Callable[[str], None] = field(default=lambda m: print(m, file=sys.stderr, flush=True))
    extra_pythonpath: List[str] = field(default_factory=list)
    coordinator_gb: float = DEFAULT_COORDINATOR_GB


def _spawn(s: PoolSettings, worker_id: str, cap_gb: float, threads: int, max_items: int = 0) -> subprocess.Popen:
    argv = [sys.executable, "-m", s.worker_module, "--queue-dir", str(s.queue.root), "--worker-id", worker_id, "--ram-cap-gb", f"{cap_gb:.3f}",
            "--threads", str(threads), "--deadline", f"{s.deadline or 0.0:.3f}", "--max-items", str(max_items)]
    env = thread_env(threads)
    # The project root goes LAST: an installed package (``pip install -e .``) or the user's own PYTHONPATH keeps priority; the root only makes
    # a plain checkout importable. The child inherits the working directory of the launcher.
    paths = [str(p) for p in s.extra_pythonpath] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []) + [str(PROJECT_ROOT)]
    env["PYTHONPATH"] = os.pathsep.join(paths)
    return subprocess.Popen(argv, env=env)


def _run_group(s: PoolSettings, procs: Dict[str, subprocess.Popen], total: int, base_done: int) -> Dict[str, Any]:
    """Wait for a group of workers. Returns {"memory": [ids], "paused": bool}; raises PoolError on a crash (after stopping the others)."""
    q = s.queue
    memory: List[str] = []
    paused = False
    alive = dict(procs)
    last = -1
    while alive:
        time.sleep(s.poll_s)
        if not paused and s.pause_check is not None and s.pause_check():
            paused = True
            q.request_stop()
            s.log("[pool] pause requested: workers finish their current item and stop")
        for wid, p in list(alive.items()):
            rc = p.poll()
            if rc is None:
                continue
            del alive[wid]
            q.release_unfinished_claims(wid)
            if rc == EXIT_MEMORY:
                memory.append(wid)
                q.request_stop()                                   # the others finish their current item; the pool is planned again
            elif rc != 0:
                q.request_stop()
                for other in alive.values():
                    other.terminate()
                for other in alive.values():
                    other.wait()
                q.release_unfinished_claims()
                raise PoolError(f"worker {wid} failed with exit code {rc}; its traceback is in the log above")
        n = q.n_done()
        if s.on_progress is not None and n != last:
            last = n
            s.on_progress(base_done + n, total)
    return {"memory": memory, "paused": paused}


def _read_probe(s: PoolSettings) -> Optional[float]:
    if s.probe_path is None or not Path(s.probe_path).exists():
        return None
    try:
        j = json.loads(Path(s.probe_path).read_text(encoding="utf-8"))
    except ValueError:
        return None
    return float(j["peak_gb"]) if j.get("key") == s.probe_key and j.get("peak_gb") else None


def run_pool(s: PoolSettings, items: List[Dict[str, Any]], spec: Dict[str, Any]) -> Dict[str, Any]:
    """Compute ``items`` with the planned number of worker processes. Returns ``{"done", "paused", "peak_gb", "rounds"}``."""
    q = s.queue
    total = len(items)
    q.reset(items, spec)
    lim = s.limits
    avail = max(0.1, lim.ram_max_gb - s.coordinator_gb)
    peak = _read_probe(s)
    base_done = 0
    if peak is not None:
        s.log(f"[pool] reusing the stored peak RAM of one item: {peak:.2f} GB ({Path(s.probe_path).name})")
    elif items:
        cap = max(0.1, int(avail * 10) / 10.0)
        s.log(f"[pool] measuring the RAM of one item with one worker ({lim.cpu_max_thread} threads, cap {cap:.1f} GB); the real plan starts after it")
        res = _run_group(s, {"p0": _spawn(s, "p0", cap, lim.cpu_max_thread, max_items=1)}, total, 0)
        if res["memory"]:
            raise PoolError(f"one item does not fit in ram_max_gb ({lim.ram_max_gb:g} GB, {cap:.1f} GB for the worker): raise ram_max_gb in config/hardware.yaml")
        peak = q.read_worker_status("p0").get("peak_gb") or s.peak_fallback_gb
        peak = float(peak)
        s.log(f"[pool] measured peak RAM of one item: {peak:.2f} GB")
        if s.probe_path is not None:
            atomic_write_json(s.probe_path, {"key": s.probe_key, "peak_gb": round(peak, 3), "measured_with_threads": lim.cpu_max_thread,
                                             "measured_at": time.strftime("%Y-%m-%d %H:%M:%S")})
        q.clear_stop()
        if res["paused"]:
            return {"done": q.n_done(), "paused": True, "peak_gb": peak, "rounds": 0}
    peak = float(peak or s.peak_fallback_gb)
    rounds = 0
    paused = False
    while True:
        remaining = total - q.n_done()
        if remaining <= 0:
            break
        plan = plan_workers(lim, peak, remaining, s.coordinator_gb)
        s.log(f"[pool] plan: {plan.describe()}  (budget: {lim.describe()})")
        q.clear_stop()
        procs = {f"w{rounds}_{i}": _spawn(s, f"w{rounds}_{i}", plan.ram_cap_per_worker_gb, plan.threads_per_worker) for i in range(plan.workers)}
        res = _run_group(s, procs, total, 0)
        rounds += 1
        paused = bool(res["paused"])
        if res["memory"] and not paused:
            if plan.workers <= 1:
                raise PoolError(f"one item needs more than {plan.ram_cap_per_worker_gb:.1f} GB (the whole ram_max_gb budget): raise ram_max_gb in config/hardware.yaml")
            peak = max(peak, plan.ram_cap_per_worker_gb)         # the item needed more than the cap: plan again with fewer, bigger workers
            s.log(f"[pool] RAM cap {plan.ram_cap_per_worker_gb:.1f} GB reached: the item goes back to the queue; planning again with {peak:.1f} GB per item")
            continue
        break
    return {"done": q.n_done(), "paused": paused, "peak_gb": peak, "rounds": rounds}
