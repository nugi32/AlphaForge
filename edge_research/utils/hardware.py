"""Global hardware budget (NOTES D-068): ``config/hardware.yaml`` -> how many items wait in the queue, how many run in parallel, how many threads each gets.

The file holds the AMOUNT OF RESOURCES THE PIPELINE MAY USE (not the PC specification), exactly three numbers:

    ram_max_gb      total RAM of ALL pipeline processes together
    cpu_max_cores   physical cores = maximum number of parallel worker processes
    cpu_max_thread  hardware threads, split between the parallel workers (BLAS / OpenMP threads)

``null`` means "detect this machine" (RAM: 75 %, cores / threads: all). A number above what the machine has is clamped with a warning.

The budget enters the pipeline config ONLY through :func:`hardware_overrides` (called by the launchers), never inside ``load_config``: tests and library
calls keep their old behaviour, and a run without the file (or with ``ALPHAFORGE_HARDWARE_CONFIG=off``) behaves exactly as before.
``hardware`` is not part of any stage fingerprint, so changing the budget never recomputes finished work.

This module imports only the standard library, yaml and (lazily) psutil: :func:`bootstrap_threads` must run BEFORE numpy is imported.
"""

from __future__ import annotations

import copy
import logging
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

log = logging.getLogger(__name__)

DEFAULT_HARDWARE_PATH = Path(__file__).resolve().parents[2] / "config" / "hardware.yaml"
ENV_HARDWARE_PATH = "ALPHAFORGE_HARDWARE_CONFIG"          # path of another hardware file, or "off" to ignore the budget for this command
HARDWARE_KEYS = ("ram_max_gb", "cpu_max_cores", "cpu_max_thread")
CONFIG_SECTION = "hardware"
SECTION_KEYS = set(HARDWARE_KEYS) | {"source"}

AUTO_RAM_FRACTION = 0.75                                   # ram_max_gb: null -> this share of the physical RAM
CLAMP_RAM_FRACTION = 0.95                                  # a ram_max_gb above the physical RAM is clamped to this share of it
WORKER_HEADROOM = 1.25                                     # a worker is planned for 1.25 x the measured peak RAM of one item
DEFAULT_COORDINATOR_GB = 0.5                               # RAM reserved for the coordinator process (it holds only the label index)

THREAD_ENV_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS")


# ------------------------------------------------------------------------------------------------ machine detection
def detect_threads() -> int:
    """Hardware threads this process may use (honours CPU affinity / container limits where the OS reports them)."""
    try:
        return max(1, len(os.sched_getaffinity(0)))            # type: ignore[attr-defined]
    except Exception:
        return max(1, os.cpu_count() or 1)


def detect_cores(threads: Optional[int] = None) -> int:
    """Physical cores (falls back to the thread count when the OS does not report them)."""
    t = int(threads) if threads else detect_threads()
    try:
        import psutil

        n = psutil.cpu_count(logical=False)
        if n:
            return max(1, min(int(n), t))
    except Exception:
        pass
    return t


def detect_ram_gb() -> Optional[float]:
    """Physical RAM in GB, or None when it cannot be read."""
    try:
        from edge_research.utils.memory import total_gb

        v = total_gb()
        if v:
            return float(v)
    except Exception:
        pass
    try:
        import psutil

        return psutil.virtual_memory().total / (1024.0 ** 3)
    except Exception:
        return None


def peak_rss_gb() -> Optional[float]:
    """Peak resident memory (GB) of THIS process since it started, or None when the OS does not report it."""
    try:
        import psutil

        info = psutil.Process().memory_info()
        peak = getattr(info, "peak_wset", None)                # Windows
        if peak:
            return float(peak) / (1024.0 ** 3)
    except Exception:
        pass
    try:
        import resource

        v = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return v / (1024.0 ** 3) if sys.platform == "darwin" else v / (1024.0 ** 2)      # macOS: bytes, Linux: KiB
    except Exception:
        return None


# ------------------------------------------------------------------------------------------------ limits
@dataclass(frozen=True)
class HardwareLimits:
    """The resolved budget: what the pipeline may use (all three numbers are concrete)."""

    ram_max_gb: float
    cpu_max_cores: int
    cpu_max_thread: int
    source: str = ""

    def describe(self) -> str:
        return f"RAM {self.ram_max_gb:g} GB, {self.cpu_max_cores} core(s), {self.cpu_max_thread} thread(s) [{self.source}]"


def hardware_path() -> Optional[Path]:
    """The hardware file in use: ``$ALPHAFORGE_HARDWARE_CONFIG`` (``off`` = none), else ``config/hardware.yaml`` when it exists."""
    env = os.environ.get(ENV_HARDWARE_PATH)
    if env is not None and env.strip():
        if env.strip().lower() in ("off", "none", "0", "false"):
            return None
        return Path(env)
    return DEFAULT_HARDWARE_PATH if DEFAULT_HARDWARE_PATH.exists() else None


def read_hardware_file(path: str | Path) -> Dict[str, Any]:
    """The three keys of a hardware file (missing key = ``None``) plus ``__source__``. An unknown key is an error (typo protection)."""
    p = Path(path)
    with open(p, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{p}: the hardware file must be a mapping with the keys {list(HARDWARE_KEYS)}")
    unknown = sorted(set(raw) - set(HARDWARE_KEYS))
    if unknown:
        raise ValueError(f"unknown hardware key(s) in {p}: {unknown}; the file takes only {list(HARDWARE_KEYS)}")
    out: Dict[str, Any] = {k: raw.get(k) for k in HARDWARE_KEYS}
    out["__source__"] = str(p)
    return out


def _num(name: str, v: Any) -> Optional[float]:
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"hardware.{name} must be a number or null, got {v!r}")
    if not v > 0:
        raise ValueError(f"hardware.{name} must be a positive number, got {v!r}")
    return float(v)


def _whole(name: str, v: Any) -> Optional[int]:
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"hardware.{name} must be a whole number or null, got {v!r}")
    if float(v) != int(v) or int(v) < 1:
        raise ValueError(f"hardware.{name} must be a whole number >= 1, got {v!r}")
    return int(v)


def resolve_limits(raw: Dict[str, Any], ram_max_gb: Optional[float] = None) -> HardwareLimits:
    """File values -> concrete limits: ``null`` is detected, values above the machine are clamped (with a warning).
    ``ram_max_gb`` (the CLI flag) replaces the file's RAM value."""
    ram = _num("ram_max_gb", ram_max_gb if ram_max_gb is not None else raw.get("ram_max_gb"))
    cores = _whole("cpu_max_cores", raw.get("cpu_max_cores"))
    threads = _whole("cpu_max_thread", raw.get("cpu_max_thread"))
    if cores is not None and threads is not None and cores > threads:
        raise ValueError(f"hardware.cpu_max_cores ({cores}) cannot exceed hardware.cpu_max_thread ({threads})")
    m_threads = detect_threads()
    m_cores = detect_cores(m_threads)
    smt = max(1, int(round(m_threads / max(1, m_cores))))      # threads per core of this machine (1 without SMT)
    if threads is None:
        threads = m_threads if cores is None else min(m_threads, cores * smt)
    elif threads > m_threads:
        log.warning("[hardware] cpu_max_thread %d exceeds the %d hardware threads of this machine; using %d", threads, m_threads, m_threads)
        threads = m_threads
    if cores is None:
        cores = min(m_cores, threads)
    elif cores > threads:
        log.warning("[hardware] cpu_max_cores %d exceeds the usable threads %d; using %d", cores, threads, threads)
        cores = threads
    phys = detect_ram_gb()
    if ram is None:
        if phys is None:
            raise ValueError("hardware.ram_max_gb is null but the physical RAM cannot be read on this system: set ram_max_gb in config/hardware.yaml")
        ram = round(phys * AUTO_RAM_FRACTION, 2)
    elif phys is not None and ram > phys * CLAMP_RAM_FRACTION:
        log.warning("[hardware] ram_max_gb %.1f exceeds the physical RAM (%.1f GB); using %.1f", ram, phys, phys * CLAMP_RAM_FRACTION)
        ram = round(phys * CLAMP_RAM_FRACTION, 2)
    return HardwareLimits(ram_max_gb=float(ram), cpu_max_cores=int(cores), cpu_max_thread=int(threads), source=str(raw.get("__source__", "")))


def hardware_overrides(path: Optional[str | Path] = None, ram_max_gb: Optional[float] = None) -> Optional[Dict[str, Any]]:
    """Config overrides carrying the resolved budget: ``resources.max_ram_gb`` (the RAM cap of the main process) and the ``hardware`` section
    (read by the parallel stages). None when no hardware file is in use."""
    p = Path(path) if path is not None else hardware_path()
    if p is None or not Path(p).exists():
        return None
    lim = resolve_limits(read_hardware_file(p), ram_max_gb)
    return {"resources": {"max_ram_gb": lim.ram_max_gb},
            CONFIG_SECTION: {"ram_max_gb": lim.ram_max_gb, "cpu_max_cores": lim.cpu_max_cores, "cpu_max_thread": lim.cpu_max_thread, "source": lim.source}}


def validate_hardware_section(cfg: Dict[str, Any]) -> None:
    """``hardware:`` section of a config (only present when a launcher merged the budget in). An unknown key is an error."""
    sec = cfg.get(CONFIG_SECTION)
    if sec is None:
        return
    if not isinstance(sec, dict):
        raise ValueError("hardware must be a mapping")
    unknown = sorted(set(sec) - SECTION_KEYS)
    if unknown:
        raise ValueError(f"unknown hardware settings: {unknown}")
    if _num("ram_max_gb", sec.get("ram_max_gb")) is None or _whole("cpu_max_cores", sec.get("cpu_max_cores")) is None or _whole("cpu_max_thread", sec.get("cpu_max_thread")) is None:
        raise ValueError("the resolved hardware section needs ram_max_gb, cpu_max_cores and cpu_max_thread (it is built by hardware_overrides())")
    if int(sec["cpu_max_cores"]) > int(sec["cpu_max_thread"]):
        raise ValueError("hardware.cpu_max_cores cannot exceed hardware.cpu_max_thread")


def limits_from_cfg(cfg: Dict[str, Any]) -> Optional[HardwareLimits]:
    """The budget of a config (or of an overrides dict from :func:`hardware_overrides`); None when no budget is configured."""
    sec = cfg.get(CONFIG_SECTION)
    if not sec:
        return None
    validate_hardware_section(cfg)
    return HardwareLimits(float(sec["ram_max_gb"]), int(sec["cpu_max_cores"]), int(sec["cpu_max_thread"]), str(sec.get("source", "")))


def merge_overrides(*parts: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Deep-merge override dicts; later ones win, None is skipped."""
    out: Dict[str, Any] = {}
    for part in parts:
        if not part:
            continue
        for k, v in part.items():
            if isinstance(v, dict) and isinstance(out.get(k), dict):
                out[k] = merge_overrides(out[k], v)
            else:
                out[k] = copy.deepcopy(v)
    return out


# ------------------------------------------------------------------------------------------------ threads
def thread_env(threads: int, base: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """Environment for a child process whose BLAS / OpenMP libraries may use ``threads`` threads."""
    env = dict(os.environ if base is None else base)
    for k in THREAD_ENV_VARS:
        env[k] = str(max(1, int(threads)))
    return env


def bootstrap_threads() -> Optional[HardwareLimits]:
    """Call BEFORE numpy is imported: sets the BLAS / OpenMP thread variables of this process (and so of every child) to ``cpu_max_thread``.
    A variable the user set by hand is kept. Never raises: a broken hardware file is reported by :func:`hardware_overrides` right after."""
    try:
        p = hardware_path()
        if p is None or not p.exists():
            return None
        lim = resolve_limits(read_hardware_file(p))
    except Exception:
        return None
    for k in THREAD_ENV_VARS:
        os.environ.setdefault(k, str(lim.cpu_max_thread))
    return lim


_POOL_LIMITS: Any = None          # keeps the threadpoolctl handle alive


def apply_thread_limits(threads: int) -> str:
    """Cap the BLAS / OpenMP threads of THIS process (numpy may already be loaded). Returns a short description for the log."""
    global _POOL_LIMITS
    n = max(1, int(threads))
    for k in THREAD_ENV_VARS:
        os.environ[k] = str(n)
    try:
        from threadpoolctl import threadpool_limits

        _POOL_LIMITS = threadpool_limits(limits=n)
        return f"BLAS / OpenMP threads limited to {n}"
    except Exception:
        return f"BLAS / OpenMP thread variables set to {n} (effective for libraries loaded afterwards and for child processes)"


# ------------------------------------------------------------------------------------------------ planner
@dataclass(frozen=True)
class WorkerPlan:
    """How the budget is spent on one batch of work items."""

    workers: int
    threads_per_worker: int
    ram_cap_per_worker_gb: float
    n_items: int
    limited_by: str                  # "items" | "cores" | "ram"

    def describe(self) -> str:
        return (f"{self.n_items} item(s) queued, {self.workers} parallel worker(s) x {self.threads_per_worker} thread(s), "
                f"{self.ram_cap_per_worker_gb:.1f} GB RAM cap each (limited by {self.limited_by})")


def _floor1(x: float) -> float:
    return int(x * 10.0 + 1e-9) / 10.0


def plan_workers(limits: HardwareLimits, peak_gb: float, n_items: int, coordinator_gb: float = DEFAULT_COORDINATOR_GB) -> WorkerPlan:
    """Spend the whole budget: as many workers as the cores, the RAM (each worker is planned for ``WORKER_HEADROOM`` x ``peak_gb``) and the number of
    items allow; the threads are divided over the workers (fewer workers = more threads each); the RAM left after the coordinator is divided equally,
    so the caps of all workers together never exceed ``ram_max_gb``. At least one worker, always: when one item does not fit, the worker's own guard decides."""
    avail = max(0.1, float(limits.ram_max_gb) - float(coordinator_gb))
    need = max(1e-6, float(peak_gb) * WORKER_HEADROOM)
    by_items = max(1, int(n_items))
    by_cores = max(1, int(limits.cpu_max_cores))
    by_ram = max(1, int(avail // need))
    workers = min(by_items, by_cores, by_ram)
    limited = "items" if workers == by_items and by_items <= min(by_cores, by_ram) else ("cores" if workers == by_cores and by_cores <= by_ram else "ram")
    return WorkerPlan(workers=workers, threads_per_worker=max(1, int(limits.cpu_max_thread) // workers),
                      ram_cap_per_worker_gb=max(0.1, _floor1(avail / workers)), n_items=int(n_items), limited_by=limited)
