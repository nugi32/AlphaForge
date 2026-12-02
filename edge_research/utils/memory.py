"""
Memory watchdog + release helpers (Linux, macOS and Windows).

WHY THIS EXISTS
---------------
The pipeline holds one boolean mask per candidate condition, plus the label
table, plus the full multi-million-row dataframe.  On M1 data that adds up to
many GB, and when the OS starts swapping the whole PC freezes long before
Python raises MemoryError.  This module gives the pipeline a cooperative
"circuit breaker": it raises ``MemoryBudgetExceeded`` (a MemoryError subclass)
while the machine is still responsive, so the run stops cleanly with a clear
message and the results already written to disk are preserved.

Every reader is optional and degrades to None: psutil when installed, then the
platform API (/proc on Linux, ctypes on Windows, sysctl on macOS).  A missing
measurement never raises; the guard simply skips that limit.

Nothing here changes any numerical result.
"""

from __future__ import annotations

import ctypes
import gc
import logging
import os
import sys
import threading
import time
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

_GB = 1024.0 ** 3


class MemoryBudgetExceeded(MemoryError):
    """Raised by MemoryGuard.check() when a configured limit is crossed."""


# ---------------------------------------------------------------------------------------------------------------- platform probes
class _MemStatusEx(ctypes.Structure):
    """Win32 MEMORYSTATUSEX (global memory)."""

    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


class _ProcessMemoryCounters(ctypes.Structure):
    """Win32 PROCESS_MEMORY_COUNTERS (per-process memory)."""

    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _windows_memory() -> Optional[tuple]:
    """(total_gb, available_gb) from GlobalMemoryStatusEx, or None off Windows."""
    if sys.platform != "win32":
        return None
    try:
        st = _MemStatusEx()
        st.dwLength = ctypes.sizeof(_MemStatusEx)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return None
        return st.ullTotalPhys / _GB, st.ullAvailPhys / _GB
    except Exception:
        return None


def _windows_rss_gb() -> Optional[float]:
    """This process' working set in GB (Win32 GetProcessMemoryInfo), or None."""
    if sys.platform != "win32":
        return None
    try:
        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
        kernel32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        handle = kernel32.GetCurrentProcess()
        if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return None
        return counters.WorkingSetSize / _GB
    except Exception:
        return None


def _proc_value(path: str, key: str) -> Optional[int]:
    try:
        with open(path) as f:
            for line in f:
                if line.startswith(key):
                    return int(line.split()[1]) * 1024
    except OSError:
        return None
    return None


def _macos_memory() -> Optional[tuple]:
    """(total_gb, available_gb) on macOS via sysctl + vm_stat, or None."""
    if sys.platform != "darwin":
        return None
    try:
        import subprocess

        total = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"]).decode().strip())
        vm = subprocess.check_output(["vm_stat"]).decode()
        page = 4096
        free = 0
        for line in vm.splitlines():
            if line.startswith(("Pages free", "Pages inactive", "Pages speculative")):
                free += int(line.split(":")[1].strip().rstrip("."))
        return total / _GB, free * page / _GB
    except Exception:
        return None


def rss_gb() -> Optional[float]:
    """Resident set size of this process in GB (None if unavailable)."""
    try:
        import psutil  # optional

        return psutil.Process(os.getpid()).memory_info().rss / _GB
    except Exception:
        pass
    if sys.platform == "win32":
        return _windows_rss_gb()
    vm = _proc_value("/proc/self/status", "VmRSS:")
    return None if vm is None else vm / _GB


def available_gb() -> Optional[float]:
    """System-wide memory that can be allocated without swapping, in GB."""
    try:
        import psutil  # optional

        return psutil.virtual_memory().available / _GB
    except Exception:
        pass
    if sys.platform == "win32":
        mem = _windows_memory()
        return None if mem is None else mem[1]
    mem = _macos_memory()
    if mem is not None:
        return mem[1]
    avail = _proc_value("/proc/meminfo", "MemAvailable:")
    return None if avail is None else avail / _GB


def total_gb() -> Optional[float]:
    """Total physical memory in GB (None if unavailable)."""
    try:
        import psutil  # optional

        return psutil.virtual_memory().total / _GB
    except Exception:
        pass
    if sys.platform == "win32":
        mem = _windows_memory()
        return None if mem is None else mem[0]
    mem = _macos_memory()
    if mem is not None:
        return mem[0]
    total = _proc_value("/proc/meminfo", "MemTotal:")
    return None if total is None else total / _GB


def _va_bytes() -> Optional[int]:
    """Virtual address space of this process in bytes (Linux VmSize; None elsewhere / on failure)."""
    if sys.platform != "linux":
        return None
    try:
        with open("/proc/self/status", "r") as fh:
            for line in fh:
                if line.startswith("VmSize:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def release_memory() -> None:
    """
    gc.collect() + hand freed heap pages back to the OS.

    Freed numpy arrays are often served from the malloc heap, not mmap, so
    without a trim the process RSS only ratchets upward across stages even
    though Python has released the objects.  Linux: glibc malloc_trim;
    Windows: EmptyWorkingSet; macOS: the collector only (the OS trims itself).
    """
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass
    if sys.platform == "win32":
        try:
            ctypes.windll.psapi.EmptyWorkingSet(ctypes.windll.kernel32.GetCurrentProcess())
        except Exception:
            pass


def log_memory(tag: str) -> None:
    r, a = rss_gb(), available_gb()
    parts = []
    if r is not None:
        parts.append(f"rss={r:.2f}GB")
    if a is not None:
        parts.append(f"system_available={a:.2f}GB")
    if parts:
        logger.info(f"[MEM] {tag}: " + " ".join(parts))


class MemoryGuard:
    """
    Parameters
    ----------
    max_rss_gb : float, optional
        Abort when this process' RSS exceeds this many GB.
    max_rss_fraction : float, optional
        When max_rss_gb is None, the cap is this fraction of the physical RAM
        (measured once at construction, so the number is stable for the run).
    min_free_gb : float, optional
        Abort when system-wide available memory drops below this many GB.
    min_interval_s : float
        check() is throttled so calling it inside hot loops is cheap.
    """

    def __init__(self, max_rss_gb: Optional[float] = None, min_free_gb: Optional[float] = 2.0,
                 min_interval_s: float = 1.0, max_rss_fraction: Optional[float] = None,
                 watchdog_interval_s: float = 0.5):
        self.max_rss_gb = None if max_rss_gb is None else float(max_rss_gb)
        if self.max_rss_gb is None and max_rss_fraction is not None:
            total = total_gb()
            if total is not None:
                self.max_rss_gb = float(max_rss_fraction) * total
        self.min_free_gb = None if min_free_gb is None else float(min_free_gb)
        self.min_interval_s = float(min_interval_s)
        self.watchdog_interval_s = float(watchdog_interval_s)
        self._last = 0.0
        self.last_rss_gb: Optional[float] = None
        self.last_available_gb: Optional[float] = None
        self._watch_flag = False                      # sticky: once the watchdog sees a breach, every later check() raises
        self._watch_stop = threading.Event()
        self._watch_thread: Optional[threading.Thread] = None
        self.rlimit_applied: Optional[int] = None     # RLIMIT_AS (bytes) when this process was capped (Linux)

    # ---- background watchdog ---------------------------------------------------------------------------------
    def start_watchdog(self) -> None:
        """Watch RSS / available memory CONTINUOUSLY (every ~0.5 s) from a daemon thread.

        The point checks above only run at 7 call sites; between two of them a single pandas/numpy step on M1 data
        can allocate many GB and get the process killed by the kernel OOM killer before the next check. The watchdog
        thread runs while the main thread is inside numpy/BLAS code (the GIL is released there), so breaches are seen
        within ~a second. A breach sets a sticky flag; the next check() raises MemoryBudgetExceeded. It does NOT
        preempt a huge in-flight allocation - pair it with the RLIMIT_AS cap (see :func:`apply_rlimit`), which makes
        an oversized malloc fail immediately instead of drawing the OOM killer.
        """
        if self._watch_thread is not None:
            return

        def _loop() -> None:
            while not self._watch_stop.wait(self.watchdog_interval_s):
                try:
                    if self.max_rss_gb is not None:
                        r = rss_gb()
                        self.last_rss_gb = r
                        if r is not None and r > self.max_rss_gb:
                            logger.warning(f"[MEM] watchdog: process RSS {r:.2f}GB exceeds the cap of {self.max_rss_gb:.2f}GB")
                            self._watch_flag = True
                    if self.min_free_gb is not None:
                        a = available_gb()
                        self.last_available_gb = a
                        if a is not None and a < self.min_free_gb:
                            logger.warning(f"[MEM] watchdog: system available {a:.2f}GB below the minimum of {self.min_free_gb:.2f}GB (rss={rss_gb()}GB)")
                            self._watch_flag = True
                except Exception:                                            # a broken probe must never kill the watcher
                    continue

        self._watch_thread = threading.Thread(target=_loop, name="mem-watchdog", daemon=True)
        self._watch_thread.start()

    def stop_watchdog(self) -> None:
        self._watch_stop.set()
        self._watch_thread = None

    def apply_rlimit(self, margin_gb: float = 4.0) -> Optional[int]:
        """Cap THIS process' address space (Linux only) so an oversized allocation fails with MemoryError instead of
        getting the whole machine OOM-killed. The cap is the RSS budget plus a margin for virtual reservations
        (thread stacks, allocator arenas) that are not RSS. No-op elsewhere or when the kernel refuses."""
        if sys.platform not in ("linux",):
            return None
        budget = self.budget_bytes
        if budget is None:
            return None
        try:
            import resource
            va_bytes = _va_bytes()
            cap = int(budget + float(margin_gb) * _GB)
            if va_bytes is not None and va_bytes >= cap:
                logger.warning(f"[MEM] rlimit skipped: address space already {va_bytes / _GB:.2f}GB >= cap {cap / _GB:.2f}GB")
                return None
            soft, hard = resource.getrlimit(resource.RLIMIT_AS)
            if hard not in (resource.RLIM_INFINITY, -1):
                cap = min(cap, hard)
            resource.setrlimit(resource.RLIMIT_AS, (cap, hard))
            self.rlimit_applied = cap
            logger.info(f"[MEM] RLIMIT_AS set to {cap / _GB:.2f}GB (budget {budget / _GB:.2f}GB + margin); oversized allocations now fail with MemoryError instead of the OOM killer")
            return cap
        except Exception as exc:
            logger.warning(f"[MEM] RLIMIT_AS not applied: {exc}")
            return None

    @property
    def budget_bytes(self) -> Optional[int]:
        """The RSS cap in bytes when one is configured (None = unlimited)."""
        return None if self.max_rss_gb is None else int(self.max_rss_gb * _GB)

    def check(self, tag: str = "", force: bool = False) -> None:
        if self._watch_flag:                                                     # the watchdog already saw a breach
            raise MemoryBudgetExceeded(
                f"Memory watchdog tripped (rss={self.last_rss_gb}GB, system_available={self.last_available_gb}GB, at: {tag}). "
                f"Stopping cleanly before the kernel OOM killer does it for us."
            )
        now = time.monotonic()
        if not force and (now - self._last) < self.min_interval_s:
            return
        self._last = now

        if self.max_rss_gb is not None:
            r = rss_gb()
            self.last_rss_gb = r
            if r is not None and r > self.max_rss_gb:
                release_memory()
                r = rss_gb()
                self.last_rss_gb = r
                if r is not None and r > self.max_rss_gb:
                    raise MemoryBudgetExceeded(
                        f"Process RSS {r:.2f}GB exceeds the cap of {self.max_rss_gb:.2f}GB "
                        f"(at: {tag}). Stopping cleanly before the PC starts swapping."
                    )
        if self.min_free_gb is not None:
            a = available_gb()
            self.last_available_gb = a
            if a is not None and a < self.min_free_gb:
                release_memory()
                a = available_gb()
                self.last_available_gb = a
                if a is not None and a < self.min_free_gb:
                    raise MemoryBudgetExceeded(
                        f"System available memory {a:.2f}GB is below the minimum of "
                        f"{self.min_free_gb:.2f}GB (process rss={rss_gb()}GB, at: {tag}). "
                        f"Stopping cleanly before the PC starts swapping."
                    )


_guard: Optional[MemoryGuard] = None


def set_guard(guard: Optional[MemoryGuard]) -> None:
    global _guard
    _guard = guard


def get_guard() -> Optional[MemoryGuard]:
    """The guard installed by the launcher (None = the pipeline runs unguarded)."""
    return _guard


def check_memory(tag: str = "", force: bool = False) -> None:
    """No-op unless a guard was installed with set_guard()."""
    if _guard is not None:
        _guard.check(tag, force=force)


# ---------------------------------------------------------------------------------------------------------------- config helpers
RESOURCE_DEFAULTS: Dict[str, Any] = {
    "max_ram_gb": None,          # hard per-process cap; None = max_ram_fraction of the physical RAM
    "max_ram_fraction": 0.75,
    "min_free_gb": 2.0,
    "mask_cache_bytes": 2_000_000_000,
    "tree_chunk_rows": 32_768,
    "isolated_jobs": False,
    "pause_file": None,          # pause sentinel path; None = <run_dir>/PAUSE (create it to stop the run at the next checkpoint)
    "rlimit_as": True,           # Linux: cap the process address space so an oversized allocation fails with MemoryError instead of the kernel OOM killer
}


def resource_settings(cfg: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The ``resources:`` section with the defaults filled in (unknown keys are errors)."""
    out = dict(RESOURCE_DEFAULTS)
    res = (cfg or {}).get("resources", {}) or {}
    unknown = sorted(set(res) - set(RESOURCE_DEFAULTS))
    if unknown:
        raise ValueError(f"unknown resources settings: {unknown}")
    if not isinstance(res.get("rlimit_as", True), bool):
        raise ValueError("resources.rlimit_as must be a bool (true = cap the process address space on Linux)")
    out.update(res)
    return out


def install_guard_from_config(cfg: Optional[Dict[str, Any]]) -> MemoryGuard:
    """Install the process-wide guard described by ``resources:`` and return it.

    Also starts the background RAM watchdog and (Linux, ``resources.rlimit_as``) caps the process address space so
    an oversized allocation raises MemoryError here instead of drawing the kernel OOM killer."""
    res = resource_settings(cfg)
    guard = MemoryGuard(max_rss_gb=res["max_ram_gb"], max_rss_fraction=res["max_ram_fraction"],
                        min_free_gb=res["min_free_gb"])
    if res.get("rlimit_as", True):
        guard.apply_rlimit()
    guard.start_watchdog()
    set_guard(guard)
    log_memory("guard installed")
    return guard


def effective_budget_bytes(cfg: Optional[Dict[str, Any]]) -> Optional[int]:
    """Bytes one process may use according to ``resources`` (None = unknown/unlimited)."""
    res = resource_settings(cfg)
    if res["max_ram_gb"] is not None:
        return int(float(res["max_ram_gb"]) * _GB)
    total = total_gb()
    return None if total is None else int(float(res["max_ram_fraction"]) * total * _GB)


def mask_cache_bytes(cfg: Optional[Dict[str, Any]], share: float = 0.25) -> int:
    """Byte cap for the dense atom-mask cache (an explicit value wins, else a share of the process budget)."""
    res = resource_settings(cfg)
    if res["mask_cache_bytes"] is not None:
        return max(1, int(res["mask_cache_bytes"]))
    budget = effective_budget_bytes(cfg)
    return max(1, int(share * budget)) if budget else 2_000_000_000
