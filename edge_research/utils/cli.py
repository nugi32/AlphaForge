"""Shared CLI helpers: load the config, install the memory guard, expose the RAM flags.

Every launcher script adds the same two flags, so the RAM budget can be raised or
lowered per run without editing ``config/default.yaml``:

    --max-ram-gb   hard per-process cap (default: resources.max_ram_fraction x physical RAM)
    --min-free-gb  stop the process when system-available memory drops below this (Linux / macOS / Windows)
"""

from __future__ import annotations

import argparse
import logging
import sys
from typing import Any, Dict, Optional

from edge_research.config import load_config
from edge_research.utils.memory import MemoryGuard, install_guard_from_config, release_memory, resource_settings, rss_gb


def add_memory_args(ap: argparse.ArgumentParser) -> None:
    """Add ``--max-ram-gb`` / ``--min-free-gb`` to a launcher parser."""
    ap.add_argument("--max-ram-gb", type=float, default=None,
                    help="hard per-process RAM cap in GB (default: resources.max_ram_gb, else resources.max_ram_fraction of the physical RAM)")
    ap.add_argument("--min-free-gb", type=float, default=None,
                    help="stop cleanly when system-available memory drops below this many GB (default: resources.min_free_gb)")


def memory_overrides(args: argparse.Namespace) -> Optional[Dict[str, Any]]:
    """The ``resources`` overrides implied by the CLI flags (None when neither is given)."""
    res: Dict[str, Any] = {}
    if getattr(args, "max_ram_gb", None) is not None:
        res["max_ram_gb"] = float(args.max_ram_gb)
    if getattr(args, "min_free_gb", None) is not None:
        res["min_free_gb"] = float(args.min_free_gb)
    return {"resources": res} if res else None


def load_guarded_config(path: Optional[str], args: Optional[argparse.Namespace] = None) -> Dict[str, Any]:
    """Load the config (with the CLI memory overrides) and install the matching guard."""
    if not logging.getLogger().handlers:                                       # surface INFO logs ([MEM], [screen], [null]) on the terminal
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S", stream=sys.stderr)
    cfg = load_config(path, memory_overrides(args) if args is not None else None)
    guard = install_guard_from_config(cfg)
    res = resource_settings(cfg)
    if guard.max_rss_gb is None:
        print(f"[memory] no RSS cap known (physical RAM unreadable); min_free_gb={res['min_free_gb']}", file=sys.stderr, flush=True)
    else:
        print(f"[memory] rss cap {guard.max_rss_gb:.1f}GB, min free {res['min_free_gb']}GB", file=sys.stderr, flush=True)
    return cfg


def finish_memory(ok: bool) -> None:
    """Release the heap at process exit so the next queued job starts from a clean slate."""
    from edge_research.utils.progress import shutdown as _progress_shutdown
    _progress_shutdown()                                                      # close the bar line before the final [memory] log
    release_memory()
    r = rss_gb()
    if r is not None:
        print(f"[memory] final rss {r:.2f}GB (ok={ok})", file=sys.stderr, flush=True)
