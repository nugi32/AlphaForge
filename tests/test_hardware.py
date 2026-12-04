"""Global hardware budget (NOTES D-068): config file, planner, queue protocol, config wiring.

Owner command: ``pytest tests/test_hardware.py -q``.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from edge_research.utils import hardware as hw
from edge_research.utils.parallel_queue import PoolError, PoolSettings, QueueDir, run_pool

TESTS_DIR = Path(__file__).resolve().parent


def _machine(monkeypatch, threads=32, cores=16, ram=64.0):
    """Pretend to be a bigger PC than the machine running the tests (the budget is clamped to the real machine)."""
    monkeypatch.setattr(hw, "detect_threads", lambda: threads)
    monkeypatch.setattr(hw, "detect_cores", lambda t=None: cores)
    monkeypatch.setattr(hw, "detect_ram_gb", lambda: ram)


def _write(tmp_path, text) -> Path:
    p = tmp_path / "hardware.yaml"
    p.write_text(text, encoding="utf-8")
    return p


# ------------------------------------------------------------------------------------------------ file + limits
def test_shipped_hardware_file_has_exactly_the_three_budget_keys():
    raw = hw.read_hardware_file(hw.DEFAULT_HARDWARE_PATH)
    assert set(raw) - {"__source__"} == set(hw.HARDWARE_KEYS) == {"ram_max_gb", "cpu_max_cores", "cpu_max_thread"}


def test_explicit_numbers_are_used_as_budget(tmp_path, monkeypatch):
    _machine(monkeypatch)
    lim = hw.resolve_limits(hw.read_hardware_file(_write(tmp_path, "ram_max_gb: 40\ncpu_max_cores: 10\ncpu_max_thread: 20\n")))
    assert (lim.ram_max_gb, lim.cpu_max_cores, lim.cpu_max_thread) == (40.0, 10, 20)


def test_null_values_are_auto_detected(tmp_path, monkeypatch):
    _machine(monkeypatch, threads=16, cores=8, ram=48.0)
    lim = hw.resolve_limits(hw.read_hardware_file(_write(tmp_path, "ram_max_gb: null\ncpu_max_cores: null\ncpu_max_thread: null\n")))
    assert (lim.ram_max_gb, lim.cpu_max_cores, lim.cpu_max_thread) == (36.0, 8, 16)


def test_cores_only_gives_the_matching_threads(tmp_path, monkeypatch):
    _machine(monkeypatch, threads=16, cores=8, ram=48.0)                      # SMT: 2 threads per core
    lim = hw.resolve_limits(hw.read_hardware_file(_write(tmp_path, "ram_max_gb: 20\ncpu_max_cores: 4\n")))
    assert (lim.cpu_max_cores, lim.cpu_max_thread) == (4, 8)


def test_values_above_the_machine_are_clamped(tmp_path, monkeypatch):
    _machine(monkeypatch, threads=8, cores=4, ram=16.0)
    lim = hw.resolve_limits(hw.read_hardware_file(_write(tmp_path, "ram_max_gb: 64\ncpu_max_cores: 12\ncpu_max_thread: 24\n")))
    assert lim.ram_max_gb == pytest.approx(15.2) and lim.cpu_max_thread == 8 and lim.cpu_max_cores == 8


def test_cli_ram_override_wins(tmp_path, monkeypatch):
    _machine(monkeypatch)
    ov = hw.hardware_overrides(_write(tmp_path, "ram_max_gb: 40\ncpu_max_cores: 2\ncpu_max_thread: 4\n"), ram_max_gb=12)
    assert ov["resources"]["max_ram_gb"] == 12 and ov["hardware"]["ram_max_gb"] == 12


@pytest.mark.parametrize("text,msg", [("ram_max_gb: 8\ncpu_cores: 2\n", "unknown hardware key"), ("ram_max_gb: -1\n", "positive"),
                                      ("cpu_max_cores: 2.5\n", "whole number"), ("ram_max_gb: abc\n", "number or null"),
                                      ("cpu_max_cores: 8\ncpu_max_thread: 4\nram_max_gb: 8\n", "cannot exceed")])
def test_bad_files_are_errors(tmp_path, monkeypatch, text, msg):
    _machine(monkeypatch, threads=64, cores=32, ram=256.0)
    with pytest.raises(ValueError, match=msg):
        hw.resolve_limits(hw.read_hardware_file(_write(tmp_path, text)))


def test_env_switch_disables_the_budget(monkeypatch):
    monkeypatch.setenv(hw.ENV_HARDWARE_PATH, "off")
    assert hw.hardware_path() is None and hw.hardware_overrides() is None


def test_bootstrap_threads_sets_variables_but_keeps_a_manual_value(tmp_path, monkeypatch):
    _machine(monkeypatch)
    monkeypatch.setenv(hw.ENV_HARDWARE_PATH, str(_write(tmp_path, "ram_max_gb: 8\ncpu_max_cores: 2\ncpu_max_thread: 6\n")))
    for k in hw.THREAD_ENV_VARS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    lim = hw.bootstrap_threads()
    import os
    assert lim.cpu_max_thread == 6 and os.environ["OMP_NUM_THREADS"] == "1" and os.environ["MKL_NUM_THREADS"] == "6"
    for k in hw.THREAD_ENV_VARS:                                               # monkeypatch restores what the call set
        monkeypatch.delenv(k, raising=False)


def test_config_wiring_is_explicit_not_global(tmp_path, monkeypatch):
    """load_config never reads the hardware file by itself; overrides carry it (so tests / library calls keep their old behaviour)."""
    from edge_research.config import load_config

    _machine(monkeypatch)
    assert load_config().get(hw.CONFIG_SECTION) is None
    ov = hw.hardware_overrides(_write(tmp_path, "ram_max_gb: 40\ncpu_max_cores: 2\ncpu_max_thread: 4\n"))
    cfg = load_config(overrides=ov)
    assert cfg["resources"]["max_ram_gb"] == 40 and hw.limits_from_cfg(cfg).cpu_max_thread == 4
    bad = {**cfg, hw.CONFIG_SECTION: {**cfg[hw.CONFIG_SECTION], "oops": 1}}
    with pytest.raises(ValueError, match="unknown hardware"):
        hw.validate_hardware_section(bad)


def test_merge_overrides_later_wins_and_none_is_skipped():
    assert hw.merge_overrides({"resources": {"a": 1, "b": 2}}, None, {"resources": {"b": 3}, "x": 1}) == {"resources": {"a": 1, "b": 3}, "x": 1}


# ------------------------------------------------------------------------------------------------ planner
L = hw.HardwareLimits(ram_max_gb=48, cpu_max_cores=8, cpu_max_thread=16, source="test")


def test_plan_uses_all_cores_and_threads_when_ram_allows():
    p = hw.plan_workers(L, peak_gb=3, n_items=100)
    assert (p.workers, p.threads_per_worker, p.limited_by) == (8, 2, "cores")


def test_plan_is_ram_bound_and_never_exceeds_the_budget():
    for peak in (1, 3, 6, 9, 12, 20, 40, 100):
        p = hw.plan_workers(L, peak_gb=peak, n_items=100, coordinator_gb=1.0)
        assert p.workers >= 1
        assert p.workers * p.ram_cap_per_worker_gb <= L.ram_max_gb - 1.0 + 1e-9          # caps sum inside the budget
        assert p.workers * p.threads_per_worker <= L.cpu_max_thread
        if p.workers > 1:
            assert p.workers * peak * hw.WORKER_HEADROOM <= L.ram_max_gb - 1.0 + 1e-9    # every worker's expected peak fits
    p = hw.plan_workers(L, peak_gb=12, n_items=100)
    assert (p.workers, p.threads_per_worker, p.limited_by) == (3, 5, "ram")              # fewer workers get the spare threads


def test_plan_never_starts_more_workers_than_items_and_always_at_least_one():
    assert hw.plan_workers(L, 3, 2).workers == 2 and hw.plan_workers(L, 3, 0).workers == 1
    assert hw.plan_workers(L, 500, 10).workers == 1                                       # does not fit: still one, the guard decides


def test_thread_env_sets_every_blas_variable():
    env = hw.thread_env(5, base={"PATH": "x"})
    assert all(env[k] == "5" for k in hw.THREAD_ENV_VARS) and env["PATH"] == "x"


def test_peak_rss_is_readable_here():
    v = hw.peak_rss_gb()
    assert v is None or v > 0


# ------------------------------------------------------------------------------------------------ queue protocol
def _items(tmp_path, n):
    d = tmp_path / "results"
    d.mkdir(exist_ok=True)
    return [{"key": f"k{i:03d}", "path": str(d / f"k{i:03d}.json")} for i in range(n)]


def _settings(tmp_path, cores=3, threads=6, ram=24.0, **kw):
    return PoolSettings(queue=QueueDir(tmp_path / "q"), limits=hw.HardwareLimits(ram, cores, threads, "t"), worker_module="_toy_pool_worker",
                        probe_path=tmp_path / "probe.json", probe_key="k1", peak_fallback_gb=1.0, poll_s=0.05, log=lambda m: None,
                        extra_pythonpath=[str(TESTS_DIR)], **kw)


def test_pool_computes_every_item_exactly_once_with_the_planned_threads(tmp_path):
    items = _items(tmp_path, 12)
    r = run_pool(_settings(tmp_path), items, {"sleep": 0.25})
    assert r["done"] == 12 and not r["paused"]
    recs = [json.loads(Path(it["path"]).read_text()) for it in items]
    assert [x["key"] for x in recs] == [it["key"] for it in items]
    assert len({x["worker"] for x in recs}) >= 2                       # parallel: more than one process did the work
    assert all(x["omp"] == str(x["threads"]) for x in recs)            # the child really got its thread limit through the environment
    assert json.loads((tmp_path / "probe.json").read_text())["key"] == "k1"      # the probe measurement is stored for the next resume


def test_stored_probe_is_reused_and_a_second_call_only_needs_the_pending_items(tmp_path):
    items = _items(tmp_path, 6)
    run_pool(_settings(tmp_path), items[:3], {"sleep": 0.01})
    probe_before = (tmp_path / "probe.json").read_text()
    r = run_pool(_settings(tmp_path), items[3:], {"sleep": 0.01})
    assert r["done"] == 3 and all(Path(it["path"]).exists() for it in items)
    assert (tmp_path / "probe.json").read_text() == probe_before        # not measured again


def test_memory_exit_returns_the_item_to_the_queue_and_replans(tmp_path):
    marker = tmp_path / "marker"
    marker.mkdir()
    items = _items(tmp_path, 8)
    r = run_pool(_settings(tmp_path), items, {"sleep": 0.02, "memory_fail_marker": str(marker), "memory_fail_keys": ["k002", "k005"]})
    assert r["done"] == 8 and r["rounds"] >= 2                          # both items were retried by another round of workers
    assert all(Path(it["path"]).exists() for it in items)


def test_a_non_memory_crash_stops_the_pool_with_a_clear_error(tmp_path):
    items = _items(tmp_path, 6)
    with pytest.raises(PoolError, match="exit code"):
        run_pool(_settings(tmp_path), items, {"sleep": 0.01, "crash_key": "k003"})


def test_pause_stops_between_items_and_keeps_finished_results(tmp_path):
    items = _items(tmp_path, 40)
    t0 = time.time()
    r = run_pool(_settings(tmp_path, pause_check=lambda: time.time() - t0 > 0.8), items, {"sleep": 0.2})
    assert r["paused"] and 0 < r["done"] < 40
    for it in items:                                                    # no half-written result file
        if Path(it["path"]).exists():
            json.loads(Path(it["path"]).read_text())
    assert not list(Path(items[0]["path"]).parent.glob("*.tmp*"))


def test_item_keys_must_be_unique(tmp_path):
    its = _items(tmp_path, 2)
    its[1]["key"] = its[0]["key"]
    with pytest.raises(ValueError, match="unique"):
        QueueDir(tmp_path / "q").reset(its, {})


def test_claims_are_exclusive_and_unfinished_claims_can_be_released(tmp_path):
    q = QueueDir(tmp_path / "q")
    q.reset(_items(tmp_path, 2), {})
    assert q.claim("k000", "a") and not q.claim("k000", "b")
    q.release_unfinished_claims("a")
    assert q.claim("k000", "b")
    q.mark_done("k000")
    assert not q.claim("k000", "c") and q.n_done() == 1
