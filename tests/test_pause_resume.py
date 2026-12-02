"""Pause / resume: pause sentinel stops the pipeline at stage boundaries and between null replicates; --resume continues.

Resume was already built in (per-stage manifest fingerprints + one JSON per null replicate); the pause tests here
verify that a run can be stopped cleanly at any checkpoint and that re-running the same command picks up where it
stopped without recomputing finished work.
"""

import json

import pytest

from edge_research.pipeline import PipelinePaused, run_stages_0_2
from edge_research.nulltest.null import run_null
from edge_research.utils.jobqueue import Job, run_pipeline_batch, run_sequential
from edge_research.utils.pause import clear_pause, pause_file_for, pause_requested, progress_line, request_pause, run_progress
from test_null import _ncfg
from test_discovery import _world


@pytest.fixture(scope="module")
def world():
    aset, lab, tr = _world(1, 12000, True)
    return aset, lab, tr


# ---------------------------------------------------------------- sentinel helpers
def test_sentinel_create_request_clear(tmp_path):
    run = tmp_path / "r"
    assert not pause_requested(run)
    request_pause(run)
    assert pause_requested(run)
    assert pause_file_for(run).exists() and (run / "PAUSE").exists()
    assert clear_pause(run) is True and clear_pause(run) is False
    assert not pause_requested(run)


def test_custom_sentinel_path_from_config(tmp_path):
    cfg = {"resources": {"pause_file": str(tmp_path / "custom.flag")}}
    assert pause_file_for(tmp_path / "r", cfg) == tmp_path / "custom.flag"
    (tmp_path / "custom.flag").write_text("x", encoding="utf-8")
    assert pause_requested(tmp_path / "r", cfg)


def test_progress_reports_stages_and_replicates(tmp_path):
    run = tmp_path / "r"
    prog = run_progress(run)
    assert prog["stages_done"] == {} and prog["null_replicates_done"] == 0 and not prog["pause_requested"]
    run.mkdir()
    (run / "manifest.json").write_text(json.dumps({"stages": {"00_data_qa": {"status": "done"}, "01_features": {"status": "done"}}, "data_hash": "d", "seed": 1}), encoding="utf-8")
    rep = run / "09_null" / "replicates"
    rep.mkdir(parents=True)
    (rep / "random_0000.json").write_text("{}", encoding="utf-8")
    request_pause(run)
    prog = run_progress(run)
    assert prog["stages_done"] == {"00_data_qa": "done", "01_features": "done"} and prog["null_replicates_done"] == 1
    assert prog["pause_requested"] and "PAUSE REQUEST PENDING" in progress_line(prog)


# ---------------------------------------------------------------- pipeline checkpoints
def test_pipeline_pauses_before_stage_0_without_touching_the_csv(tmp_path):
    run, cfg = tmp_path / "run", {"resources": {}}
    request_pause(run)
    with pytest.raises(PipelinePaused) as e:
        run_stages_0_2("whatever.csv", run, cfg)
    assert e.value.stage == "00_data_qa" and pause_file_for(run).exists()
    clear_pause(run)


def test_pipeline_pauses_at_the_first_checkpoint_with_nothing_recomputed(tmp_path):
    """A sentinel pending at start stops the run at the FIRST checkpoint, before any work: even a stage whose
    outputs are already on disk is not re-entered. (A sentinel created while the run is ACTIVE takes effect at the
    next boundary - covered between null replicates by the run_null tests above, same checkpoint mechanism.)"""
    run = tmp_path / "run"
    (run / "00_data_qa").mkdir(parents=True)
    (run / "manifest.json").write_text(json.dumps({"stages": {"00_data_qa": {"fingerprint": "x", "status": "done"}}}), encoding="utf-8")
    request_pause(run)
    with pytest.raises(PipelinePaused) as e:
        run_stages_0_2("no_such_file.csv", run, {"resources": {}, "qa": {"min_time_parse_fraction": 0.99}, "data": {"timeframe": "H1"}})
    assert e.value.stage == "00_data_qa" and (run / "00_data_qa").exists() and len(list((run / "00_data_qa").iterdir())) == 0


# ---------------------------------------------------------------- null test pauses between replicates
def test_null_pauses_between_replicates_and_resumes(world, tmp_path):
    aset, lab, tr = world
    cfg = _ncfg(replicates=3, variants=["random"])
    out = tmp_path / "n"
    request_pause(out.parent)
    r1 = run_null(aset, lab, cfg, tr, out, "fp")
    assert not r1["complete"] and r1["paused"] and r1["n_computed"] == 0 and r1["n_done"] == 0       # the real statistic is computed, no replicate is
    assert (out / "replicates" / "real.json").exists()
    clear_pause(out.parent)
    r2 = run_null(aset, lab, cfg, tr, out, "fp")
    assert r2["complete"] and not r2["paused"] and r2["n_computed"] == 3 and r2["n_done"] == 3       # resumed where it stopped
    r3 = run_null(aset, lab, cfg, tr, out, "fp")
    assert r3["n_computed"] == 0 and r3["complete"]                                                  # idempotent


def test_null_pause_midway_keeps_finished_replicates(world, tmp_path):
    aset, lab, tr = world
    cfg = _ncfg(replicates=4, variants=["random"])
    out = tmp_path / "n"
    r1 = run_null(aset, lab, cfg, tr, out, "fp", max_replicates_this_call=2)
    assert not r1["complete"] and r1["n_computed"] == 2
    request_pause(out.parent)
    r2 = run_null(aset, lab, cfg, tr, out, "fp")
    assert r2["paused"] and not r2["complete"] and r2["n_done"] == 2                                 # the 2 finished replicates are kept, nothing new is computed
    clear_pause(out.parent)
    r3 = run_null(aset, lab, cfg, tr, out, "fp")
    assert r3["complete"] and r3["n_computed"] == 2 and r3["n_done"] == 4


# ---------------------------------------------------------------- queue: pause between jobs, resume from the state file
def _probe_job(name, payload):
    return Job(target="json.dumps", kwargs={"obj": payload, "separators": (",", ":")}, name=name)


def test_queue_pauses_between_jobs_and_resumes(tmp_path):
    pause_file = tmp_path / "PAUSE"
    state = tmp_path / "queue_state.json"
    request_pause(tmp_path)
    out = run_sequential([_probe_job("a", [1]), _probe_job("b", [2])], echo=lambda *_: None, pause_file=pause_file, state_file=state)
    assert [r["status"] for r in out] == ["paused"] and "sentinel" in out[0]["error"]                 # nothing was started
    clear_pause(tmp_path)
    out2 = run_sequential([_probe_job("a", [1]), _probe_job("b", [2])], echo=lambda *_: None, pause_file=pause_file, state_file=state)
    assert [r["status"] for r in out2] == ["ok", "ok"]
    assert state.exists()
    out3 = run_sequential([_probe_job("a", [1]), _probe_job("b", [2])], echo=lambda *_: None, pause_file=pause_file, state_file=state, resume=True)
    assert all(r.get("skipped") for r in out3)                                                        # both recorded ok -> skipped


def test_queue_child_reports_paused_when_the_sentinel_appears(tmp_path):
    """run_pipeline_batch: the child reports status "paused" when its pipeline stopped at a replicate boundary because of the sentinel."""
    import edge_research.config as cfgmod
    import edge_research.pipeline as pl

    calls = []

    def fake_runner(csv_path, run_dir, cfg, symbol, spread_csv, take):
        calls.append(take)
        return {"status": "partial", "null_complete": False, "g1_pass": None}                          # what run_stages_0_9 returns after a mid-null pause

    orig_load, orig_run = cfgmod.load_config, pl.run_stages_0_9
    cfgmod.load_config = lambda *a, **k: {"nulltest": {"replicates": 8, "variants": ["random", "calendar"]}, "resources": {}}
    pl.run_stages_0_9 = fake_runner
    request_pause(tmp_path / "run")
    try:
        res = run_pipeline_batch("x.csv", str(tmp_path / "run"), through=9, batches=2, batch_index=0)
    finally:
        cfgmod.load_config, pl.run_stages_0_9 = orig_load, orig_run
    assert res["status"] == "paused" and res["pipeline"]["null_complete"] is False


def test_run_pipeline_batch_counts_replicates_times_variants(monkeypatch):
    """The batch planner must budget one replicate file per (variant, rep): with 2 variants, N batches cover 2 x replicates files."""
    import edge_research.config as cfgmod
    import edge_research.pipeline as pl

    calls = []

    def fake_runner(csv_path, run_dir, cfg, symbol, spread_csv, take):
        calls.append(take)
        return {"status": "ran", "null_complete": True, "g1_pass": True}

    monkeypatch.setattr(cfgmod, "load_config", lambda *a, **k: {"nulltest": {"replicates": 100, "variants": ["random", "calendar"]}, "resources": {}})
    monkeypatch.setattr(pl, "run_stages_0_9", fake_runner)
    for batch_index in range(4):
        res = run_pipeline_batch("x.csv", "out", through=9, batches=4, batch_index=batch_index)
        assert res["status"] == "ran"
    assert calls == [50, 50, 50, 200] and calls[3] >= 200 - sum(calls[:3])                            # 100 replicates x 2 variants; the LAST batch is uncapped so one pass always completes


# ---------------------------------------------------------------- RAM watchdog / rlimit / queue waits for RAM (anti-OOM-killer)
def test_watchdog_trips_even_without_a_checkpoint(monkeypatch):
    """The background thread sees the breach within ~a second even when the main thread never calls check()."""
    import edge_research.utils.memory as M
    monkeypatch.setattr(M, "available_gb", lambda: 0.10)                     # pretend the machine is nearly full
    guard = M.MemoryGuard(max_rss_gb=None, min_free_gb=1.0, watchdog_interval_s=0.05)
    guard.start_watchdog()
    try:
        import time as _t
        _t.sleep(0.4)                                                        # watchdog_interval 0.05s -> several sweeps
        guard._last = 0.0                                                    # defeat the 1 s throttle
        with pytest.raises(M.MemoryBudgetExceeded, match="watchdog"):
            guard.check("test")
        with pytest.raises(M.MemoryBudgetExceeded):                          # sticky: stays tripped
            guard.check("test again", force=True)
    finally:
        guard.stop_watchdog()


def test_rlimit_makes_oversized_allocation_fail_instead_of_oom_kill(monkeypatch):
    """Linux only: a cap just above the current address space makes a huge malloc raise MemoryError (not SIGKILL)."""
    import sys
    import edge_research.utils.memory as M
    if sys.platform != "linux":
        pytest.skip("RLIMIT_AS is Linux-only")
    va = M._va_bytes()
    assert va is not None
    budget_gb = (va / M._GB) + 0.05                                          # cap = current VA + 50 MB head-room
    guard = M.MemoryGuard(max_rss_gb=budget_gb)
    import resource
    saved = resource.getrlimit(resource.RLIMIT_AS)
    cap = guard.apply_rlimit(margin_gb=0.0)
    try:
        assert cap is not None and guard.rlimit_applied == cap
        with pytest.raises(MemoryError):
            _ = bytearray(int(0.5 * M._GB))                                  # 500 MB must fail, not be allocated
    finally:
        resource.setrlimit(resource.RLIMIT_AS, saved)                        # restore so later tests are unaffected


def test_queue_waits_for_free_ram_before_starting_a_job(monkeypatch, tmp_path):
    """The queue polls instead of starting into a nearly full machine."""
    import edge_research.utils.jobqueue as Q

    class _Rising:                                                           # low for the first N reads, then free - NEVER exhausts
        def __init__(self, low: float, high: float, low_reads: int = 2) -> None:
            self.low, self.high, self.left = low, high, low_reads

        def __call__(self) -> float:
            if self.left > 0:
                self.left -= 1
                return self.low
            return self.high

    readings = _Rising(0.3, 12.0)
    monkeypatch.setattr("edge_research.utils.memory.available_gb", readings)
    lines = []
    ok = Q.wait_for_free_memory(2.0, timeout_s=60, poll_s=0.01, echo=lines.append)
    assert ok is True and any("waiting for RAM" in l for l in lines) and any("free again" in l for l in lines)


def test_queue_waits_time_out_and_start_anyway(monkeypatch):
    import edge_research.utils.jobqueue as Q
    monkeypatch.setattr("edge_research.utils.memory.available_gb", lambda: 0.3)
    lines = []
    ok = Q.wait_for_free_memory(2.0, timeout_s=0.03, poll_s=0.01, echo=lines.append)
    assert ok is False and any("starting the next job anyway" in l for l in lines)


def test_rlimit_config_key_is_known():
    from edge_research.config import load_config
    from edge_research.utils.memory import resource_settings
    assert resource_settings(load_config())["rlimit_as"] is True
    with pytest.raises(ValueError):
        load_config(overrides={"resources": {"rlimit_as": "yes"}})           # must be a bool


def test_queue_prints_live_progress_while_a_job_runs(monkeypatch, tmp_path):
    """The parent watcher prints a [progress] bar line while a long child runs, not only after it exits."""
    import edge_research.utils.jobqueue as Q

    monkeypatch.setattr(Q, "_progress_line", lambda run_dir: "BAR(5)")
    # a ~0.5 s child without project code: wait_for_free_memory polls until its timeout (min_free_gb is unreachable here)
    jobs = [Job(target="edge_research.utils.jobqueue.wait_for_free_memory",
                kwargs={"min_free_gb": 1.0e9, "timeout_s": 0.5, "poll_s": 0.05}, name="slow")]
    lines = []
    out = run_sequential(jobs, echo=lines.append, progress_dir=tmp_path, progress_every_s=0.05)
    assert out[0]["status"] == "ok"
    bars = [l for l in lines if l.startswith("[progress]")]
    assert any("BAR(5)" in l for l in bars), lines                                  # pre-echo, watcher ticks, post-echo all match
