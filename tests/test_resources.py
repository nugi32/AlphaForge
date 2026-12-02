"""Memory discipline: byte-bounded mask cache, bit-packed tree engine, sequential job queue, resources config.

These tests use plain arrays (no market data) so they stay fast; the numerical
truth of the tree engine is covered by test_deep_m11 on the synthetic world.
"""

import json

import numpy as np
import pytest

from edge_research.config import load_config
from edge_research.discovery.candidates import _MaskCache
from edge_research.discovery.trees import _grow, _grow_packed
from edge_research.utils.jobqueue import Job, null_batch_jobs, run_sequential
from edge_research.utils.memory import (MemoryGuard, available_gb, mask_cache_bytes, resource_settings, rss_gb,
                                        total_gb)


class _DummyAset:
    """Minimal stand-in for AtomSet: every atom is the same boolean mask."""

    def __init__(self, n: int):
        self.n = n

    def dense(self, atom_id: int, rows=None):
        m = np.ones(self.n, dtype=bool)
        return m if rows is None else m[rows]


def test_resource_settings_defaults_and_unknown_key():
    cfg = load_config()
    res = resource_settings(cfg)
    assert set(res) == {"max_ram_gb", "max_ram_fraction", "min_free_gb", "mask_cache_bytes", "tree_chunk_rows", "isolated_jobs", "pause_file", "rlimit_as"}
    assert res["pause_file"] is None and res["rlimit_as"] is True
    assert 0 < res["max_ram_fraction"] < 1 and res["tree_chunk_rows"] >= 1024
    with pytest.raises(ValueError):
        load_config(overrides={"resources": {"nope": 1}})
    bad = load_config()
    bad["resources"]["max_ram_fraction"] = 1.5
    from edge_research.config import validate_config
    with pytest.raises(ValueError):
        validate_config(bad)


def test_memory_probes_never_raise_and_guard_limits():
    for value in (rss_gb(), available_gb(), total_gb()):
        assert value is None or (isinstance(value, float) and value > 0)
    guard = MemoryGuard(max_rss_gb=10_000.0, min_free_gb=None)
    guard.check("test", force=True)                     # far below the cap: no raise
    tiny = MemoryGuard(max_rss_gb=1e-9, min_free_gb=None)
    if rss_gb() is not None:
        from edge_research.utils.memory import MemoryBudgetExceeded
        with pytest.raises(MemoryBudgetExceeded):
            tiny.check("test", force=True)


def test_mask_cache_is_bounded_by_bytes_not_by_a_mask_count():
    aset = _DummyAset(1000)                              # 1000-byte mask
    cache = _MaskCache(aset, slice(None), bytes_cap=2500)
    for atom in range(10):
        cache(atom)
    assert cache.stats()["bytes"] <= 2500 and cache.stats()["masks"] <= 2
    # a mask larger than the whole cache must not evict everything and then be kept anyway
    big = _MaskCache(_DummyAset(10_000), slice(None), bytes_cap=500)
    big(1)
    assert big.stats() == {"masks": 0.0, "bytes": 0.0}
    # legacy count cap still works (positional arguments used by older tests)
    legacy = _MaskCache(aset, slice(None), 3)
    for atom in range(10):
        legacy(atom)
    assert legacy.stats()["masks"] == 3


def test_mask_cache_bytes_follows_resources():
    cfg = load_config(overrides={"resources": {"mask_cache_bytes": 12345}})
    assert mask_cache_bytes(cfg) == 12345
    cfg2 = load_config(overrides={"resources": {"mask_cache_bytes": 5000}})
    cache = _MaskCache.from_config(_DummyAset(1000), slice(None), cfg2)
    for atom in range(10):
        cache(atom)
    assert cache.stats()["bytes"] <= 5000


def _leaf_set(leaves):
    return {(path, tuple(int(x) for x in idx)) for path, idx in leaves}


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_grow_packed_matches_the_dense_grow(seed):
    rng = np.random.default_rng(seed)
    n, k = 500, 12
    yv = rng.normal(0.0, 1.0, n)
    sq = yv * yv
    dense = rng.random((k, n)) < 0.5
    M = dense.astype(np.float32)
    packed = np.stack([np.packbits(row) for row in dense])
    allowed = np.arange(k)
    a, b = [], []
    _grow(yv, sq, M, np.arange(n), 0, 3, 20, (), a)
    _grow_packed(yv, sq, packed, allowed, np.arange(n), 0, 3, 20, (), b, 64)
    assert _leaf_set(a) == _leaf_set(b)


def test_grow_packed_is_chunk_invariant():
    rng = np.random.default_rng(7)
    n, k = 800, 8
    yv = rng.normal(0.0, 1.0, n)
    sq = yv * yv
    dense = rng.random((k, n)) < 0.5
    packed = np.stack([np.packbits(row) for row in dense])
    one, two = [], []
    _grow_packed(yv, sq, packed, np.arange(k), np.arange(n), 0, 3, 30, (), one, 1_000_000)
    _grow_packed(yv, sq, packed, np.arange(k), np.arange(n), 0, 3, 30, (), two, 37)
    assert _leaf_set(one) == _leaf_set(two)


def test_queue_runs_jobs_sequentially_in_child_processes():
    jobs = [Job(target="json.dumps", kwargs={"obj": [1, 2, 3]}, name="first"),
            Job(target="json.dumps", kwargs={"obj": [1, 2]}, name="second")]
    out = run_sequential(jobs, echo=lambda *_: None)
    assert [r["name"] for r in out] == ["first", "second"]          # order preserved: strictly sequential
    assert [r["status"] for r in out] == ["ok", "ok"] and out[0]["result"] == "[1, 2, 3]" and out[1]["result"] == "[1, 2]"


def test_queue_stops_on_a_failed_job_unless_told_otherwise():
    bad = Job(target="edge_research.config.load_config", kwargs={"path": 123}, name="bad")   # not a path: the child errors
    good = Job(target="json.dumps", kwargs={"obj": [1]}, name="good")
    out = run_sequential([bad, good], echo=lambda *_: None)
    assert len(out) == 1 and out[0]["status"] == "error"
    out2 = run_sequential([bad, good], echo=lambda *_: None, continue_on_error=True)
    assert [r["status"] for r in out2] == ["error", "ok"]


def test_null_batch_jobs_split_the_replicates_and_share_the_run_folder():
    jobs = null_batch_jobs("data/x.csv", "output/run1", through=13, batches=4, config=None, symbol="EURUSD")
    assert len(jobs) == 4 and all(j.target == "edge_research.utils.jobqueue.run_pipeline_batch" for j in jobs)
    assert [j.kwargs["batch_index"] for j in jobs] == [0, 1, 2, 3]
    assert all(j.kwargs["run_dir"] == "output/run1" and j.kwargs["batches"] == 4 for j in jobs)
    with pytest.raises(ValueError):
        null_batch_jobs("d.csv", "o", through=7, batches=2)


def test_job_serialises_and_rejects_unknown_keys():
    j = Job(target="json.dumps", kwargs={"obj": [1]}, name="n", config="c.yaml", overrides={"resources": {"max_ram_gb": 8}})
    assert Job.from_dict(json.loads(json.dumps(j.to_dict()))) == j
    with pytest.raises(ValueError):
        Job.from_dict({"target": "json.dumps", "wat": 1})
