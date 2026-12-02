"""The per-pair / per-timeframe tester configs (config/MT5_TESTER/<SYMBOL>/<TF>.yaml).

Every file must parse, may only override costs / engine / backtest, and the merge into the global config
must actually change the costs the backtest (and the labels) use. Design 18.
"""
from pathlib import Path

import yaml

import edge_research.config as cfgmod
from edge_research.config import DEFAULT_CONFIG_PATH, load_config, symbol_config

ROOT = DEFAULT_CONFIG_PATH.parent / "MT5_TESTER"
ALLOWED = {"costs", "engine", "backtest"}


def _pair_dirs():
    return sorted(d for d in ROOT.iterdir() if d.is_dir() and not d.name.startswith("_"))


def test_every_symbol_has_the_standard_timeframes():
    for d in _pair_dirs():
        files = {f.stem for f in d.glob("*.yaml")}
        assert {"M1", "M15", "H1", "D1"} <= files, f"{d.name} is missing {sorted({'M1', 'M15', 'H1', 'D1'} - files)}"


def test_every_override_file_parses_and_only_touches_costs_engine_backtest():
    for d in _pair_dirs():
        for f in sorted(d.glob("*.yaml")):
            over = yaml.safe_load(f.read_text(encoding="utf-8"))
            assert isinstance(over, dict) and over, f"{f} is empty"
            bad = set(over) - ALLOWED
            assert not bad, f"{f} overrides disallowed sections: {sorted(bad)}"
            assert isinstance(over.get("costs", {}).get("point", 0.00001), (int, float)), f"{f}: costs.point must be a number"


def test_missing_pair_file_means_no_override():
    assert cfgmod.tester_overrides("NOSUCHPAIR", "H1") == {}


def test_xauusd_costs_differ_from_the_global_defaults():
    """The whole point of the per-pair files: gold is 2 digits / contract 100, the global default is a 5-digit FX pair."""
    cfg = load_config()
    merged = symbol_config(cfg, "XAUUSD", "M1")
    assert merged["costs"]["point"] == 0.01 and cfg["costs"]["point"] != 0.01
    assert merged["costs"]["contract_size"] == 100 and cfg["costs"]["contract_size"] != 100


def test_timeframe_flag_selects_the_right_file(tmp_path, monkeypatch):
    """--timeframe M1 must read <SYMBOL>/M1.yaml, not the global data.timeframe (H1)."""
    base = tmp_path / "MT5_TESTER" / "TESTXYZ"
    base.mkdir(parents=True)
    (base / "M1.yaml").write_text("costs:\n  fixed_spread_points: 77\n", encoding="utf-8")
    (base / "H1.yaml").write_text("costs:\n  fixed_spread_points: 12\n", encoding="utf-8")
    cfg = load_config()
    assert symbol_config(cfg, "TESTXYZ", "M1", base_dir=tmp_path)["costs"]["fixed_spread_points"] == 77
    assert symbol_config(cfg, "TESTXYZ", "H1", base_dir=tmp_path)["costs"]["fixed_spread_points"] == 12
