"""Backtest the frozen rules of a canonical rule file on a finished run (train / val / all; the holdout is opened only by the validation stage). Example:
python scripts/run_backtest.py --run output/run1 --rules output/run1/rules.json --segment val --spread-csv data/synth_edge_spread.csv
With per-market overrides: --symbol EURUSD --timeframe H1 (merges config/MT5_TESTER/EURUSD/H1.yaml: costs, engine and backtest/chart settings of that pair).
Outputs: <run>/11_backtest/<segment>/trades.csv, equity.csv, by_year.csv, by_month.csv, summary.json, report.md, equity_balance.png (equity + balance chart)
"""

import argparse
import json

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))        # run from a checkout without `pip install -e .`

from edge_research.utils.cli import add_memory_args, finish_memory, load_guarded_config
from edge_research.config import symbol_config
from edge_research.pipeline import run_backtest_stage


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", required=True)
    ap.add_argument("--rules", required=True)
    ap.add_argument("--segment", default="val", choices=["train", "val", "all"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--spread-csv", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--symbol", default=None, help="merge config/MT5_TESTER/<SYMBOL>/<TF>.yaml (costs / engine) before running")
    ap.add_argument("--timeframe", default=None, help="e.g. H1; required together with --symbol")
    add_memory_args(ap)
    a = ap.parse_args()
    cfg = load_guarded_config(a.config, a)
    if a.symbol or a.timeframe:
        if not (a.symbol and a.timeframe):
            ap.error("--symbol and --timeframe must be given together")
        cfg = symbol_config(cfg, a.symbol, a.timeframe)
        cfg = {**cfg, "backtest": {**(cfg.get("backtest") or {}), "symbol": a.symbol.upper()}}
        cfg["data"] = {**cfg["data"], "timeframe": a.timeframe.upper()}
    res = run_backtest_stage(a.run, cfg, a.rules, a.segment, a.spread_csv, a.out)
    print(json.dumps({k: v for k, v in res.summary.items() if not isinstance(v, dict)}, indent=2, default=float))
    print(f"report: {res.files['report']}\nchart:  {res.files['chart']}")
    finish_memory(True)


if __name__ == "__main__":
    main()
