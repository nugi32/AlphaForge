# Per-symbol / per-timeframe tester overrides (design 18)

One global `costs:` block is not enough for real markets: spread, commission and swap differ per symbol, and the
tester mode is fixed per market. This folder holds ONE file per symbol and timeframe:

    config/MT5_TESTER/<SYMBOL>/<TF>.yaml      e.g. config/MT5_TESTER/EURUSD/H1.yaml

A file may set ONLY the `costs:`, `engine:` and `backtest:` sections; everything else stays global. The file is deep-merged over
`config/default.yaml` (+ any `--config`) wherever the config is loaded with a market context:

    python scripts/run_backtest.py --run output/run1 --rules output/run1/rules.json --symbol EURUSD --timeframe H1

A missing file means "no override" — the global costs are used. Example file:

```yaml
costs:
  point: 0.00001
  digits: 5
  fixed_spread_points: 7        # typical EURUSD spread in points; a spread CSV still wins when given
  slippage_points: 1
  commission_per_lot_per_side: 3.5
  swap_long_per_lot: -8.3
  swap_short_per_lot: 3.1
  swap_rollover_hour: 0
  swap_triple_weekday: 2        # Wednesday

engine:
  fidelity: open_prices_only    # the ONLY supported value; the parity contract is built on it
  no_weekend_hold: true
```

`engine.fidelity` (default `open_prices_only`) records the Strategy Tester mode the whole pipeline assumes; any other
value is rejected at config load and by `engine_settings`.

## Backtest output per pair: `backtest:` section

Every backtest run (stage 11 of the pipeline, `scripts/run_backtest.py`, `scripts/run_mql5_pipeline.py run --through 11`) writes, per segment
(`<run>/11_backtest/<segment>/`): `trades.csv`, `equity.csv`, `by_year.csv`, `by_month.csv`, `summary.json`, `report.md` and
**`equity_balance.png`** (equity + balance chart with an equity drawdown panel; `report.md` embeds it).

The per-pair file controls it:

```yaml
backtest:
  segments: [train, val]      # train | val | all (the holdout is opened only by the validation stage)
  account_currency: USD       # label of the money axis
  chart:
    enabled: true             # false = no PNG
    filename: equity_balance.png
    dpi: 150
    width: 14.0
    height: 8.0
    drawdown_panel: true
    crop_to_trades: true      # cut the flat stretch before the first entry / after the last exit
    stats_box: true
```

`_TEMPLATE.yaml` is a commented copy of all keys; copy it to `<SYMBOL>/<TF>.yaml`. The EURUSD / GBPUSD / XAUUSD files are EXAMPLES: replace the numbers with the
specification of YOUR broker. The runner puts the symbol into the chart title automatically (from the exporter file name).

Every symbol folder currently holds M1 / M15 / H1 / D1. The M1 files were copied from the pair's H1 file: costs that belong to the
INSTRUMENT (point, digits, contract_size, commission, swap) are identical across timeframes — check and adjust
`fixed_spread_points` if your broker quotes a different typical M1 spread. The queue applies these files too, when it is
started with `--symbol <SYMBOL> --timeframe <TF>` (scripts/run_pipeline_queue.py stages ...).

## Ready-made pair configs (pip_value / spread_pips convention)

The following per-symbol files already exist for `M15`, `H1` and `D1` (the same cost numbers for all three timeframes;
copy one to another `<TF>.yaml` if you run additional timeframes):

| Symbol | pip_value | spread_pips | point | fixed_spread_points | spread in price |
|--------|-----------|-------------|-------|---------------------|-----------------|
| XAUUSD | 0.01      | 30.0        | 0.01    | 30 | $0.30 |
| EURUSD | 0.0001    | 0.1         | 0.00001 | 1  | 0.00001 |
| GBPUSD | 0.0001    | 0.9         | 0.00001 | 9  | 0.00009 |
| USDJPY | 0.01      | 0.7         | 0.001   | 7  | 0.007 |
| AUDUSD | 0.0001    | 0.8         | 0.00001 | 8  | 0.00008 |
| USDCAD | 0.0001    | 1.2         | 0.00001 | 12 | 0.00012 |
| NZDUSD | 0.0001    | 1.3         | 0.00001 | 13 | 0.00013 |
| EURJPY | 0.01      | 1.0         | 0.001   | 10 | 0.010 |
| GBPJPY | 0.01      | 1.8         | 0.001   | 18 | 0.018 |
| XAGUSD | 0.01      | 2.5         | 0.001   | 25 | $0.025 |

Conversion convention (one line): `fixed_spread_points = spread_pips * pip_value / point`, with `pip_value` = the value
of one pip in price for that instrument (0.0001 for 5-digit FX, 0.01 for 3-digit JPY pairs and metals quoted to 2 digits).
For XAUUSD the pip and the point are both 0.01, so `spread_pips = fixed_spread_points`; for all other pairs above
`fixed_spread_points = spread_pips * 10`.

XAUUSD and EURUSD use exactly the values requested (`pip_value: 0.01, spread_pips: 30.0` and
`pip_value: 0.0001, spread_pips: 0.1`); the EURUSD cost profile is a raw-spread account, so most of its cost is the
`commission_per_lot_per_side: 3.5` — check that against your account type. The remaining pairs carry broker-typical
EXAMPLE numbers (spread, commission, swap, slippage); verify each against Market Watch -> Specification before
trusting any backtest. All of these files pass the `costs/engine/backtest`-only override check in
`edge_research.config.tester_overrides`.
