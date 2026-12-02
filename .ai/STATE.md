# Project state digest (as of CHECKPOINT 14; the file `CHECKPOINT.md` is the source of truth)

Refresh this file when the status board of `CHECKPOINT.md` changes. `README.md` "Status" paragraph is OUTDATED (says stages 0-9); trust this file and `CHECKPOINT.md`.

## Done in code
- Stages 00-13 exist: QA, features (64 stationary features + MQL5 recipes), labels (T / B / intrabar I families, catastrophic layer), univariate EDA, atoms, depth-2 pair screen, depth 3-4 (Apriori) + Engine B (trees), candidates, filters F2/F4/F6/F7/F8, exit selection, null test over the whole search, validation gates G1-G8 (+ holdout protocol, G10 machinery), engine backtest, outer walk-forward, MQL5 EA generator with parity harness, RUN_SUMMARY reporting.
- MQL5 loader mode (single exporter CSV, 108 columns, coverage audit, envelope repair): NOTES D-061..D-066.
- Per-symbol tester config `config/MT5_TESTER/<SYMBOL>/<TF>.yaml` (costs + engine): D-058.

## Not verified / open
- Checkpoint 14: fixes applied after the first `pytest -q` on the owner's machine; a FRESH full `pytest -q` is still pending (G-018). `.pytest_cache/lastfailed` is from before those fixes: ignore it.
- Mutation harnesses `scripts/dev_mutate_m11.py`, `dev_mutate_m12.py` not yet run; close survivors with new assertions.
- The generated EA was never compiled or run in the Strategy Tester: gate G9 open (G-015). Intrabar-exit and condition-exit rules are refused by the generator (Q-008, Q-010).
- Holdout has NOT been opened on any run. G11 (demo forward) needs a live demo account (offline half exists).
- Open decisions: Q-003 (stop on NO_GO), Q-005 (ordinal time atoms `<=`/`>` for hour), Q-006, Q-007, Q-009 (weekend holds), Q-010, Q-011 (catastrophic stop needs 1-minute OHLC or tick mode), Q-012, Q-013.
- Real exporter data findings so far: envelope buffer bug (D-063), spread 0 = unknown (D-065), `news_*` columns all-NaN when the calendar CSV was not loaded in the tester (see `result2.md`, do not read in full).

## Next steps (from CHECKPOINT "Next step")
1. Owner: `pip install -e .[dev]`, `pytest -q`, then `dev_mutate_m11.py` / `dev_mutate_m12.py`.
2. Owner: run on REAL data, read `00_data_qa/report.md`, `10_validation/gates.md`, `walkforward/summary.md`; generate EAs, compile in MetaEditor and send the compiler messages (G-015), then `scripts/check_parity.py`.
3. Without MetaTrader: M10b (generator support for refused feature classes, only if real accepted rules need them) or other milestones.
