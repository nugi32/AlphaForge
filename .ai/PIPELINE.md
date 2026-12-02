# Pipeline: stage -> code -> config -> outputs

Hand-written (stable facts only; line numbers live in `.ai/symbols/root.md`). Source of truth for versions and sections:
`pipeline.STAGE_VERSIONS` and `pipeline.STAGE_SECTIONS`. Stage numbering is the PROJECT's, not the spec's (NOTES D-032).

| Stage dir | Runner in `pipeline.py` | Implementing modules (`edge_research/`) | Config sections in the fingerprint | Main outputs |
|---|---|---|---|---|
| `00_data_qa` | `run_stages_0_2` | `qa/ingest_qa.py`, input via `ingestion/loader.py` (verbatim) or `mql5_loader/` | qa, data | `report.md` |
| `01_features` | `run_stages_0_2` | `features/registry.py`, `table.py`, `cluster.py`, `leakcheck.py` | features, data | feature table, `column_coverage.*` (mql5 mode) |
| `02_labels` | `run_stages_0_2` | `labels/builder.py`, `labels/costs.py` | labels, costs, data | label table (families T / B / I) |
| `03_eda` | `run_stage_3` | `eda/univariate.py` | eda + features, labels, costs, data | univariate go/no-go |
| `04_atoms` | `run_stage_4` | `atoms/atoms.py` | atoms + features, labels, data | atoms + bit-packed masks |
| `05_discovery` | `run_stage_5` | `discovery/pairs.py`, `episodes.py`, `report.py` | discovery + atoms, features, labels, costs, data | `survivors_pairs.parquet`, `screen_info.json`, `summary.md` |
| `05b_deep` | `run_stage_5b` | `discovery/deep.py` (Apriori depth 3-4), `discovery/trees.py` (Engine B) | deep + discovery chain | `survivors_deep.parquet`, `deep_info.json` |
| `06_candidates` | `run_stage_6` | `discovery/candidates.py` | candidates + deep chain | `candidates.parquet` |
| `07_filters` | `run_stage_7` | `discovery/filters.py` (F2, F4, F6, F7, F8, dedup) | filters + candidates chain | filtered candidates |
| `08_exits` | `run_stage_8` | `discovery/exits.py` | exits + filters chain | chosen exit per candidate |
| `09_null` | `run_stage_9` | `nulltest/null.py` | nulltest + deep, filters chain | `real.json`, one JSON per replicate, `null_info.json` |
| `10_validation` | `run_stage_10`, `run_holdout_stage` | `validation/freeze.py`, `gates.py`, `holdout.py`, `demo.py` | validation, engine, exits chain | `gates.md`, gate table, frozen rules (`rules.py`) |
| `11_backtest` | `run_stage_11` | `mt5_backtest/backtest.py`, `engine.py`, `accounting.py`, `metrics.py`, `plots.py` | engine, backtest, validation, costs, data | `<segment>/trades.csv`, `equity.csv`, `summary.json`, `report.md`, chart |
| `12_ea` | `run_stage_12` | `codegen/stage.py` -> `plan.py`, `recipes.py`, `indicators.py`, `render.py`, `lint.py` | codegen, engine, features, costs, data | `ER_<rule>.mq5`, `refused.json`, `REVIEW_CHECKLIST.md` |
| `13_report` | `run_stage_13` | `reporting/run_summary.py` (pure view, computes nothing) | reporting, validation, engine, costs, data | `RUN_SUMMARY.md`, `13_report/` |

## How a run is chained
- `run_stages_0_N` calls `run_stages_0_(N-1)` and then the stage runner, so `0_13` executes everything. `run_stages_0_6` goes through `0_5`, then `run_stage_5b`, then `run_stage_6`. `run_stages_0_13` returns early when stage 10 reports "waiting for the null test".
- Skip logic: `manifest.json` stores per-stage fingerprints = data hash + config SECTIONS (`STAGE_SECTIONS`) + `STAGE_VERSIONS[stage]`. Downstream stages (`_downstream`) also store the upstream fingerprint and are skipped only when both are unchanged.
- Stage 9 replicate files are reused while `nulltest.null_base_fingerprint` is unchanged (upstream fingerprint + seed + `SEARCH_VERSION`).
- Pause/resume: `utils/pause.py` sentinel, `checkpoint/` store; exit code 3 = paused. Queue: `utils/jobqueue.py` (one child process per job).

## Entry points (scripts are thin wrappers; logic is in the package)
- `scripts/run_mql5_pipeline.py` -> `mql5_loader/runner.py` (`audit` / `run` / `sample` / `status` / `pause`): single exporter CSV, derives settings from the file.
- `scripts/run_pipeline_queue.py` -> `utils/jobqueue.py`: sequential memory-bounded jobs, `--null-batches`, `--symbol/--timeframe` merges `config/MT5_TESTER/<SYMBOL>/<TF>.yaml`.
- `scripts/run_stages_0_N.py` (N = 2..11, 13): classic two-file mode (exporter CSV + spread CSV).
- `scripts/run_walkforward.py` -> `validation/walkforward.py`; `open_holdout.py` -> `validation/holdout.py`; `gen_ea.py` -> `codegen/stage.py`; `check_parity.py` -> `codegen/parity.py`; `run_backtest.py` -> `mt5_backtest/backtest.py`; `g11_demo.py` -> `validation/demo.py`; `make_synth.py` -> `synth/generator.py`.

## Shared building blocks (touch with the most care; see `.ai/DEPS.md`)
`utils/memory.py` (MemoryGuard; verbatim), `atoms/atoms.py` (Atom / AtomSet, 11 dependents), `labels/builder.py` (`_Market`, `barrier_exit_bars`, label table; also used by the engine), `labels/costs.py` (single cost model), `rules.py` (canonical rule JSON used by backtest, validation, codegen), `discovery/pairs.py`, `features/registry.py`, `config.py`, `splits.py`.
