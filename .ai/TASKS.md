# Task router: which files to open for which job

Open ONLY the row that matches. Source files are under `edge_research/` unless noted. Always also read `.ai/INVARIANTS.md` once per session.
After locating: `Grep` the symbol in `.ai/symbols/<package>.md`, then `Read` that line range. Tests listed are the narrowest set to point the owner at (confirm in `.ai/TESTS_MAP.md`).

| Job | Start here | Also check | Tests (owner runs) | Stage versions / sections to bump |
|---|---|---|---|---|
| New or changed feature from an indicator column | `features/registry.py` | `mql5_loader/schema.py` (exporter manifest), `mql5_loader/features.py`, `codegen/recipes.py` + `codegen/pyeval.py` (MQL5 recipe and Python reference), `codegen/indicators.py` (handle), `features/leakcheck.py` | `test_features.py`, `test_mql5_loader.py`, `test_codegen_m10.py` | `01_features` |
| Labels, costs, swap, spread | `labels/builder.py`, `labels/costs.py` | `mt5_backtest/engine.py` reuses them (never duplicate) | `test_labels.py`, `test_engine_vs_labels.py` | `02_labels`, and every downstream stage via the fingerprint chain |
| Exit kinds, barriers, engine rules | `mt5_backtest/engine.py` | `labels/builder.py` (`barrier_exit_bars`), `mt5_backtest/accounting.py`, `codegen/plan.py` (refusals) | `test_engine_m9.py`, `test_engine_vs_labels.py`, `test_backtest_m9.py` | `11_backtest`, `10_validation` |
| Backtest metrics, accounting, equity chart | `mt5_backtest/metrics.py`, `accounting.py`, `plots.py`, `backtest.py` | `docs/BACKTEST_CHART.md`, `config` section `backtest` | `test_backtest_m9.py`, `test_backtest_chart.py` | `11_backtest` |
| Data QA | `qa/ingest_qa.py` | `config` section `qa` | `test_qa.py`, `test_empty_run.py` | `00_data_qa` |
| Univariate go/no-go | `eda/univariate.py` | | `test_eda.py` | `03_eda` |
| Atoms | `atoms/atoms.py` (11 dependents: blast radius check first) | | `test_atoms.py` | `04_atoms` |
| Pair screen (depth 2), episodes | `discovery/pairs.py`, `discovery/episodes.py` | `discovery/report.py` | `test_discovery.py` | `05_discovery` |
| Depth 3-4, trees (Engine A/B) | `discovery/deep.py`, `discovery/trees.py` | `nulltest/null.py` (replicates run these too) | `test_deep_m11.py` | `05b_deep`, `09_null` (+ `SEARCH_VERSION`) |
| Candidate statistics, lift, dedup | `discovery/candidates.py` | | `test_candidates.py` | `06_candidates` |
| Soft filter mode (`--soft-filters`: warn instead of drop after the search) | `softfilter.py` | `discovery/candidates.py`, `filters.py`, `exits.py`, `validation/freeze.py`, `pipeline.py` (stage 10/11), `reporting/soft_warnings.py`, `utils/cli.py` | `test_softfilter.py` | `softfilters` section is added to the fingerprint only while enabled |
| Filters F2/F4/F6/F7/F8 | `discovery/filters.py` (491 LOC) | | `test_filters.py` | `07_filters` |
| Exit selection | `discovery/exits.py` | | `test_exits.py` | `08_exits` |
| Null test | `nulltest/null.py` | `SEARCH_VERSION`, `null_base_fingerprint` | `test_null.py` | `09_null` (+ `SEARCH_VERSION`) |
| Gates, freeze, holdout, walk-forward | `validation/gates.py`, `freeze.py`, `holdout.py`, `walkforward.py`, `rules.py` | holdout protocol D-043 | `test_validation_m8.py` | `10_validation` |
| MQL5 EA generator, parity | `codegen/plan.py` -> `recipes.py` -> `render.py`; `codegen/stage.py` | `codegen/lint.py`, `ea_sim.py`, `parity.py`, `mql_helpers.py` | `test_codegen_m10.py` | `12_ea` |
| Reports (RUN_SUMMARY) | `reporting/run_summary.py` | | `test_reporting_m12.py` | `13_report` |
| Single-CSV exporter mode | `mql5_loader/runner.py`, `loader.py`, `schema.py`, `integration.py` | `docs/MQL5_LOADER.md`, `config/mql5_loader.yaml`, `mql5/dataExporter.mq5` (by range) | `test_mql5_loader.py`, `test_synth_and_loader.py` | `00_data_qa`, `01_features` |
| Config keys, defaults, per-symbol tester config | `config.py`, `config/default.yaml` | `.ai/CONFIG_MAP.md` (who reads a section), `config/MT5_TESTER/_TEMPLATE.yaml` | `test_mt5_tester_configs.py` | the stages whose `STAGE_SECTIONS` include the section |
| RAM guard, queue, pause/resume, progress | `utils/jobqueue.py`, `utils/pause.py`, `utils/progress.py`, `utils/cli.py`, `checkpoint/` | `utils/memory.py` is VERBATIM: do not edit | `test_resources.py`, `test_pause_resume.py`, `test_progress_and_warn.py` | none (not a stage) |
| Stage wiring, fingerprints, resume | `pipeline.py` (`STAGE_VERSIONS`, `STAGE_SECTIONS`, `_downstream`, `run_stage_N`) | `.ai/PIPELINE.md` | `test_pipeline_and_splits.py`, `test_empty_run.py` | as the stage requires |
| Synthetic data / test worlds | `synth/generator.py`, `mql5_loader/sample.py`, `tests/conftest.py` | | `test_synth_and_loader.py` | none |
| CLI script | `scripts/<name>.py` (thin; real logic is in the package) | `.ai/PIPELINE.md` entry points | | none |

## Recipe: add a brand-new capability (owner rule: separate module, no change to main logic)
1. Create `edge_research/<area>/<new_module>.py` (English docstring; pure functions taking explicit inputs; no import of `pipeline`).
2. Config: add a NEW top-level section to `config/default.yaml` with `enabled: false`; read it through a function in the new module. Add the section to `STAGE_SECTIONS` only for stages that consume it.
3. Wire-in: prefer a new script or a new `run_stage_X` function in the new module that reads existing stage outputs from the run folder (like `reporting/run_summary.py`, a pure view). If `pipeline.py` must change, an additive call guarded by the flag; report the exact lines.
4. Tests: new `tests/test_<new_module>.py` using the small worlds of `tests/conftest.py` / `synth`; no dependency on a full pipeline run if avoidable.
5. `python tools/ai_index.py`; append a D- entry to `docs/NOTES.md`; zip.
