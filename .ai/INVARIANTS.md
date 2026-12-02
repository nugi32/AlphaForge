# Invariants: what a refactor or modification must not break

Distilled from `docs/NOTES.md` (ids in brackets; read the id's line for the reasoning) and from the code. Read this once per session before editing.

## Protected code
- Verbatim copies, never edit [D-002]: `ingestion/loader.py`, `ingestion/economic_calendar.py`, `utils/memory.py`, `utils/run_dir.py`, `checkpoint/*`, `known_at/tagging.py`. Extend through wrappers (`mql5_loader/` wraps the loader; `loader.repair_envelope` is the example).
- Package name stays `edge_research` [D-002]. Everything is written in English [D-001].
- NOTES.md is append-only; newest at the bottom; ids D-/G-/Q-.

## Leakage and data discipline
- Stages 3-9 read TRAIN rows only; tests destroy all non-train rows and require identical output [D-016, D-026]. Atom thresholds are train quantiles, masks are materialised on all rows [D-022].
- The holdout is read only inside the protocol of `validation/holdout.py`: `start` record in `manifest.json` BEFORE reading, results file created with mode `x` and made read-only, opened once [D-043]. Stage 10 reads validation rows only; stage 11 never touches the holdout [D-045].
- No look-ahead in any feature: `features/leakcheck.py` must stay green for every feature (spec 6.5). In the generated EA "shift 1 = last closed bar" [D-046].
- Chronological split with embargo, never shuffled (`splits.py`: embargo = max hold in bars + `embargo_margin_bars`); the null rotation uses the same embargo [D-034].

## One source of truth for money and exits
- `labels/costs.py` is the single cost model for the label table AND the engine. The engine reuses `labels.builder._Market` and `barrier_exit_bars` and has no cost or barrier maths of its own [D-012]; `tests/test_engine_vs_labels.py` checks net_R and hold trade by trade. Exit mechanics are shared with the label builder [D-037].
- Long pays the entry-bar spread, short pays the exit-bar spread; vectorised swap equals the old loop [D-005].
- Exit families: `T{N}` time stop, `B{tp}_{sl}_{H}` bar boundary (decision on the closed bar, fill at next open), `I{tp}_{sl}_{H}` intrabar RESEARCH mode (pessimistic SL first) [D-004, D-037, D-054]. Do not add an exit kind without updating label builder, engine, accounting and codegen refusal together.
- Commission and money maths assume deposit currency == quote currency [D-006].

## Search and statistics
- Atom thresholds are rounded to 6 significant digits BEFORE masks are built, so Python == MQL5 parity does not depend on float noise [D-019].
- NaN rows are False on both sides of a pair; NaN labels are zeroed on both sides of the matrix products via a per-label validity mask [D-020, D-023].
- Hits are judged on GROSS lift over the baseline, not net R [D-017]. Candidate episodes and lift clusters follow D-027, D-028.
- Null test: the ONLY difference between the real run and a replicate is a circular rotation of label rows inside the train segment [D-034]. Replicates run the FULL search including Engine B with the feature table [D-059]. `rule_flags` treats a missing calendar variant as UNKNOWN, not as flagged [D-060].
- The YAML key is `nulltest`, never `null` (parsed as None) [G-006].

## Fingerprints and resume
- Stage fingerprint = data hash + config sections + `STAGE_VERSIONS[stage]` [D-009]. Behaviour change in a stage -> bump its version string. New config key read by a stage -> add its section to `STAGE_SECTIONS` (`tests/test_candidates.py` references these tables; `tests/test_pipeline_and_splits.py` covers skip-by-fingerprint).
- `nulltest.SEARCH_VERSION` is folded into the null base fingerprint; bump it when the search procedure changes so stored replicates are never reused [D-059].
- Downstream stages also store the upstream fingerprint and skip only when both match [D-030].

## Config
- Per-run config is deep-merged over `config/default.yaml` (`config.load_config`). `engine`, `backtest`, `resources` validate keys: an unknown key is an error (typos).
- `config/MT5_TESTER/<SYMBOL>/<TF>.yaml` overrides ONLY `costs:` and `engine:` [D-058]. Default `costs` are 5-digit FX values and are wrong for gold / JPY / indices: use `--symbol/--timeframe`.
- Resource limits are per process; jobs run sequentially, each in its own child process (`utils/jobqueue.py`).

## Codegen (MQL5)
- Driven by DATA (`recipes`, `plan`), not string rewriting [D-046]. The generator REFUSES (`CodegenRefusal`, all reasons listed) what it cannot translate exactly; it never approximates [Q-008, Q-010, Q-012].
- Indicator handles are assumed from column names (`verified=False`, listed in the EA header and `plan.json`) [D-049]; `indicators._is_single_call` blocks code injection through config values: never relax it [G-016].
- The generated EA has NEVER been compiled or run in a tester: G9 parity is open [G-015]. `codegen/ea_sim.py` must stay independent of the vectorised engine (it is its cross-check) [D-047].
- Weekend-gap behaviour differs between research and EA by construction [D-048, Q-009].

## Python / pandas gotchas
- `np.array(x, copy=True)` before any in-place edit of `.to_numpy()` output (pandas 3 returns read-only views) [G-001].
- pandas >= 2 refuses `.at[...] = True` on a missing or float64 column: create the column with the right dtype first [CHECKPOINT 14, D-055].
- Parquet via pyarrow, feather fallback; `load_run_inputs` accepts both [G-011].
- Float32 feature table; comparisons use float64 of the stored values [D-019].

## Process rules of this project
- Code and tests in the same step; mutation harness (`scripts/dev_mutate_m*.py`) is part of milestone acceptance [D-035].
- Findings go into NOTES.md in the SAME session they are found [G-020].
- Generated indexes in `.ai/` come from `tools/ai_index.py`; never hand-edit files that start with the GENERATED header.
