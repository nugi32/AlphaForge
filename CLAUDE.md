# AlphaForge / edge-research-v2: working guide for AI agents

Outcome-first search for trading rules from MT5 indicator exports (Python package `edge_research`, ~21k LOC, 15 stages, MQL5 EA generator).
This file is loaded every session, so it is short on purpose. Details live in `.ai/` and are read ON DEMAND.

## Owner rules (always apply)
1. Write everything in English: code, comments, docstrings, docs, tests, config, commit messages.
2. Do NOT run the pipeline (`scripts/run_*`, `run_mql5_pipeline.py`, queue, walk-forward). The owner runs it. Static reading, editing and `python tools/ai_index.py` are fine. Do not run tests unless asked; give the exact narrow command instead (`pytest tests/test_x.py -q`).
3. New features go in NEW modules. Do not change the logic of existing pipeline code. If a hook in `pipeline.py` is unavoidable, make it additive, default OFF behind a config flag, and tell the owner the exact lines.
4. Deliver results as a zip of the changed project (all changed and new files, original layout).
5. Direct, delivery-focused answers. No recap of steps.

## Token-saving protocol (this is how to work fast WITHOUT lowering quality)
Never read the whole repo, `docs/NOTES.md` (52 KB), `CHECKPOINT.md` (24 KB), `pipeline.py` (52 KB) or a test file from top to bottom.
1. **Locate**: `.ai/TASKS.md` (task -> files) then `.ai/MAP.md`. Find a symbol with `Grep` in `.ai/symbols/<package>.md` (line ranges) or in the source.
2. **Read narrowly**: `Read file offset=<start> limit=<end-start+1>` for ONE function or class. Read the WHOLE function you will edit, plus its callers' call lines.
3. **Check blast radius BEFORE editing a signature or return shape**: `.ai/DEPS.md` (used by) and `Grep` the symbol name over `edge_research scripts tests`.
4. **Check constraints**: `.ai/INVARIANTS.md` (one page; read once per session when editing) and `.ai/NOTES_BY_MODULE.md` -> look the ids up in `.ai/NOTES_INDEX.md` -> read only those lines of `docs/NOTES.md`.
5. **Find the tests**: `.ai/TESTS_MAP.md`. Read only the tests of the symbol you touch (Grep the test name in `.ai/symbols/tests.md`, read that range).
6. **Edit with small `Edit` calls**, never rewrite whole files. Add a test next to the change (project rule: code and tests in the same step).
7. **Refresh the index** after adding, moving or renaming files/functions: `python tools/ai_index.py` (static, ~1 s). `--check` shows staleness.
8. **Record**: new decisions are appended to `docs/NOTES.md` (next ids: D-067, G-021, Q-014) and a status line in `CHECKPOINT.md` only when a milestone changes. Update `.ai/STATE.md` if the status board changes.
Delegate wide searches ("who uses X", "where is Y computed") to a read-only search subagent so the file dumps stay out of the main context.

## Do not read (noise; large or stale)
`result.md`, `result2.md` (pasted terminal logs), `.pytest_cache/` (stale failures from before the checkpoint-14 fixes), `config/MT5_TESTER/<SYMBOL>/<TF>.yaml` (40 near-identical files: read `_TEMPLATE.yaml` plus the one file you need), `mql5/dataExporter.mq5` (61 KB: use `edge_research/mql5_loader/schema.py`, the manifest of its 108 columns, or Grep + range), `output/` and `data/` (run results and CSVs can be huge: list first, open only `summary.md`, `report.md`, `*_info.json`, `manifest.json`).

## Layout (details: `.ai/MAP.md`)
- `edge_research/pipeline.py`: stage runners `run_stage_N` + `run_stages_0_N`, fingerprints (`STAGE_VERSIONS`, `STAGE_SECTIONS`). Stage -> module table: `.ai/PIPELINE.md`.
- Stage modules: `qa`, `features`, `labels`, `eda`, `atoms`, `discovery` (pairs, deep, trees, candidates, filters, exits), `nulltest`, `validation`, `mt5_backtest`, `codegen`, `reporting`.
- Infrastructure: `config.py` (+ `config/default.yaml`, per-symbol `config/MT5_TESTER/`), `rules.py` (canonical frozen rule file), `splits.py`, `checkpoint/`, `utils/` (memory guard, queue, pause, progress), `mql5_loader/` (single-CSV exporter mode), `ingestion/`, `known_at/`.
- `scripts/` = thin CLIs; `tests/` = 26 files, one per milestone/area; `scripts/dev_mutate_m*.py` = mutation harnesses (milestone acceptance).

## Hard invariants (full list with ids: `.ai/INVARIANTS.md`)
- Verbatim modules, never edit (D-002): `ingestion/loader.py`, `ingestion/economic_calendar.py`, `utils/memory.py`, `utils/run_dir.py`, `checkpoint/*`, `known_at/tagging.py`.
- Stages 3-9 read TRAIN rows only; the holdout is opened once, only through `validation/holdout.py`.
- Cost and exit mechanics have ONE source (`labels/costs.py`, `labels/builder.py`); the engine reuses them. Never duplicate cost or barrier maths.
- Changed a stage's behaviour -> bump its entry in `pipeline.STAGE_VERSIONS`. New config key that affects a stage -> its section must be in `pipeline.STAGE_SECTIONS`. Otherwise stale outputs are silently reused.
- The MQL5 generator refuses what it cannot translate exactly; it never approximates.

## Commands for the OWNER (give these, do not run them)
`pip install -e .[dev]` | `pytest tests/<file>.py -q` | `pytest -q` (full suite, slow) | `python scripts/dev_mutate_m12.py` (mutation check) | `python tools/ai_index.py`.
