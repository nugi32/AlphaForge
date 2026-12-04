# Edge Research V2

Outcome-first search for trading rules from MT5 indicator exports. The pipeline measures the NET trade result (in ATR units,
with the real exit rule and full costs) from the first stage on, instead of filtering on proxies.

Everything in this repository is written in English. The unchanged ingestion loader (`edge_research/ingestion/loader.py`) reads the CSV
produced by `dataExporter.mq5`.

## Status
Stages 0-9 are implemented and tested: data QA, feature table (64 stationary features with MT5 recipes), label table (time-stop and
bar-boundary exit families, long and short, gross and cost separated), univariate go/no-go, atoms, exhaustive atom-pair screen, and candidate
filters with dedup (exact episode statistics, lift over parents, Jaccard clustering), time-stability / plateau / cost-stress filters, exit selection on a smoothed surface, and a null test of the whole search by label rotation. Stage 10 (validation gates, holdout protocol), stage 11 (engine backtest), the outer walk-forward, and M10 (stage 12: MQL5 generator with a refuse-rather-than-approximate rule, an EA model checked against the engine, and the parity harness for gate G9) are implemented; the generated EA has NOT been compiled or run in a Strategy Tester yet (no MetaTrader in the development sandbox). See `CHECKPOINT.md` for the exact state and the next step.

## Quick start
```bash
pip install -e .[dev]
pytest -q
python scripts/make_synth.py --out data/synth_edge.csv --bars 30000 --edge
python scripts/run_stages_0_9.py --csv data/synth_edge.csv --spread-csv data/synth_edge_spread.csv --out output/run1


python scripts/run_mql5_pipeline.py audit --csv data/EURUSD/EURUSD_D1.csv
python scripts/run_mql5_pipeline.py run   --csv data/EURUSD/EURUSD_D1.csv --out output/eurusd_d1 --through 2


python scripts/run_mql5_pipeline.py run \
  --csv data/EURUSD/EURUSD_H1.csv \
  --out output/eurusd_H1 \
  --through 13

  python scripts/run_mql5_pipeline.py run \
  --csv data/EURUSD/EURUSD_H1.csv \
  --out output/eurusd_H1 \
  --through 13

    python scripts/run_mql5_pipeline.py run \
  --csv data/EURUSD/EURUSD_M1.csv \
  --out output/eurusd_M1 \
  --through 13
```
Validation (stage 10, holdout stays closed), engine backtest of accepted rules (stage 11), outer walk-forward, and the one-time holdout opening:
`python scripts/run_stages_0_10.py ...` / `run_stages_0_11.py ...` / `run_walkforward.py --csv ... --run output/run1` / `open_holdout.py --run output/run1 --yes-i-will-not-tune-after-this`.

Real data: `python scripts/run_stages_0_9.py --csv path/to/export.csv --spread-csv path/to/spread.csv --config my.yaml --out output/run1`
and read `output/run1/00_data_qa/report.md` before anything else.

MQL5 EAs for the accepted rules and their parity checks (stage 12, design 16):
`python scripts/gen_ea.py --run output/run1` -> `output/run1/12_ea/ER_<rule>.mq5`, `refused.json`, `REVIEW_CHECKLIST.md`; compile in MetaEditor, run the tester,
then `python scripts/check_parity.py --run output/run1 --rule R02441 --features ER_R02441_features.csv --trades ER_R02441_trades.csv`.

## Memory discipline (limited RAM, e.g. 48 GB)

The pipeline is CPU-bound and single-process: the RAM problem is one stage holding several large
arrays at once, not many workers running in parallel. Three layers keep the peak bounded without
reducing the CPU work:

* `resources.max_ram_gb` / `max_ram_fraction` / `min_free_gb` — a `MemoryGuard` installed by every
  launcher (Linux, macOS, **Windows** through ctypes; psutil is used when installed). A stage that
  would cross the cap stops cleanly with a message and the finished stages stay on disk.
* `resources.mask_cache_bytes` — the dense atom-mask cache is bounded by BYTES (the old
  `candidates.cache_atoms` was a mask COUNT), and a single mask larger than the cache is not kept.
* the tree engine no longer builds the (splits x rows) float32 matrix: membership is bit-packed and
  each node reads only its own rows in chunks (`resources.tree_chunk_rows`).

### Global hardware budget (`config/hardware.yaml`)

One file tells the pipeline how much of THIS PC it may use. It is the only file to edit when you move to another machine, and it holds
the **amount of resources the pipeline may use**, not the specification of the PC:

```yaml
ram_max_gb: 40        # total RAM of all pipeline processes together
cpu_max_cores: 10     # physical cores = maximum number of parallel worker processes
cpu_max_thread: 20    # hardware threads, divided over the parallel workers
```

`null` = detect the machine (RAM: 75 %, cores / threads: all). The pipeline spends exactly that budget: the null test (stage 9, the long
part) measures the RAM of one replicate once, then runs as many replicates in parallel as the RAM, the cores and the number of items allow, with
the threads divided over the workers; if a worker reaches its RAM cap the work is planned again with fewer, bigger workers. A run is resumable
and pausable as before, and the results are identical to a serial run (`python scripts/compare_null_runs.py output/ref output/par`).

```bash
python scripts/run_pipeline_queue.py stages --csv data/EURUSD/EURUSD_H1.csv --out output/run1 --through 13 --symbol EURUSD --timeframe H1  --soft-filters --resume
python scripts/run_mql5_pipeline.py run --csv data/EURUSD/EURUSD_H1.csv --out output/run1 --through 13 --soft-filters
```

`--null-batches` is automatic (1 job, parallel inside) when the file exists; `--max-ram-gb` still overrides `ram_max_gb` for one run, and
`ALPHAFORGE_HARDWARE_CONFIG=off` ignores the file for one command. Details: NOTES D-068.

For the "queue" behaviour you asked for, run jobs strictly one at a time, each in its own child
process, so the RAM of a job is returned to the OS before the next job starts:

```bash
python scripts/run_pipeline_queue.py stages --csv data/EURUSD_H1_export.csv --out output/run1 \
    --through 13 --null-batches 4 --max-ram-gb 32 --min-free-gb 8 --symbol EURUSD --timeframe H1
python scripts/run_pipeline_queue.py jobs --jobs jobs/eurusd_h1.json
```

`--symbol` / `--timeframe` merge `config/MT5_TESTER/<SYMBOL>/<TF>.yaml` (the costs / engine / backtest of that pair
and timeframe) into every batch — without them the queue uses only the global `config/default.yaml` costs, which are
5-digit FX defaults and wrong for gold, JPY pairs, indices, etc.

`--null-batches N` splits the stage-9 null test into N sequential jobs on the same run folder; the
finished replicates are kept and the stages before the null test are skipped by their fingerprints.
CPU time is the same (the same search and the same number of replicates); only the peak RAM falls.

Live progress: every queue child inherits this terminal for its logs (they are no longer captured until
the job ends). While a long job runs you will see `[MEM]` from the RAM watchdog, `[screen] tile i/n`
from the stage-5 coarse screen (every ~10 s), `[null] variant rep/R (total k/N) S=...` after EVERY null
replicate (with the cumulative total across variants), and a queue-level bar

    [progress] null replicates [####----------------] 43/200 (22%) | stages done: 00_data_qa, 01_features, ...

printed before and after each job and every ~60 s while a job runs. The bar is a WEIGHTED percent over the
stages (stage 5 screen and stage 9 null dominate) with the sub-stage detail (screen tile i/n, null replicate k/N),
elapsed time and an ETA:

    [################--------]  66.4%  stage 09_null (11/15)  random 34/100 (total 68/200)  elapsed 2h14m  ETA ~1h07m

On a terminal the bar redraws in place; in a log/pipe it prints one line every ~30 s. `run_pipeline_queue.py
status --out ...` shows the same line on demand.

## Candidates that fail a filter (`filters.on_fail`)

Default `drop` is the spec behaviour: a candidate failing F2 / F7 / F4 is removed at Stage 7. `warn` keeps it: the
candidate continues to Stage 8 / 10 / 11 tagged `warn: true` (with `warn_f2` / `warn_f7` / `warn_f4` / `warn_f3`
and `warn_reasons`), an F3 miss no longer removes it, and a rule whose ONLY failures are the filter-backed gates
(G2 / G3) is accepted with a warning instead of being discarded. Stage 11 then backtests it and writes the
equity + balance chart, so a run never ends with an empty `11_backtest/` as long as something was frozen.
Set it in `config/default.yaml` or per run with `--config`:

    filters:
      on_fail: warn
On M1 data expect the coarse screen and the null replicates to dominate the runtime (each replicate is
a full re-search over millions of rows); watch the `[null]` lines to measure seconds per replicate and
size `--null-batches` (and `nulltest.max_seconds`) from that instead of guessing.

## Layout
| Path | Purpose |
|---|---|
| `edge_research/ingestion, checkpoint, utils, known_at` | Verbatim copies from the old project (do not edit) |
| `edge_research/synth` | Synthetic data with an optional planted edge (test harness, M0) |
| `edge_research/qa` | Stage 0 checks and report |
| `edge_research/features` | Stage 1 registry, table, look-ahead test, correlation clusters |
| `edge_research/labels` | Stage 2 cost model and label table |
| `edge_research/atoms` | Stage 4 atoms: train-quantile thresholds, bit-packed masks |
| `edge_research/discovery` | Stage 5: episodes, pair statistics by matrix products, coarse screen. Stage 6: `candidates.py`. Stage 7: `filters.py`. Stage 8: `exits.py` |
| `edge_research/nulltest` | Stage 9: null test over the whole search (`null.py`) |
| `edge_research/codegen` | M10: indicator table, feature recipes, plan, MQL5 renderer, lint, EA model (`ea_sim`), parity checks, stage 12 |
| `edge_research/eda`, `mt5_backtest` | Stage 3 univariate go/no-go; backtest engine core |
| `edge_research/splits.py`, `pipeline.py` | Chronological split with embargo; stage 0-9 runner with fingerprints |
| `config/default.yaml` | All parameters (starting points, not sacred numbers) |
| `docs/` | `SPEC_V2_CONDENSED.md`, `ROADMAP.md`, `NOTES.md`, `NEXT_SESSION_PROMPT.md` |
| `CHECKPOINT.md` | Session checkpoint: read first |

## Principles that tests enforce
No look-ahead in any feature; label values match hand calculations; long pays the entry-bar spread and short the exit-bar spread;
the vectorised swap equals the old loop implementation; the same data and config skip finished stages.

## Pause and resume a long run

Runs are resumable by construction: every finished stage is recorded in the run's `manifest.json` (per-stage
fingerprints) and every null replicate is its own JSON file, so re-running the same command continues where the
previous one stopped and never recomputes finished work. To pause an ACTIVE run cleanly (Linux / macOS / Windows,
no signals needed):

    python scripts/run_mql5_pipeline.py pause --out output/run1          # or scripts/run_pipeline_queue.py pause --out output/run1
    # the run stops at the next safe checkpoint: end of the current stage, or between two null replicates
    # (the queue also stops before starting the next batch); exit code 3 = paused

    python scripts/run_mql5_pipeline.py status --out output/run1         # stages done, null replicates on disk, where it stopped
    python scripts/run_mql5_pipeline.py run --csv ... --out ... --through 13 --resume   # continue (removes the pause sentinel)

`--resume` on the queue (`stages` / `jobs`) additionally skips batches/jobs already recorded ok in the queue state
file (`<out>/queue_state.json`, `<jobs>.state.json`). Ctrl+C is caught and reported the same way: the in-flight
stage work is abandoned, everything already on disk stays. The sentinel location can be overridden with
`--pause-file` or `resources.pause_file` in the config (default `<run_dir>/PAUSE`). Pausing never invalidates
fingerprints: the pause settings are not part of any stage fingerprint, so old runs stay resumable.

Exit codes: 0 = completed, 3 = paused (resumable), 1 = error, 130 = interrupted.

## Running on limited RAM (large data, e.g. M1) without being OOM-killed

Three layers keep the kernel OOM killer out of the picture; all of them change no numerical result:

1. **One job at a time.** `scripts/run_pipeline_queue.py` runs every job in its own child process and starts the
   next one only after the previous one exited AND at least `resources.min_free_gb` of system RAM is free —
   if something else on the machine holds memory, the queue waits instead of starting into a nearly full machine.
   For several pairs / timeframes, put every run into the queue (see the job-file example above); never launch two
   pipeline processes by hand in parallel.
2. **Hard cap inside the process (Linux).** With `resources.rlimit_as: true` (default) every child caps its own
   address space at `resources.max_ram_gb` (+ margin): an oversized allocation raises `MemoryError` immediately and
   the run stops cleanly with everything already on disk preserved — instead of growing until the kernel SIGKILLs
   it (and often freezes the whole desktop first). `--max-ram-gb` sets the cap per run; on a 48 GB machine
   `--max-ram-gb 36` is a sensible start (leaves the OS ~12 GB).
3. **Continuous watchdog.** A background thread re-checks RSS and system-available memory every ~0.5 s — not only
   at the fixed checkpoints — and trips the same clean stop as soon as either limit is crossed.

Recommended invocation for M1-scale data on a 48 GB machine:

    python scripts/run_pipeline_queue.py stages --csv data/XAUUSD_M1_export.csv --out output/xauusd_m1 \
        --through 13 --null-batches 4 --max-ram-gb 36 --min-free-gb 6

`--min-free-gb 6` doubles as the queue's "wait until this much RAM is free" threshold and the in-run abort line.
If a run still stops (memory_guard / MemoryError), resume it: the finished stages and null replicates are on disk
(see "Pause and resume a long run" above). If the stop happens repeatedly in the same stage at the same size,
lower `--max-ram-gb` further and split the null test into more batches (`--null-batches 8`).

## Soft filter mode (warn instead of drop)
Add `--soft-filters` to any launcher (`scripts/run_stages_0_N.py`, `run_mql5_pipeline.py run`, `run_pipeline_queue.py stages`). After the pattern search (stages 6-10) a rule that fails a filter or gate is kept and tagged with a warning (`warn*` columns, `soft_status`, report section 5b) instead of being dropped. The strict `accepted` / holdout columns are never relaxed. Details: `docs/NOTES.md` D-067, config section `softfilters`.
