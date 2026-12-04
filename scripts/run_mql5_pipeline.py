"""Run the pipeline on ONE CSV written by mql5/dataExporter.mq5 (no separate spread file). Examples:

    python scripts/run_mql5_pipeline.py audit --csv data/EURUSD_H1_export_20261101.csv
    python scripts/run_mql5_pipeline.py run   --csv data/EURUSD_H1_export_20261101.csv --out output/eurusd_h1 --through 2
    python scripts/run_mql5_pipeline.py sample --out data/EURUSD_H1_export_sample.csv --bars 3000      # synthetic file in the exporter format (no MT5 needed)

``audit`` lists, for every column of the file, the features that read it and stops with an error code when a column is read by no feature.
``run`` executes stages 0..THROUGH (2 = QA + features + labels, 3 = + EDA, ... 10 = + validation, 13 = everything incl. the report).

Pause and resume (nothing computed is ever lost; both work on Windows too, no signals needed):
    python scripts/run_mql5_pipeline.py pause --out output/run1          # from another terminal, while the run is active
    ... the run stops at the next checkpoint (end of the current stage, or between two null replicates), exit code 3
    python scripts/run_mql5_pipeline.py status --out output/run1         # what is done, how many null replicates are on disk
    python scripts/run_mql5_pipeline.py run --csv ... --out ... --through 13 --resume   # continue where it stopped
Ctrl+C does the same as ``pause`` (the in-flight stage work is abandoned, everything already on disk stays).
Symbol and timeframe come from the exporter file name (<SYMBOL>_<TF>_export_<date>.csv); price digits / point, bars per year and the weekend-gap threshold are
derived from the file. Override anything with --config (YAML) or config/MT5_TESTER/<SYMBOL>/<TF>.yaml.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))        # run from a checkout without `pip install -e .`

from edge_research.utils.hardware import bootstrap_threads                 # stdlib + yaml only; must run BEFORE numpy is imported (NOTES D-068)
bootstrap_threads()                                                        # cpu_max_thread of config/hardware.yaml -> BLAS / OpenMP threads of this process and its children

from edge_research.mql5_loader.coverage import UnprocessedColumnsError
from edge_research.mql5_loader.runner import audit_file, run_pipeline
from edge_research.mql5_loader.sample import write_exporter_csv


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", default=None, help="YAML merged over config/default.yaml + config/mql5_loader.yaml")
    p.add_argument("--symbol", default=None, help="default: from the file name")
    p.add_argument("--timeframe", default=None, help="M1 M5 M15 M30 H1 H4 D1 W1 MN1; default: from the file name / bar spacing")
    p.add_argument("--digits", type=int, default=None, help="price digits (default: read from the close column)")
    p.add_argument("--gate-news", action="store_true", help="exclude the news_* columns from the features (they are processed by default)")
    p.add_argument("--allow-unprocessed", action="store_true", help="do not stop when an exporter column is read by no feature")


def main() -> int:
    import logging
    if not logging.getLogger().handlers:                                       # surface INFO logs ([MEM], [screen], [null]) on the terminal
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("audit", help="column coverage + integrity findings, no pipeline run")
    a.add_argument("--csv", required=True)
    _common(a)
    r = sub.add_parser("run", help="stages 0..THROUGH on one CSV")
    r.add_argument("--csv", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--through", type=int, default=2, help="last stage function: 2..11 or 13 (run_stages_0_N)")
    r.add_argument("--max-replicates", type=int, default=None, help="stage 9+: bound the null replicates (slow machines)")
    r.add_argument("--resume", action="store_true", help="continue a paused/interrupted run in --out: finished stages and null replicates are skipped (fingerprints), the pause sentinel is removed")
    r.add_argument("--pause-file", default=None, help="custom pause sentinel path (default: <out>/PAUSE); create it while the run is active to stop at the next checkpoint")
    r.add_argument("--soft-filters", action="store_true", help="soft filter mode (D-067): after the pattern search a rule failing a filter / gate is kept with a warning instead of dropped")
    _common(r)
    pp = sub.add_parser("pause", help="request a pause of the active run in --out (creates the sentinel file)")
    pp.add_argument("--out", required=True)
    pp.add_argument("--pause-file", default=None, help="custom sentinel path (default: <out>/PAUSE)")
    st = sub.add_parser("status", help="print the progress of the run in --out (stages done, null replicates on disk)")
    st.add_argument("--out", required=True)
    st.add_argument("--pause-file", default=None, help="custom sentinel path (default: <out>/PAUSE)")
    s = sub.add_parser("sample", help="write a synthetic CSV in the exporter format")
    s.add_argument("--out", required=True)
    s.add_argument("--bars", type=int, default=3000)
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--timeframe-minutes", type=int, default=60)
    s.add_argument("--with-news", action="store_true")
    args = ap.parse_args()

    if args.cmd == "sample":
        print(write_exporter_csv(args.out, args.bars, args.seed, args.timeframe_minutes, with_news=args.with_news))
        return 0
    if args.cmd == "pause":
        from edge_research.utils.pause import request_pause
        sentinel = Path(args.pause_file) if args.pause_file else Path(args.out) / "PAUSE"
        if args.pause_file:
            sentinel.parent.mkdir(parents=True, exist_ok=True)
            sentinel.write_text(json.dumps({"requested_at": __import__("time").strftime("%Y-%m-%d %H:%M:%S")}), encoding="utf-8")
        else:
            request_pause(args.out)
        print(f"pause requested via {sentinel}: the active run stops at the next checkpoint (end of the current stage / between two null replicates); "
              f"resume with: run ... --resume", file=sys.stderr)
        return 0
    if args.cmd == "status":
        from edge_research.utils.pause import progress_line, run_progress
        prog = run_progress(args.out)
        print(json.dumps(prog, indent=2, default=str))
        print(progress_line(prog), file=sys.stderr)
        return 0
    kw = dict(user_config=args.config, symbol=args.symbol, digits=args.digits, timeframe=args.timeframe, gate_news=args.gate_news, allow_unprocessed=args.allow_unprocessed)
    if getattr(args, "resume", False):
        from edge_research.utils.pause import clear_pause, progress_line, run_progress
        run_dir = Path(args.out)
        if not (run_dir / "manifest.json").exists() and not (run_dir / "pause_state.json").exists():
            print(f"ERROR: --resume needs a previous run in {run_dir} (no manifest.json / pause_state.json); start without --resume", file=sys.stderr)
            return 2
        clear_pause(run_dir)
        print("[resume] " + progress_line(run_progress(run_dir)), file=sys.stderr)
    if args.cmd == "run":
        from edge_research.utils.hardware import hardware_overrides, limits_from_cfg, merge_overrides
        hw = hardware_overrides()                                          # NOTES D-068: ram_max_gb / cpu_max_cores / cpu_max_thread -> RAM cap + parallel null workers
        if hw:
            kw["overrides"] = merge_overrides(hw)
            print(f"[hardware] budget: {limits_from_cfg(hw).describe()}", file=sys.stderr, flush=True)
    if getattr(args, "pause_file", None):
        from edge_research.config import _deep_merge as _dm
        kw["overrides"] = _dm(kw.get("overrides") or {}, {"resources": {"pause_file": args.pause_file}})
    if getattr(args, "soft_filters", False):
        from edge_research.config import _deep_merge
        from edge_research.softfilter import soft_overrides
        kw["overrides"] = _deep_merge(kw.get("overrides") or {}, soft_overrides())
    try:
        if args.cmd == "audit":
            res = audit_file(args.csv, **kw)
            print(res["markdown"])
            for f in res["table"].findings:
                print(f"[{f.level}] {f.check}: {f.message}")
            for note in res["table"].repairs:
                print(f"[repair] {note}")
            return 1 if res["audit"].unprocessed else 0
        from edge_research.utils.progress import configure as _progress_configure
        _progress_configure(args.out, through=args.through)                    # live percent bar: stages + sub-stage detail
        summary = run_pipeline(args.csv, args.out, args.through, max_replicates=args.max_replicates, **kw)
        if summary.get("paused"):
            print(f"PAUSED at stage {summary.get('paused_at_stage')}; everything computed is on disk - resume with: run ... --resume", file=sys.stderr)
            print(json.dumps(summary, indent=2, default=str))
            return 3
        print(json.dumps(summary, indent=2, default=str))
        return 0
    except UnprocessedColumnsError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("interrupted (Ctrl+C): finished stages and null replicates are on disk - resume with: run ... --resume", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
