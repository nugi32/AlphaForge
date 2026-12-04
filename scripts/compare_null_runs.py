"""Check that two run folders hold the SAME null-test results (use it to prove parallel == serial on your data).

    # serial reference (hardware budget switched off for this command only), then the parallel run:
    ALPHAFORGE_HARDWARE_CONFIG=off python scripts/run_mql5_pipeline.py run --csv data.csv --out output/ref --through 9 --max-replicates 6
    python scripts/run_mql5_pipeline.py run --csv data.csv --out output/par --through 9 --max-replicates 6
    python scripts/compare_null_runs.py output/ref output/par

Compares every file in ``09_null/replicates`` (``seconds`` is ignored: it is wall-clock time). Exit code 0 = identical, 1 = differences.
Only replicates present in BOTH folders are compared (a partial serial run vs a longer parallel run is fine); the number compared is printed.
"""
import json
import sys
from pathlib import Path


def load(run: Path) -> dict:
    out = {}
    for f in sorted((run / "09_null" / "replicates").glob("*.json")):
        rec = json.loads(f.read_text(encoding="utf-8"))
        rec.pop("seconds", None)
        out[f.name] = rec
    return out


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    a, b = load(Path(sys.argv[1])), load(Path(sys.argv[2]))
    common = sorted(set(a) & set(b))
    if not common:
        print("no replicate file exists in both folders: nothing to compare", file=sys.stderr)
        return 2
    bad = [k for k in common if a[k] != b[k]]
    print(f"compared {len(common)} file(s): {'IDENTICAL' if not bad else 'DIFFERENT: ' + ', '.join(bad[:10])}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
