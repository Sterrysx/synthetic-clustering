"""Purpose: Verify every parquet dataset is readable and has the expected row count.
Usage:   .venv/bin/python -m checks.verify              # report only; exit 1 on bad files
         .venv/bin/python -m checks.verify --quiet      # summary lines only
         .venv/bin/python -m checks.verify --delete     # remove bad and stray *.tmp* files
         .venv/bin/python -m checks.verify --complete   # also check expected filenames
Reads:   config.json, data/original/*.parquet, data/synthetic/*.parquet
         (folders follow SYNTHCLUST_DATA and SYNTHCLUST_ARM; see analyze/design.py).
Writes:  Nothing, unless --delete removes bad or stray temporary files.
"""
import argparse
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from analyze.design import (
    CONFIG,
    GRID_SCEN,
    N_SYN,
    ORIGINAL_DIR,
    SYNTHETIC_DIR,
    scenario_tag,
)


def expected_rows() -> int:
    cfg = json.loads(Path(CONFIG).read_text())["simulation"]
    return cfg["N"] * cfg["n"]


def expected_names(folder: Path) -> set[str]:
    """Return the complete set of expected filenames for original or synthetic data."""
    if folder == ORIGINAL_DIR:
        return {f"OD_{scenario_tag(*g)}.parquet" for g in GRID_SCEN}
    return {
        f"SD_cart_{scenario_tag(*g)}_syn{d}.parquet"
        for g in GRID_SCEN
        for d in range(1, N_SYN + 1)
    }


def check_file(path: Path, want_rows: int):
    """Return None if readable with want_rows rows, else the failure reason."""
    try:
        md = pq.ParquetFile(path).metadata
    except (OSError, pa.ArrowException) as exc:
        return f"unreadable ({type(exc).__name__})"
    if md.num_rows != want_rows:
        return f"{md.num_rows} rows, expected {want_rows}"
    return None


def verify_dir(folder: Path, want_rows: int, delete: bool, quiet: bool,
               complete: bool) -> int:
    """Verify one dataset directory and return the count of problems found."""
    files = sorted(folder.glob("*.parquet"))
    stray = sorted(folder.glob("*.tmp*"))
    if not files and not stray and not complete:
        print(f"{folder}: empty")
        return 0

    bad = []
    for idx, path in enumerate(files, 1):
        reason = check_file(path, want_rows)
        if reason:
            bad.append((path, reason))
        if not quiet and (idx % 20000 == 0):
            print(f"  {folder.name}: {idx}/{len(files)}", flush=True)

    print(f"{folder.name}: {len(files)} files, {len(bad)} bad, "
          f"{len(stray)} stray temporaries")
    for path, reason in bad[:10]:
        print(f"    {path.name}: {reason}")
    if len(bad) > 10:
        print(f"    ... and {len(bad) - 10} more")

    problems = len(bad) + len(stray)
    if complete:
        want = expected_names(folder)
        got = {f.name for f in files}
        missing = sorted(want - got)
        extra = sorted(got - want)
        if missing or extra:
            print(f"    inventory: {len(missing)} missing, {len(extra)} unexpected")
            problems += len(missing) + len(extra)

    if delete:
        for path, _ in bad:
            path.unlink()
        for path in stray:
            path.unlink()
        if bad or stray:
            print(f"    deleted {len(bad) + len(stray)} file(s) "
                  f"-- re-run the generator to replace them")
    return problems


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--delete", action="store_true",
                    help="delete bad files and stray temporaries so a re-run replaces them")
    ap.add_argument("--quiet", action="store_true",
                    help="only print the summary line")
    ap.add_argument("--complete", action="store_true",
                    help="also verify the full expected filename inventory")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    # 1. Parse command-line options and load expected row count.
    args = parse_args(argv)
    want = expected_rows()

    # 2. Verify original and synthetic dataset directories.
    bad_total = 0
    for folder in (ORIGINAL_DIR, SYNTHETIC_DIR):
        bad_total += verify_dir(folder, want, args.delete, args.quiet, args.complete)

    # 3. Return nonzero when unresolved problems remain.
    if bad_total and not args.delete:
        print("\nRe-run with --delete to remove bad files, then re-run the generator.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
