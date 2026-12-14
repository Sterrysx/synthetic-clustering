"""Checks for a run of a synthesis arm (used by scripts/run_nonproper_arm.sh).

Usage:
    PYTHONPATH=src python -m synthclust.arm_check same-files A B
    SYNTHCLUST_ARM=nonproper PYTHONPATH=src python -m synthclust.arm_check fingerprint
    PYTHONPATH=src python -m synthclust.arm_check floor bootstrap_null

same-files   Every parquet file of folder A has a twin of the same name in folder B
             with the same columns, rows and values. The run script uses it to
             show that files made again equal the stored ones: draw 1 of the
             proper arm against data/synthetic (so the software and the seed order
             are those of the main study), and the reference draws of the
             non-proper arm against draws made again and against the full run.
fingerprint  The synthetic folder of the arm in SYNTHCLUST_ARM holds 144 x m files
             and they were made with that arm's setting. X1 has no predictor, so
             syn() draws it by resampling the N original values: directly when
             proper = FALSE, and from a bootstrap sample of them when
             proper = TRUE. The expected number of distinct X1 values in a
             replicate is (first line proper = FALSE, second line proper = TRUE)
                 N (1 - (1 - 1/N)^N)                                 632.3 at N = 1000
                 N (1 - sum_c Binomial(c; N, 1/N) (1 - c/N)^N)       468.8 at N = 1000
             Reads about 3000 files, evenly spread over the sorted file list.
floor        The bootstrap floor does not depend on the arm: the named table
             (bootstrap_null or ari_boot) in results/nonproper/ must equal the one
             in results/.

Each check prints one line and stops with an error when it fails.
Reads parquet files only; writes nothing.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from synthclust.paths import ARM, CONFIG, SYNTHETIC_DIR, results_dir

DISTINCT_X1 = {"nonproper": 632.3, "proper": 468.8}    # expected mean per replicate, N = 1000
TOLERANCE = 3.0          # on the mean; a replicate has SD 10-12 and about 3000 x 5 are read, so SE ~0.1
BETWEEN_ARMS = 550       # no replicate of either arm comes near it (ranges 597-672, 430-510)
N_FILES_READ = 3000


def same_files(a: Path, b: Path) -> int:
    """PRE: A holds at least one parquet file. POST: number of files compared."""
    files = sorted(a.glob("*.parquet"))
    assert files, f"no parquet files in {a}"
    bad = [f.name for f in files
           if not (b / f.name).exists() or not pd.read_parquet(f).equals(pd.read_parquet(b / f.name))]
    assert not bad, f"{len(bad)} of {len(files)} files of {a} differ from {b}, first: {bad[:3]}"
    return len(files)


def fingerprint() -> tuple[int, float]:
    """POST: (number of files in the folder, mean distinct X1 per replicate)."""
    cfg = json.loads(Path(CONFIG).read_text())["simulation"]
    files = sorted(SYNTHETIC_DIR.glob("SD_cart_*.parquet"))
    assert len(files) == 144 * cfg["m"], (SYNTHETIC_DIR, len(files), 144 * cfg["m"])
    n = pd.concat([pd.read_parquet(f, columns=["X1", "rep"]).groupby("rep").X1.nunique()
                   for f in files[::max(1, len(files) // N_FILES_READ)]])
    want = DISTINCT_X1[ARM]
    assert abs(n.mean() - want) < TOLERANCE, (ARM, float(n.mean()), want)
    side = n > BETWEEN_ARMS if ARM == "nonproper" else n < BETWEEN_ARMS
    assert side.all(), (ARM, int(n.min()), int(n.max()))
    return len(files), float(n.mean())


def floor(name: str) -> int:
    """POST: number of rows of the table, equal in both arms' results folders."""
    new = pd.read_parquet(results_dir("nonproper") / f"{name}.parquet")
    assert new.equals(pd.read_parquet(results_dir("proper") / f"{name}.parquet")), f"{name} differs"
    return len(new)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("check", choices=["same-files", "fingerprint", "floor"])
    ap.add_argument("args", nargs="*", help="same-files: A B; floor: table name")
    a = ap.parse_args()
    if a.check == "same-files":
        A, B = map(Path, a.args)
        print(f"same-files ok: {same_files(A, B)} files of {A} equal their twins in {B}")
    elif a.check == "fingerprint":
        n, mean = fingerprint()
        print(f"fingerprint ok: {ARM}, {n} files, mean distinct X1 per replicate {mean:.1f} "
              f"(expected {DISTINCT_X1[ARM]})")
    else:
        (name,) = a.args
        print(f"floor ok: {name}, {floor(name)} rows, equal in results/nonproper/ and results/")


if __name__ == "__main__":
    main()
