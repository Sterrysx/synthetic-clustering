"""Purpose: Verify synthesis arm identity, cross-arm floor equality and preflight draws.
Usage:   .venv/bin/python -m checks.arm same-files A B
         SYNTHCLUST_ARM=nonproper .venv/bin/python -m checks.arm fingerprint
         .venv/bin/python -m checks.arm floor bootstrap_null
         .venv/bin/python -m checks.arm preflight [--reference DIR] [--workers N]
Reads:   config.json, results/scenario_index.csv, simulate/, parquet files under
         data/ and results/ (paths follow SYNTHCLUST_DATA and SYNTHCLUST_ARM).
Writes:  Nothing permanent (preflight runs in a temporary directory that is removed).
"""
import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import analyze  # pins one thread per process before pandas loads
import pandas as pd

from analyze.design import (
    ARM,
    CONFIG,
    ORIGINAL_DIR,
    REPO,
    SYNTHETIC_DIR,
    results_dir,
    synthetic_dir,
)

# Expected distinct X1 counts per N = 1000 replicate under proper vs non-proper syn().
DISTINCT_X1 = {"nonproper": 632.3, "proper": 468.8}
TOLERANCE = 3.0
BETWEEN_ARMS = 550
N_FILES_READ = 3000
N_SCENARIOS = 144


def same_files(a: Path, b: Path) -> int:
    """PRE: a holds at least one parquet file. POST: count of equal twin files in b."""
    files = sorted(a.glob("*.parquet"))
    assert files, f"no parquet files in {a}"
    bad = [
        f.name for f in files
        if not (b / f.name).exists() or not pd.read_parquet(f).equals(pd.read_parquet(b / f.name))
    ]
    assert not bad, f"{len(bad)} of {len(files)} files of {a} differ from {b}, first: {bad[:3]}"
    return len(files)


def fingerprint() -> tuple[int, float]:
    """POST: (file count, mean distinct X1 per replicate) matching the selected arm."""
    cfg = json.loads(Path(CONFIG).read_text())["simulation"]
    files = sorted(SYNTHETIC_DIR.glob("SD_cart_*.parquet"))
    assert len(files) == N_SCENARIOS * cfg["m"], (SYNTHETIC_DIR, len(files), N_SCENARIOS * cfg["m"])
    step = max(1, len(files) // N_FILES_READ)
    counts = pd.concat([
        pd.read_parquet(f, columns=["X1", "rep"]).groupby("rep").X1.nunique()
        for f in files[::step]
    ])
    want = DISTINCT_X1[ARM]
    assert abs(counts.mean() - want) < TOLERANCE, (ARM, float(counts.mean()), want)
    side = counts > BETWEEN_ARMS if ARM == "nonproper" else counts < BETWEEN_ARMS
    assert side.all(), (ARM, int(counts.min()), int(counts.max()))
    return len(files), float(counts.mean())


def floor(name: str) -> int:
    """POST: row count of a bootstrap floor table that matches across both arms."""
    nonproper = pd.read_parquet(results_dir("nonproper") / f"{name}.parquet")
    proper = pd.read_parquet(results_dir("proper") / f"{name}.parquet")
    assert nonproper.equals(proper), f"{name} differs between proper and nonproper arms"
    return len(nonproper)


def _stage_preflight(tmp: Path) -> tuple[Path, Path]:
    repo_copy = tmp / "repo"
    data_root = tmp / "root"
    shutil.copytree(REPO / "simulate", repo_copy / "simulate")
    (repo_copy / "results").mkdir(parents=True)
    shutil.copy2(REPO / "results" / "scenario_index.csv",
                 repo_copy / "results" / "scenario_index.csv")

    cfg = json.loads(Path(CONFIG).read_text())
    cfg["simulation"]["m"] = 1
    (repo_copy / "config.json").write_text(json.dumps(cfg))

    assert ORIGINAL_DIR.exists(), f"missing original datasets directory: {ORIGINAL_DIR}"
    (data_root / "data").mkdir(parents=True)
    (data_root / "data" / "original").symlink_to(ORIGINAL_DIR.resolve())
    return repo_copy, data_root


def _run_synth(repo_copy: Path, data_root: Path, arm: str, workers: int | None) -> None:
    env = dict(os.environ)
    env["SYNTHCLUST_DATA"] = str(data_root)
    env["SYNTHCLUST_ARM"] = arm
    env["LC_ALL"] = "en_US.UTF-8"
    if workers is not None:
        env["SYNTHCLUST_WORKERS"] = str(workers)
    cmd = ["Rscript", str(repo_copy / "simulate" / "02_synthetic.R")]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"preflight {arm} synthesis failed (exit {proc.returncode}):\n"
            f"{proc.stdout}\n{proc.stderr}"
        )


def preflight(reference: Path | None, workers: int | None) -> None:
    """Synthesise m = 1 in both arms inside a temp copy and compare with stored draws."""
    with tempfile.TemporaryDirectory(prefix="preflight-") as tmp_str:
        repo_copy, data_root = _stage_preflight(Path(tmp_str))

        _run_synth(repo_copy, data_root, "proper", workers)
        proper_out = data_root / "data" / "synthetic"
        n_proper = same_files(proper_out, synthetic_dir("proper"))
        assert n_proper == N_SCENARIOS, f"expected {N_SCENARIOS} proper files, got {n_proper}"
        print(f"preflight proper ok: {n_proper} files equal {synthetic_dir('proper')}")

        _run_synth(repo_copy, data_root, "nonproper", workers)
        nonproper_out = data_root / "data" / "synthetic_nonproper"
        n_nonproper = len(list(nonproper_out.glob("SD_cart_*.parquet")))
        assert n_nonproper == N_SCENARIOS, (
            f"expected {N_SCENARIOS} nonproper files, got {n_nonproper}"
        )
        if reference is not None:
            n_ref = same_files(nonproper_out, reference)
            assert n_ref == N_SCENARIOS, f"expected {N_SCENARIOS} pilot files, got {n_ref}"
            print(f"preflight nonproper ok: {n_ref} files equal {reference}")
        else:
            print(f"preflight nonproper ok: {n_nonproper} files generated "
                  f"(no REFERENCE pilot given)")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_same = sub.add_parser("same-files", help="compare parquet files in folder A against B")
    p_same.add_argument("a", type=Path)
    p_same.add_argument("b", type=Path)
    sub.add_parser("fingerprint", help="verify file count and distinct-X1 signature of arm")
    p_floor = sub.add_parser("floor", help="verify bootstrap floor table matches across arms")
    p_floor.add_argument("name")
    p_pre = sub.add_parser("preflight", help="m = 1 synthesis of both arms vs stored/pilot")
    p_pre.add_argument("--reference", type=Path, default=None,
                       help="pilot directory of nonproper draws (default: REFERENCE env var)")
    p_pre.add_argument("--workers", type=int, default=None,
                       help="override SYNTHCLUST_WORKERS during preflight synthesis")
    return ap.parse_args(argv)


def main(argv=None):
    # 1. Parse sub-command and options.
    args = parse_args(argv)

    # 2. Run the selected arm check.
    if args.cmd == "same-files":
        count = same_files(args.a, args.b)
        print(f"same-files ok: {count} files of {args.a} equal their twins in {args.b}")
    elif args.cmd == "fingerprint":
        count, mean = fingerprint()
        print(f"fingerprint ok: {ARM}, {count} files, mean distinct X1 per replicate "
              f"{mean:.1f} (expected {DISTINCT_X1[ARM]})")
    elif args.cmd == "floor":
        rows = floor(args.name)
        print(f"floor ok: {args.name}, {rows} rows, equal in results/nonproper/ and results/")
    else:
        env_ref = os.environ.get("REFERENCE")
        ref = args.reference or (Path(env_ref) if env_ref else None)
        preflight(ref, args.workers)


if __name__ == "__main__":
    main()
