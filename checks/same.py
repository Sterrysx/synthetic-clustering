"""Purpose: Recompute a fixed sample and compare it with the stored study.
Usage:   .venv/bin/python -m checks.same [rows outputs original synthesis] [--workers N]
Reads:   config.json, datasets, results and manuscript tables and figures.
Writes:  Rebuilt outputs in temporary directories only.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from analyze.design import (ARM, CONFIG, DATA_ROOT, KEYS, REPO, REPS,
                            RESULTS_DIR, SYNTHETIC_DIR, WORKERS, results_dir, unit_list)

# Load the stage thread limits before pandas or Arrow.
fidelity = import_module("analyze.04_fidelity")
floor = import_module("analyze.05_floor")
ari = import_module("analyze.06_ari")

import pandas as pd
from . import arm, compare, progress

DRAWS = (1, 500, 1000)
BOOTS = (0, 29)


def unit_rows(unit):
    """Compute the same draws and bootstrap indices for all five tables."""
    pairs, boot = ari.unit(unit, DRAWS, BOOTS)
    return {"khat_fidelity_full": fidelity.run_unit(unit[1:], DRAWS),
            "relative_metrics": floor.rel_unit(unit, DRAWS),
            "bootstrap_null": floor.boot_unit(unit, ari.B, BOOTS),
            "ari_pairs": pairs, "ari_boot": boot}


def check_rows(root, workers):
    # 1. Use every thirteenth scenario and cycle through the replicates.
    units = unit_list()
    sample = [units[13 * i * len(REPS) + i % len(REPS)] for i in range(12)]
    with ProcessPoolExecutor(workers) as pool:
        batches = list(pool.map(unit_rows, sample))

    # 2. Compare every column with its stored value, including the key.
    for name, suffix in compare.TABLES.items():
        keys = [*KEYS, *suffix]
        fresh = pd.DataFrame([row for batch in batches for row in batch[name]])
        count = len(BOOTS) if "b" in suffix else len(DRAWS)
        if "algo" in suffix:
            count *= len(floor.ALGOS)
        assert len(fresh) == len(sample) * count, f"{name}: incomplete sample"
        stored = pd.read_parquet(RESULTS_DIR / f"{name}.parquet")
        fresh = fresh.set_index(keys)
        assert fresh.index.is_unique, name
        reference = stored.set_index(keys).loc[fresh.index]
        pd.testing.assert_frame_equal(reference, fresh, check_exact=True, obj=name)
        print(f"  {name}: {len(fresh)} rows", flush=True)
    floor.selftest()


def run(root, *command, arm_name=ARM):
    """Run a stage with all its output paths inside the temporary study."""
    env = dict(os.environ, SYNTHCLUST_ARM=arm_name, SYNTHCLUST_DATA=str(DATA_ROOT.resolve()),
               SYNTHCLUST_RESULTS=str(root / "results"), MPLCONFIGDIR=str(root / "mpl"))
    proc = subprocess.run(command, cwd=root, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True)
    if proc.returncode:
        raise RuntimeError(f"{' '.join(map(str, command))} failed:\n{proc.stdout[-1500:]}")


def rebuild(root, workers):
    # 1. Copy only inputs. The figure and table modules resolve paths from their own files.
    shutil.copytree(REPO / "analyze", root / "analyze")
    shutil.copy(CONFIG, root)
    base = results_dir("proper")
    dest = root / "results"
    (dest / "case_study").mkdir(parents=True)
    for name in compare.TABLES:
        shutil.copy(base / f"{name}.parquet", dest)
    if ARM == "proper":
        for name in ("khat_fidelity_full_m100.parquet", "scaling_timings.json"):
            shutil.copy(base / name, dest)
        shutil.copytree(base / "n50_m100", dest / "n50_m100")
    else:
        for name in ("bootstrap", "fullrange", "ari"):
            shutil.copy(base / f"{name}_summary.json", dest)
        (dest / ARM).mkdir()
        for name in compare.TABLES:
            shutil.copy(RESULTS_DIR / f"{name}.parquet", dest / ARM)

    # 2. Recreate the case inputs when the generated CSVs are absent from a checkout.
    case = progress.CASE
    shutil.copy(case / "diabetes_original.csv", dest / "case_study")
    draws = progress.DRAWS
    if all(p.is_file() for p in draws):
        for path in draws:
            shutil.copy(path, dest / "case_study")
    else:
        run(root, "Rscript", REPO / "simulate/03_case_study.R")
        check_output(case / "diabetes_original.csv", dest / "case_study/diabetes_original.csv")

    # 3. Rebuild all six case orders and the active arm's outputs.
    run(root, sys.executable, "-m", "analyze.07_case_study", "--workers", str(workers))
    run(root, sys.executable, "-m", "analyze.08_numbers")
    if ARM == "proper":
        run(root, sys.executable, "-m", "analyze.09_tables")
        run(root, sys.executable, "-m", "analyze.10_figures")
    else:
        run(root, sys.executable, "-m", "analyze.09_tables", "md")
        run(root, sys.executable, "-m", "analyze.08_numbers", "--split", arm_name="proper")
        run(root, sys.executable, "-m", "analyze.09_tables", "arms", arm_name="proper")


def check_json(a, b, key):
    """Allow last-digit differences in historical floating-point summaries."""
    if isinstance(a, dict) and isinstance(b, dict):
        for k in (a.keys() | b.keys()) - {"seconds", "_description"}:
            check_json(a[k], b[k], f"{key}.{k}")
    elif isinstance(a, list) and isinstance(b, list):
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            check_json(x, y, f"{key}[{i}]")
    elif isinstance(a, float) and isinstance(b, float):
        assert math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-15), (key, a, b)
    else:
        compare.compare_json(a, b, (), key)


def check_output(old, new):
    """Compare stored outputs, allowing different encodings of identical figures."""
    if old.read_bytes() == new.read_bytes():
        return
    if old.suffix == ".json":
        check_json(json.loads(old.read_text()), json.loads(new.read_text()), old.name)
    elif old.suffix == ".png":
        from PIL import Image
        with Image.open(old) as a, Image.open(new) as b:
            assert a.size == b.size and a.convert("RGBA").tobytes() == b.convert("RGBA").tobytes(), old
    elif old.suffix == ".pdf":
        a, b = [subprocess.check_output(["pdftoppm", "-r", "150", p]) for p in (old, new)]
        assert a and a == b, old
    else:
        raise ValueError(f"{old}: bytes differ")


def check_outputs(root, workers):
    rebuild(root, workers)
    checked = 0
    files = progress.outputs()
    for stage in ("07", "08", "09", "10", "split", "case-table"):
        for path in files.get(stage, []):
            relative = (Path("results") / path.relative_to(results_dir("proper"))
                        if path.is_relative_to(results_dir("proper")) else path.relative_to(REPO))
            if path.suffix == ".csv" and not path.exists():
                assert (root / relative).is_file(), relative
                continue
            check_output(path, root / relative)
            checked += 1
    print(f"  {checked} outputs checked (JSON rtol 1e-9, figures by pixels if bytes differ)")


def check_original(root, workers):
    env = dict(os.environ, SYNTHCLUST_DATA=str(root), SYNTHCLUST_WORKERS=str(workers))
    subprocess.run(["Rscript", REPO / "simulate/01_original.R"], env=env, cwd=root,
                   stdout=subprocess.DEVNULL, check=True)
    sim, scenarios = compare.design(REPO)
    for base in (DATA_ROOT, root):
        names = {path.name for path in (base / "data/original").glob("*.parquet")}
        assert names == {f"OD_{tag}.parquet" for tag in scenarios}, f"original file set in {base}"
    args = argparse.Namespace(a=DATA_ROOT, b=root, allow_string_large=False, atol_original=4e-15)
    report = {"tolerance": []}
    allowed = set()
    for tag, (p, _, rho, _, dist) in scenarios.items():
        path = Path("data/original") / f"OD_{tag}.parquet"
        if dist == "normal" and rho and p > 2:
            allowed.add(str(path))
        compare.compare_parquet(args, report, path, sim)
    changed = {entry["file"] for entry in report["tolerance"]}
    assert not changed or changed == allowed, f"unexpected rounding differences: {changed ^ allowed}"
    print(f"  {len(scenarios)} originals, {len(changed)} within 4e-15, all others exact")


def check_synthesis(root, workers):
    repo, scratch = arm._stage_preflight(root)
    arm._run_synth(repo, scratch, ARM, workers)
    n = arm.same_files(scratch / "data" / SYNTHETIC_DIR.name, SYNTHETIC_DIR)
    assert n == arm.N_SCENARIOS, n
    print(f"  {n} first draws equal")


PARTS = {"rows": check_rows, "outputs": check_outputs,
         "original": check_original, "synthesis": check_synthesis}


def main():
    # 1. Select the checks.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parts", nargs="*", help=", ".join(PARTS))
    parser.add_argument("--workers", type=int, default=WORKERS)
    args = parser.parse_args()
    if args.workers < 1 or set(args.parts) - PARTS.keys():
        parser.error(f"choose from {list(PARTS)} and use a positive worker count")

    # 2. Isolate each check and report all failures.
    failed = []
    for name in args.parts or PARTS:
        start = time.monotonic()
        print(f"{name} ({ARM} arm)", flush=True)
        try:
            with tempfile.TemporaryDirectory() as folder:
                PARTS[name](Path(folder), args.workers)
        except (AssertionError, KeyError, OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as error:
            failed.append(name)
            print(f"  FAIL {error}", flush=True)
        else:
            print(f"  passed [{time.monotonic() - start:.0f} s]", flush=True)
    if failed:
        sys.exit(f"NOT SAME: {', '.join(failed)}")
    print("same: all parts passed")


if __name__ == "__main__":
    main()
