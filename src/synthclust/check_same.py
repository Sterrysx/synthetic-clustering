"""
Purpose: Fast check that the code still reproduces the stored results. Run it after any
         change to the code, and after a rerun, before trusting new numbers.
Usage:   PYTHONPATH=src python -m synthclust.check_same                 all four parts
         PYTHONPATH=src python -m synthclust.check_same rows outputs    some parts
         SYNTHCLUST_ARM=nonproper ... check_same rows synthesis         the other arm
         Or: make check-same

Parts (about 2 minutes in all at 8 workers):
  rows       Recompute a fixed sample of rows from the raw data with the stage code:
             12 (scenario, replicate) units spread over the design, synthetic draws
             1, m/2 and m, bootstrap resamples 0 and B-1. Every value must equal the
             stored table exactly (khat_fidelity_full, relative_metrics,
             bootstrap_null, ari_pairs, ari_boot).
  outputs    Rebuild every summary, table and figure from the stored tables, then
             compare each changed tracked file with its committed version: JSON
             numbers to a relative 1e-9 (older library versions differ in the last
             digit), PNG figures pixel by pixel, PDF figures without their creation
             date (or, failing that, drawn by
             pdftoppm and compared pixel by pixel), any other file byte by byte. Files that match are restored to
             the committed bytes. Proper arm only: it writes manuscript files.
  original   Regenerate the 144 original datasets with R into a temporary folder.
             Every file must equal the stored one to 1e-12 (24 correlated Normal
             files differ in the last digit, about 4e-15, from the LAPACK build).
  synthesis  Regenerate draw 1 of all 144 scenarios with R into a temporary folder.
             Every file must equal the stored one value for value.

Exit status 1 when a part fails; the parts after it still run.
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
          "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"

import argparse
import io
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from synthclust import ari_null as an
from synthclust import bootstrap_null as bn
from synthclust import recompute_metrics as rm
from synthclust.arm_check import same_files
from synthclust.paths import ARM, CONFIG, ORIGINAL_DIR, REPO, RESULTS_DIR, SYNTHETIC_DIR, WORKERS

UNITS = [bn.unit_list()[13 * i * len(rm.REPS) + i % len(rm.REPS)] for i in range(12)]
DRAWS = (1, rm.N_SYN // 2, rm.N_SYN)
BOOTS = (0, an.B - 1)
JSON_RTOL = 1e-9
JSON_SKIP = {"_description", "seconds"}     # docstring text and run time, not results
OD_ATOL = 1e-12

# Each rebuilt output and the command that writes it, in dependency order.
PY = [sys.executable]
CASE = "scripts/case_study"
ORDERS = ("glucose-sspg-insulin", "insulin-glucose-sspg", "insulin-sspg-glucose",
          "sspg-glucose-insulin", "sspg-insulin-glucose")


def rebuild_commands(workers: int) -> list[list[str]]:
    cmds = [PY + ["-m", f"synthclust.{m}"] for m in (
        "bootstrap_null summarize", "bootstrap_null tables", "ari_null summarize",
        "ari_null table", "v5_tables", "make_supp_table", "make_figures")]
    cmds = [c[:-1] + c[-1].split() for c in cmds]
    cmds.append(PY + [f"{CASE}/diabetes_analysis.py", "--workers", str(workers)])
    cmds += [PY + [f"{CASE}/diabetes_analysis.py", "--workers", str(workers),
                   "--synth", f"diabetes_synthetic_{o}.csv", "--tag", f"_{o}"] for o in ORDERS]
    cmds += [PY + [f"{CASE}/{s}"] for s in
             ("diabetes_table.py", "diabetes_orders_table.py", "diabetes_figure.py")]
    cmds.append(PY + ["scripts/checks_v5/n50_table.py"])
    return cmds


# ----------------------------------------------------------------------------
# 1. rows
# ----------------------------------------------------------------------------
def unit_rows(u) -> dict[str, list]:
    """POST: the sampled rows of one unit, keyed by stored table name."""
    pairs, aboot = an.unit(u, DRAWS, BOOTS)
    return {"khat_fidelity_full": rm.run_unit(u[1:], DRAWS),
            "relative_metrics": bn.rel_unit(u, DRAWS),
            "bootstrap_null": bn.boot_unit(u, an.B, BOOTS),
            "ari_pairs": pairs, "ari_boot": aboot}


TABLE_KEYS = {"khat_fidelity_full": ["syn_idx"], "relative_metrics": ["syn_idx"],
              "bootstrap_null": ["b", "algo"], "ari_pairs": ["syn_idx"], "ari_boot": ["b"]}


def compare_table(name: str, rows: list) -> list[str]:
    """POST: one message per column that differs, or per row missing from the store."""
    keys = bn.KEYS + TABLE_KEYS[name]
    new = pd.DataFrame(rows)
    old = pd.read_parquet(RESULTS_DIR / f"{name}.parquet", columns=list(new.columns))
    new = new.astype(old.dtypes.to_dict())
    m = new.merge(old, on=keys, how="left", suffixes=("", "_stored"), indicator=True)
    errs = [f"{name}: {(m._merge != 'both').sum()} rows not in the stored table"] \
        if (m._merge != "both").any() else []
    for c in new.columns.difference(keys):
        a, b = m[c], m[f"{c}_stored"]
        same = (a == b) | (a.isna() & b.isna())
        if not same.all():
            diff = (pd.to_numeric(a, errors="coerce") - pd.to_numeric(b, errors="coerce")).abs().max()
            errs.append(f"{name}.{c}: {(~same).sum()} of {len(m)} values differ, max |diff| {diff:.3g}")
    return errs


def check_rows(workers: int) -> list[str]:
    with ProcessPoolExecutor(workers) as ex:
        per_unit = list(ex.map(unit_rows, UNITS))
    errs = []
    for name in TABLE_KEYS:
        rows = [r for d in per_unit for r in d[name]]
        errs += compare_table(name, rows)
        print(f"  {name}: {len(rows)} rows compared", flush=True)
    return errs


# ----------------------------------------------------------------------------
# 2. outputs
# ----------------------------------------------------------------------------
def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, check=True, capture_output=True, text=True).stdout


def committed(path: str) -> bytes:
    return subprocess.run(["git", "show", f"HEAD:{path}"], cwd=REPO, check=True,
                          capture_output=True).stdout


def json_diff(a, b, at="") -> list[str]:
    """POST: paths where two JSON trees differ beyond JSON_RTOL (keys in JSON_SKIP ignored)."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = [f"{at}/{k}: only in one file" for k in a.keys() ^ b.keys() if k not in JSON_SKIP]
        return out + [d for k in a.keys() & b.keys() if k not in JSON_SKIP
                      for d in json_diff(a[k], b[k], f"{at}/{k}")]
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{at}: lengths {len(a)} and {len(b)}"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in json_diff(x, y, f"{at}[{i}]")]
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        ok = (math.isnan(a) and math.isnan(b)) or math.isclose(a, b, rel_tol=JSON_RTOL, abs_tol=1e-15)
        return [] if ok else [f"{at}: {b} -> {a}"]
    return [] if a == b else [f"{at}: {b!r} -> {a!r}"]


def pdf_pixels(pdf: bytes) -> list[bytes]:
    """POST: the PNG bytes of every page, drawn at 150 dpi by pdftoppm (poppler)."""
    with tempfile.TemporaryDirectory() as t:
        Path(t, "f.pdf").write_bytes(pdf)
        subprocess.run(["pdftoppm", "-r", "150", "-png", f"{t}/f.pdf", f"{t}/p"], check=True)
        return [f.read_bytes() for f in sorted(Path(t).glob("p*.png"))]


def same_output(path: str) -> list[str]:
    """POST: why the rebuilt file differs from the committed one; empty when it matches."""
    old, new = committed(path), (REPO / path).read_bytes()
    if path.endswith(".json"):
        return [f"{path} {d}" for d in json_diff(json.loads(new), json.loads(old))[:5]]
    if path.endswith(".png"):
        import matplotlib.image as mi
        a, b = mi.imread(io.BytesIO(old), format="png"), mi.imread(io.BytesIO(new), format="png")
        return [] if a.shape == b.shape and np.array_equal(a, b) else [f"{path}: pixels differ"]
    if path.endswith(".pdf"):
        strip = lambda s: b"\n".join(x for x in s.split(b"\n") if b"/CreationDate" not in x)
        return [] if strip(old) == strip(new) or pdf_pixels(old) == pdf_pixels(new) \
            else [f"{path}: pages look different"]
    return [f"{path}: bytes differ"]


def check_outputs(workers: int) -> list[str]:
    if ARM != "proper":
        return ["outputs: run with SYNTHCLUST_ARM unset (this part writes manuscript files)"]
    if git("status", "--porcelain", "--", "results", "manuscript").strip():
        return ["outputs: results/ or manuscript/ has uncommitted changes; commit or stash first"]
    env = dict(os.environ, PYTHONPATH=str(REPO / "src"), PYTHONDONTWRITEBYTECODE="1")
    for cmd in rebuild_commands(workers):
        r = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True)
        if r.returncode:
            return [f"outputs: {' '.join(cmd[1:])} failed:\n{r.stderr[-1500:]}"]
    changed = git("diff", "--name-only", "--", "results", "manuscript").split()
    new = git("ls-files", "--others", "--exclude-standard", "--", "results", "manuscript").split()
    errs = [f"{p}: new file, not committed" for p in new]
    why = {p: same_output(p) for p in changed}
    errs += [e for p in changed for e in why[p]]
    matched = [p for p in changed if not why[p]]
    if matched:
        git("checkout", "--", *matched)
    print(f"  {len(rebuild_commands(workers))} commands, {len(changed)} files rewritten, "
          f"{len(matched)} equal to the committed version", flush=True)
    return errs


# ----------------------------------------------------------------------------
# 3. original and synthesis: the R generators
# ----------------------------------------------------------------------------
def run_generator(t: Path, script: str, workers: int) -> str | None:
    """Run R/<script> from a copy of R/ (and the seed table) with m = 1, writing below t/root/data.
    POST: None, or the error text when R exits with a failure."""
    (t / "root" / "data").mkdir(parents=True, exist_ok=True)
    shutil.copytree(REPO / "R", t / "repo" / "R", dirs_exist_ok=True)
    (t / "repo" / "results").mkdir(exist_ok=True)
    shutil.copy(REPO / "results" / "scenario_index.csv", t / "repo" / "results")
    cfg = json.loads(CONFIG.read_text())
    cfg["simulation"]["m"] = 1
    (t / "repo" / "config.json").write_text(json.dumps(cfg))
    env = dict(os.environ, SYNTHCLUST_DATA=str(t / "root"), SYNTHCLUST_WORKERS=str(workers))
    r = subprocess.run(["Rscript", str(t / "repo" / "R" / script)],
                       env=env, capture_output=True, text=True)
    return f"{script} failed:\n{r.stderr[-1500:]}" if r.returncode else None


def check_original(workers: int) -> list[str]:
    """The 144 original datasets, made again, equal the stored ones to OD_ATOL.
    The correlated Normal scenarios go through an eigen decomposition, whose last
    digit depends on the LAPACK build, so equality is to a tolerance."""
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        if err := run_generator(t, "generate_original.R", workers):
            return [f"original: {err}"]
        files = sorted((t / "root" / "data" / "original").glob("*.parquet"))
        exact, bad = 0, []
        for f in files:
            a, b = pd.read_parquet(f), pd.read_parquet(ORIGINAL_DIR / f.name)
            if a.equals(b):
                exact += 1
                continue
            num = a.select_dtypes("number").columns
            same = (list(a.columns) == list(b.columns) and (a.dtypes == b.dtypes).all()
                    and a.drop(columns=num).equals(b.drop(columns=num))
                    and np.allclose(a[num], b[num], rtol=0, atol=OD_ATOL))
            bad += [] if same else [f.name]
    if len(files) != len(list(ORIGINAL_DIR.glob("*.parquet"))) or bad:
        return [f"original: {len(files)} files made, differing beyond {OD_ATOL}: {bad[:3]}"]
    print(f"  {len(files)} files equal to {ORIGINAL_DIR} ({exact} exactly, "
          f"the rest within {OD_ATOL})", flush=True)
    return []


def check_synthesis(workers: int) -> list[str]:
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        (t / "root" / "data").mkdir(parents=True)
        (t / "root" / "data" / "original").symlink_to(ORIGINAL_DIR)
        if err := run_generator(t, "generate_synthetic.R", workers):
            return [f"synthesis: {err}"]
        made = t / "root" / "data" / SYNTHETIC_DIR.name
        try:
            n = same_files(made, SYNTHETIC_DIR)
        except AssertionError as e:
            return [f"synthesis: {e}"]
    print(f"  {n} files equal to {SYNTHETIC_DIR}", flush=True)
    return []


PARTS = {"rows": check_rows, "outputs": check_outputs, "original": check_original,
         "synthesis": check_synthesis}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("parts", nargs="*", help=f"any of {', '.join(PARTS)} (default: all)")
    ap.add_argument("--workers", type=int, default=WORKERS)
    a = ap.parse_args()
    unknown = set(a.parts) - set(PARTS)
    if unknown:
        ap.error(f"unknown part(s) {sorted(unknown)}; choose from {list(PARTS)}")
    failed = []
    for name in a.parts or PARTS:
        t0 = time.time()
        print(f"{name} ({ARM} arm)", flush=True)
        errs = PARTS[name](a.workers)
        for e in errs:
            print(f"  FAIL {e}", flush=True)
        print(f"  {'FAIL' if errs else 'ok'}  [{time.time() - t0:.0f} s]", flush=True)
        failed += [name] if errs else []
    print("same: all parts pass" if not failed else f"NOT SAME: {', '.join(failed)}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
