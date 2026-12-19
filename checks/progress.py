"""Purpose: Count finished files and estimate time left from checkpoint times.
Usage:   .venv/bin/python -m checks.progress [--watch | --require 01 02]
Reads:   config.json, datasets, checkpoints, results and manuscript files.
Writes:  Nothing.
"""
import argparse
from datetime import timedelta
from itertools import permutations
import os
import sys
import time

from analyze.design import (ARM, N_DATASETS, N_SYN, ORIGINAL_DIR, REPO, RESULTS_DIR,
                            SYNTHETIC_DIR, results_dir)
from .verify import expected_names

PAPER = REPO / "manuscript"
CASE = results_dir("proper") / "case_study"
SUFFIX = "" if ARM == "proper" else "_nonproper"
ORDERS = ["_" + "-".join(order) for order in permutations(("glucose", "insulin", "sspg"))]
TAGS = ["", *ORDERS[1:]]
DRAWS = [CASE / f"diabetes_synthetic{SUFFIX}{tag}.csv" for tag in ["", *ORDERS]]
TABLES = ("tab_case tab_factors tab_floor tab_null tabS_ari tabS_baseline tabS_collapse "
          "tabS_floor tabS_n50 tabS_null_capped tabS_orders tabS_range tabS_scalefree").split()
FIGURES = ("fig_balance fig_diabetes fig_distribution fig_fidelity fig_gamma fig_normal "
           "fig_recovery figS_heatmap figS_scaling").split()
STAGES = {
    "00": "Setup", "01": "Original", "02": "Synthetic", "03": "Case synthesis",
    "04": "Fidelity", "05-boot": "05 Bootstrap", "05-relative": "05 Relative",
    "06": "ARI", "07": "Case analysis", "08": "Numbers", "09": "Tables",
    "10": "Figures", "manuscript": "Papers", "split": "Arm split", "case-table": "Case table",
}
SHARDS = {"04": ("metrics",), "05-boot": ("bootstrap_null",), "05-relative": ("relative_metrics",),
          "06": ("ari_pairs", "ari_boot")}


def outputs():
    """Return all required stage outputs other than the two dataset collections."""
    files = {
        "00": [REPO / ".venv/bin/python"],
        "03": [CASE / "diabetes_original.csv", CASE / f"diabetes_synth_info{SUFFIX}.json",
               *DRAWS],
        "04": [RESULTS_DIR / "khat_fidelity_full.parquet"],
        "05-boot": [RESULTS_DIR / "bootstrap_null.parquet"],
        "05-relative": [RESULTS_DIR / "relative_metrics.parquet"],
        "06": [RESULTS_DIR / f"ari_{name}.parquet" for name in ("pairs", "boot")],
        "07": [CASE / f"diabetes_{name}{SUFFIX}{tag}.{ext}" for tag in TAGS
               for name, ext in (("draws", "csv"), ("summary", "json"))],
        "08": [RESULTS_DIR / f"{name}_summary.json" for name in ("fullrange", "bootstrap", "ari")],
        "09": [RESULTS_DIR / "bootstrap_results_tables.md"],
    }
    if ARM == "proper":
        files["08"].append(RESULTS_DIR / "v5_extra_numbers.json")
        files["09"].extend([PAPER / "supp_table.tex", *(PAPER / "tables" / f"{t}.tex" for t in TABLES)])
        files["10"] = [PAPER / "figures" / f"{f}.{ext}" for f in FIGURES for ext in ("pdf", "png")]
        files["manuscript"] = [PAPER / f"{doc}.pdf" for doc in ("main", "supplementary")]
    else:
        files["split"] = [results_dir("proper") / "arm_split.json", PAPER / "tables/tabS_arms.tex"]
        files["case-table"] = [PAPER / f"tables/{t}_nonproper.tex" for t in ("tab_case", "tabS_orders")]
    return files


def inventory(stage):
    """Return completed files, expected count and a missing or unexpected name."""
    if stage in ("01", "02"):
        folder = ORIGINAL_DIR if stage == "01" else SYNTHETIC_DIR
        want = expected_names(folder)
        found = set()
        if folder.is_dir():
            with os.scandir(folder) as entries:
                found = {f.name for f in entries if f.name.endswith(".parquet") and f.is_file()}
        if extra := found - want:
            return [], len(want), f"unexpected {folder / min(extra)}"
        missing = want - found
        if missing:
            return [folder / f for f in found], len(want), f"missing {folder / min(missing)}"
        return found, len(want), ""
    paths = outputs()[stage]
    done = [p for p in paths if p.is_file() and p.stat().st_size]
    missing = next((p for p in paths if p not in done), None)
    return done, len(paths), f"missing or empty {missing}" if missing else ""


def eta(paths, total):
    """Estimate throughput from completed files. A merge can remove shards mid-scan."""
    times = []
    for path in paths:
        try:
            times.append(path.stat().st_mtime)
        except FileNotFoundError:
            continue
    if len(times) < 2 or max(times) == min(times):
        return ""
    rate = (len(times) - 1) / (max(times) - min(times))
    return f"{rate:.3g}/s  ETA {timedelta(seconds=round(max(0, total - len(times)) / rate))}"


def show():
    print(f"{ARM} arm, m = {N_SYN}")
    complete = True
    files = outputs()
    for stage, label in STAGES.items():
        if stage not in ("01", "02") and stage not in files:
            continue
        done, total, problem = inventory(stage)
        if problem and stage in SHARDS:
            groups = [{p.name for p in (RESULTS_DIR / f".partial_{name}").glob("*.parquet")}
                      for name in SHARDS[stage]]
            folder = RESULTS_DIR / f".partial_{SHARDS[stage][-1]}"
            done, total = [folder / name for name in set.intersection(*groups)], N_DATASETS
        if stage.isdigit():
            label = f"{stage} {label}"
        state = "done" if not problem else "pending"
        if problem and done and (stage in SHARDS or stage in ("01", "02")):
            state = eta(done, total) or "partial"
        print(f"{label:20} {len(done):6}/{total:<6} {state}")
        complete &= not problem
    return complete


def main():
    # 1. Select a single check or a progress display.
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--require", nargs="+", choices=["01", "02", *outputs()])
    mode.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    if args.require:
        for stage in args.require:
            done, total, problem = inventory(stage)
            if problem:
                sys.exit(f"{stage}: {len(done)}/{total}, {problem}")
        return

    # 2. Print once for pipes and refresh interactive watches until complete.
    while not show() and args.watch and sys.stdout.isatty():
        time.sleep(5)
        print("\033[2J\033[H", end="")


if __name__ == "__main__":
    main()
