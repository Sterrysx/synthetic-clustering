"""Filesystem layout, resolved once.

DATA_ROOT is where the generated datasets live. It defaults to the directory
this package sits in, but the datasets are large (2.1 GB) and are typically kept
outside the repo, so override it:

    export SYNTHCLUST_DATA=/path/to/clustering

RESULTS_DIR and FIGURES_DIR are inside the repo and are created on demand.

SYNTHCLUST_ARM selects the synthesis arm. "proper" (the default) is the main
study: syn(..., proper = TRUE). "nonproper" is the same call with proper = FALSE;
R/generate_synthetic.R reads the same variable. Each arm has its own synthetic
folder and its own results folder, so a stage can never resume from, merge or
overwrite the files of the other arm.

SYNTHCLUST_WORKERS sets the worker count of every stage (default: cores - 2).
"""
import os
from pathlib import Path

ARMS = ("proper", "nonproper")
ARM = os.environ.get("SYNTHCLUST_ARM", "proper")
if ARM not in ARMS:
    raise SystemExit(f"SYNTHCLUST_ARM={ARM!r} is not one of {ARMS}")

REPO = Path(__file__).resolve().parents[2]
DATA_ROOT = Path(os.environ.get("SYNTHCLUST_DATA", REPO))
ORIGINAL_DIR = DATA_ROOT / "data" / "original"
FIGURES_DIR = REPO / "manuscript" / "figures"
CONFIG = REPO / "config.json"
WORKERS = int(os.environ.get("SYNTHCLUST_WORKERS", max(1, (os.cpu_count() or 4) - 2)))


def synthetic_dir(arm: str) -> Path:
    return DATA_ROOT / "data" / ("synthetic" if arm == "proper" else f"synthetic_{arm}")


def results_dir(arm: str) -> Path:
    base = REPO / "results"
    return base if arm == "proper" else base / arm


SYNTHETIC_DIR = synthetic_dir(ARM)
RESULTS_DIR = results_dir(ARM)

CLUSTERING_RESULTS = RESULTS_DIR / "clustering_results.parquet"
FIDELITY_RESULTS = RESULTS_DIR / "khat_fidelity_full.parquet"


def main_arm_only(stage: str) -> None:
    """Every stage that writes manuscript tables, figures or text calls this."""
    if ARM != "proper":
        raise SystemExit(f"{stage} writes manuscript files from the proper arm; "
                         f"unset SYNTHCLUST_ARM (it is {ARM!r})")


def require(path: Path, hint: str = "") -> Path:
    """Fail loudly and early rather than deep inside a worker process."""
    if not path.exists():
        msg = f"missing input: {path}"
        if hint:
            msg += f"\n  {hint}"
        raise FileNotFoundError(msg)
    return path
