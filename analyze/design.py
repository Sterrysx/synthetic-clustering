"""Purpose: Resolve study paths, unit order, worker counts and bootstrap seeds.
Usage: from analyze.design import RESULTS_DIR, unit_list
Reads: config.json and the SYNTHCLUST_ARM, SYNTHCLUST_WORKERS, SYNTHCLUST_DATA
       (parent of data/) and SYNTHCLUST_RESULTS (results directory) settings.
Writes: Nothing.
"""
import itertools
import json
import os
from pathlib import Path

ARMS = ("proper", "nonproper")
ARM = os.environ.get("SYNTHCLUST_ARM", "proper")
if ARM not in ARMS:
    raise SystemExit(f"SYNTHCLUST_ARM={ARM!r} is not one of {ARMS}")

REPO = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("SYNTHCLUST_DATA", REPO))
ORIGINAL_DIR = DATA_ROOT / "data" / "original"
FIGURES_DIR = REPO / "manuscript" / "figures"
CONFIG = REPO / "config.json"
WORKERS = int(os.environ.get("SYNTHCLUST_WORKERS", max(1, (os.cpu_count() or 4) - 2)))


def synthetic_dir(arm: str) -> Path:
    return DATA_ROOT / "data" / ("synthetic" if arm == "proper" else f"synthetic_{arm}")


def results_dir(arm: str) -> Path:
    base = Path(os.environ.get("SYNTHCLUST_RESULTS", REPO / "results"))
    return base if arm == "proper" else base / arm


SYNTHETIC_DIR = synthetic_dir(ARM)
RESULTS_DIR = results_dir(ARM)

CLUSTERING_RESULTS = RESULTS_DIR / "clustering_results.parquet"
FIDELITY_RESULTS = RESULTS_DIR / "khat_fidelity_full.parquet"


def main_arm_only(stage: str) -> None:
    """Exit unless the arm is "proper".

    Every stage that writes manuscript tables, figures or text calls this.
    """
    if ARM != "proper":
        raise SystemExit(f"{stage} writes manuscript files from the proper arm; "
                         f"unset SYNTHCLUST_ARM (it is {ARM!r})")


def require(path: Path, hint: str = "") -> Path:
    """Return path if it exists, else raise FileNotFoundError (with hint).

    Fails early, not deep inside a worker process.
    """
    if not path.exists():
        msg = f"missing input: {path}"
        if hint:
            msg += f"\n  {hint}"
        raise FileNotFoundError(msg)
    return path


_config = json.loads(CONFIG.read_text())
_simulation = _config["simulation"]
_params = _config["parameters"]
N_OBS = _simulation["N"]
N_SYN = _simulation["m"]
REPS = list(range(1, _simulation["n"] + 1))
BASE_SEED = _simulation["bootstrap_seed"]
BOOTSTRAP_B = _simulation["bootstrap_B"]
# Both arms use the same case bootstrap, seeded as in the proper arm.
CASE_BOOTSTRAP_SEED = _config["case_study"]["seed_proper"]
CASE_B = _config["case_study"]["B"]
KEYS = ["p", "k", "rho", "sep", "distribution", "rep"]
SCEN = KEYS[:-1]
# This product order sets the zero-based scenario index in each bootstrap seed.
GRID_SCEN = list(itertools.product(
    _params["p"], _params["k"], _params["rho"], _params["separation"],
    [d["name"] for d in _params["distribution"]],
))
N_DATASETS = len(GRID_SCEN) * len(REPS)


def _num(v) -> str:
    f = float(v)
    return str(int(f)) if f.is_integer() else repr(f)


def scenario_key(p, k, rho, sep, dist) -> str:
    """Filename-safe identifier for one design cell.

    Numeric components are canonicalised, so int/float and python/numpy variants
    of the same value all map to one key.
    """
    return (f"p{_num(p)}_k{_num(k)}_rho{_num(rho)}"
            f"_sep{_num(sep)}_{dist}")


def scenario_tag(p, k, rho, sep, dist):
    """Return the common filename stem for original and synthetic data."""
    return f"N{N_OBS}_{scenario_key(p, k, rho, sep, dist)}"


def unit_tag(p, k, rho, sep, dist, rep):
    """Return the shard key for one scenario and replicate."""
    return f"{scenario_tag(p, k, rho, sep, dist)}_rep{rep}"


def unit_list(reps=REPS):
    """Enumerate the complete grid before selecting units for a run."""
    return [(s, *g, r) for s, g in enumerate(GRID_SCEN) for r in reps]


def bootstrap_indices(s, rep, b, N):
    """Draw N rows with replacement for resample b of one original replicate."""
    import numpy as np

    return np.random.default_rng([BASE_SEED, s, rep, b]).integers(0, N, N)
