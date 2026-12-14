"""Checkpoint store, so a killed analysis stage resumes instead of restarting.

Usage:
    from synthclust.checkpoint import ScenarioStore, scenario_tag
    store = ScenarioStore(RESULTS_DIR, "clustering")
    if not store.has(tag): store.save(tag, rows)
    df = store.load_all(); store.discard()

Reads and writes parquet shards in <results>/.partial_<stage>/, one per unit.

The analysis stages are parallel over independent units. A unit is one design
scenario (run_clustering, 144 units) or one (scenario, replicate)
(recompute_metrics and later stages, 720 units). Each unit's rows go to their own
parquet file as soon as the unit finishes. A restart reads what is already there
and computes only the missing units. The final result is the concatenation.

Writes are atomic (temp file + os.replace). A kill during a write cannot leave
a partial file that a later run would take for a finished unit.

The stage removes the shard directory once the merged output is written, so a
successful run leaves no clutter.
"""
import os
import shutil
from pathlib import Path

import pandas as pd


def _num(v) -> str:
    """Canonical string for a numeric key component.

    A key can be built from values of different types: int or float, Python or
    numpy (for example values parsed from a filename, or read from a DataFrame).
    Without this, sep=2 and sep=2.0 would give "sep2" and "sep2.0": two shards
    for one scenario, and a resume that never matches. Whole numbers have no
    decimal point; other values use the shortest repr.
    """
    f = float(v)
    return str(int(f)) if f.is_integer() else repr(f)


def scenario_tag(p, k, rho, sep, dist) -> str:
    """Filename-safe identifier for one design cell.

    Numeric components are canonicalised, so int/float and python/numpy variants
    of the same value all map to one key.
    """
    return (f"p{_num(p)}_k{_num(k)}_rho{_num(rho)}"
            f"_sep{_num(sep)}_{dist}")


class ScenarioStore:
    """Directory of parquet shards, one per unit of one stage."""

    def __init__(self, results_dir, stage: str):
        self.dir = Path(results_dir) / f".partial_{stage}"
        self.dir.mkdir(parents=True, exist_ok=True)

    def path(self, tag: str) -> Path:
        return self.dir / f"{tag}.parquet"

    def has(self, tag: str) -> bool:
        return self.path(tag).exists()

    def save(self, tag: str, rows) -> None:
        """Write one unit's rows atomically.

        Refuses an empty row list. An empty result means the inputs were missing
        (for example, synthesis had not yet written that unit's SD files), not
        that the unit is finished. Saving it would make every restart skip the
        unit and drop it from the merged output without warning.
        """
        if len(rows) == 0:
            raise ValueError(
                f"refusing to checkpoint scenario {tag!r} with 0 rows: "
                "its input data is probably missing"
            )
        target = self.path(tag)
        tmp = target.with_suffix(f".tmp{os.getpid()}")
        pd.DataFrame(rows).to_parquet(tmp, index=False)
        os.replace(tmp, target)

    def load_all(self) -> pd.DataFrame:
        shards = sorted(self.dir.glob("*.parquet"))
        if not shards:
            return pd.DataFrame()
        frames = [pd.read_parquet(s) for s in shards]
        frames = [f for f in frames if not f.empty]
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True)

    def count(self) -> int:
        return len(list(self.dir.glob("*.parquet")))

    def clear_stale_temporaries(self) -> int:
        n = 0
        for f in self.dir.glob("*.tmp*"):
            f.unlink()
            n += 1
        return n

    def discard(self) -> None:
        """Remove the shard directory. Call it only after a complete merge."""
        shutil.rmtree(self.dir, ignore_errors=True)
