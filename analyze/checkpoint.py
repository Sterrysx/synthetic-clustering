"""Purpose: Run independent units and resume from complete Parquet shards.
Usage: from analyze.checkpoint import ScenarioStore, run_stage, merge
Reads: One shard per completed unit in results/.partial_<stage>/.
Writes: Atomic checkpoints and merged tables in the selected results directory.
"""
import argparse
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path

import pandas as pd

from .design import REPO, RESULTS_DIR, WORKERS, unit_list, unit_tag


def write_table(frame, target):
    """Replace the target only after its complete Parquet file is on disk."""
    temp = target.with_suffix(f".tmp{os.getpid()}")
    frame.to_parquet(temp, index=False)
    os.replace(temp, target)


class ScenarioStore:
    """One directory per stage, one shard per unit."""

    def __init__(self, results_dir, stage):
        self.dir = Path(results_dir) / f".partial_{stage}"
        self.dir.mkdir(parents=True, exist_ok=True)

    def path(self, tag):
        return self.dir / f"{tag}.parquet"

    def has(self, tag):
        return self.path(tag).exists()

    def save(self, tag, rows):
        """Refuse empty units so missing inputs cannot look complete on resume."""
        if len(rows) == 0:
            raise ValueError(f"refusing to checkpoint scenario {tag!r} with 0 rows")
        write_table(pd.DataFrame(rows), self.path(tag))

    def load_all(self, rows_per_unit=None):
        """Read shards in filename order, checking each size before concatenation."""
        frames = []
        for path in sorted(self.dir.glob("*.parquet")):
            frame = pd.read_parquet(path)
            if frame.empty or (rows_per_unit is not None and len(frame) != rows_per_unit):
                raise ValueError(f"{path}: {len(frame)} rows, expected {rows_per_unit}")
            frames.append(frame)
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def count(self):
        return len(list(self.dir.glob("*.parquet")))

    def clear_stale_temporaries(self):
        stale = list(self.dir.glob("*.tmp*"))
        for path in stale:
            path.unlink()
        return len(stale)

    def discard(self):
        shutil.rmtree(self.dir)


def _sample_index(value):
    if RESULTS_DIR.resolve().is_relative_to((REPO / "results").resolve()):
        raise argparse.ArgumentTypeError("--units requires a scratch SYNTHCLUST_RESULTS directory")
    return int(value)


def stage_parser(description):
    """Shared controls for the three parallel stages."""
    parser = argparse.ArgumentParser(description=description,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=WORKERS, help="worker processes")
    parser.add_argument("--restart", action="store_true", help="discard this stage's shards")
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--limit", type=int, default=0, help="first N units, shards only")
    subset.add_argument("--units", type=_sample_index, nargs="+", help=argparse.SUPPRESS)
    return parser


def run_pool(fn, todo, workers, label):
    """Run pending units in parallel and propagate worker failures."""
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(fn, u) for u in todo]
        for i, f in enumerate(as_completed(futures), 1):
            f.result()
            if i % 24 == 0 or i == len(todo):
                el = time.time() - t0
                print(f"[{label}] {i}/{len(todo)} units  {el:.0f}s  "
                      f"eta={el / i * (len(todo) - i):.0f}s", flush=True)


def run_stage(args, worker, *stores):
    """Skip a unit only when each store has its shard. Leave limited runs unmerged."""
    units = unit_list()
    if args.workers < 1 or args.limit < 0:
        raise SystemExit("--workers must be positive and --limit must be nonnegative")
    if args.units:
        if len(set(args.units)) != len(args.units) or not all(0 <= i < len(units) for i in args.units):
            raise SystemExit("--units requires distinct zero-based indices")
        units = [units[i] for i in args.units]
    if args.limit:
        units = units[:args.limit]
    for store in stores:
        if args.restart:
            store.discard()
            store.dir.mkdir()
        store.clear_stale_temporaries()
    todo = [u for u in units if not all(store.has(unit_tag(*u[1:])) for store in stores)]
    label = stores[0].dir.name.removeprefix(".partial_")
    print(f"[{label}] units={len(units)} todo={len(todo)}", flush=True)
    if todo:
        run_pool(partial(worker, *stores), todo, args.workers, label)
    return [] if args.limit else units


def merge(units, *tables):
    """Validate all tables before writing any. Keep all shards until every write succeeds."""
    expected = {unit_tag(*u[1:]) for u in units}
    ready = []
    for store, target, rows_per_unit, order in tables:
        found = {path.stem for path in store.dir.glob("*.parquet")}
        if not expected or found != expected:
            raise ValueError(f"{target}: incomplete merge, {len(expected - found)} missing "
                             f"and {len(found - expected)} unexpected shards")
        frame = store.load_all(rows_per_unit)
        if order:
            frame = frame.sort_values(order).reset_index(drop=True)
        ready.append((store, target, frame))
    for _, target, frame in ready:
        write_table(frame, target)
        print("wrote", target, frame.shape, flush=True)
    for store, _, _ in ready:
        store.discard()
