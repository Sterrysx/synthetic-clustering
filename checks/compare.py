"""Purpose: Compare two study output trees independently of the stage code.
Usage:   python -m checks.compare [--only data,rows,outputs] A B [--report report.json]
Reads:   config.json, results/scenario_index.csv, data/, results/ and manuscript/.
Writes:  A summary on stdout and the optional JSON report.
"""
import argparse
import csv
from decimal import Decimal
from itertools import product, zip_longest
import json
import math
from pathlib import Path
import re
import resource
import sys
import time

import analyze  # pins one thread per process before NumPy and Arrow load
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[1]
SCENARIO = ("p", "k", "rho", "sep", "distribution")
TABLES = {
    "khat_fidelity_full": ("syn_idx",),
    "relative_metrics": ("syn_idx",),
    "bootstrap_null": ("b", "algo"),
    "ari_pairs": ("syn_idx",),
    "ari_boot": ("b",),
}
PARTS = ("data", "rows", "outputs")


def main(argv=None):
    """PRE: A is the reference. POST: return zero only for a nonempty match."""
    start = time.perf_counter()
    # 1. Select the arm and comparison rules.
    args = arguments(argv)
    report = dict(reference=str(args.a), candidate=str(args.b), arm=args.arm,
                  counts={}, notes=[], tolerance=[], ignored_keys=args.ignore_json_keys)
    try:
        # 2. Compare each selected part.
        compare_trees(args, report)
        if not report["counts"]:
            raise ValueError("empty comparison")
    except (OSError, ValueError, KeyError, TypeError, csv.Error, pa.ArrowException) as error:
        report["error"] = str(error)

    # 3. Report the first failure and the cost of the run.
    report["ok"] = "error" not in report
    report["elapsed_seconds"] = round(time.perf_counter() - start, 3)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report["peak_rss_mib"] = round(rss / (1024**2 if sys.platform == "darwin" else 1024), 1)
    for note in report["notes"]:
        print("NOTE", note)
    for entry in report["tolerance"]:
        print("Tolerance used", entry)
    if args.report:
        try:
            args.report.write_text(json.dumps(report, indent=2) + "\n")
        except OSError as error:
            print(f"Cannot write report: {error}")
            report["ok"] = False
            report.setdefault("error", "report write failed")
    print("PASS" if report["ok"] else f"FAIL {report['error']}")
    print(f"Elapsed {report['elapsed_seconds']} s, peak RSS {report['peak_rss_mib']} MiB")
    return int(not report["ok"])


def arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.add_argument("--arm", choices=("proper", "nonproper"), default="proper")
    parser.add_argument("--only", help="comma-separated parts: data,rows,outputs (default: all available)")
    parser.add_argument("--m", type=int, help="check the first M synthetic draws per scenario")
    parser.add_argument("--atol-original", type=float, default=0,
                        help="absolute tolerance for original X columns only (default: 0)")
    parser.add_argument("--allow-string-large", action="store_true",
                        help="note string width changes in result tables and continue")
    parser.add_argument("--ignore-json-keys", default="_description,seconds,data_dir",
                        help="comma-separated keys to skip (default: %(default)s)")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    if args.only is not None:
        args.only = set(args.only.split(","))
        if args.only.difference(PARTS):
            parser.error("--only must select from data,rows,outputs")
    if args.m is not None and args.m < 1:
        parser.error("--m must be positive")
    if not math.isfinite(args.atol_original) or args.atol_original < 0:
        parser.error("--atol-original must be finite and nonnegative")
    args.ignore_json_keys = list(filter(None, args.ignore_json_keys.split(",")))
    return args


def compare_trees(args, report):
    """PRE: validated CLI options. POST: count complete parts or raise on the first failure."""
    roots = (args.a, args.b)
    results, synthetic = Path("results"), Path("data/synthetic")
    if args.arm == "nonproper":
        results /= "nonproper"
        synthetic = Path("data/synthetic_nonproper")
    tables = [results / f"{name}.parquet" for name in TABLES]
    parts = args.only
    if parts is None:
        parts = set()
        if any((root / path).exists() for root in roots for path in (Path("data/original"), synthetic)):
            parts.add("data")
        if any((root / path).exists() for root in roots for path in tables):
            parts.add("rows")

    if parts & {"data", "rows"}:
        sim, scenarios = design(args.a)
    if "data" in parts:
        count = compare_data(args, report, synthetic, sim, scenarios)
        report["counts"]["data"] = count
        print(f"data: {count} files")
    if "rows" in parts:
        for path in tables:
            compare_parquet(args, report, path, sim, scenarios)
        report["counts"]["rows"] = len(tables)
    if args.only is None or "outputs" in parts:
        expected, found = (output_paths(root, results) for root in roots)
        if args.only is None and not expected and not found:
            return
        print("Ignoring JSON keys:", ", ".join(args.ignore_json_keys) or "none")
        for path in sorted(found - expected):
            report["notes"].append(f"{path} only in B")
        if not expected:
            raise ValueError("outputs: empty comparison")
        for path in sorted(expected):
            compare_output(args, path)
        report["counts"]["outputs"] = len(expected)
        print(f"outputs: {len(expected)} files")


def design(root):
    """PRE: reference or repo has the design. POST: unique filenames and scenario keys."""
    def source(path):
        return root / path if (root / path).exists() else REPO / path

    config = json.loads(source("config.json").read_text())
    sim = config["simulation"]
    if any(type(sim[k]) is not int or sim[k] < 1 for k in ("N", "n", "m")):
        raise ValueError("config.json: expected positive integer N, n and m")
    index = source("results/scenario_index.csv")
    scenarios = {}
    with index.open(newline="") as stream:
        for row in csv.DictReader(stream):
            tag = row["scenario"]
            if not tag or Path(tag).name != tag or tag in scenarios:
                raise ValueError(f"{index}: invalid or duplicate scenario {tag!r}")
            scenarios[tag] = (int(row["p"]), int(row["k"]), float(row["rho"]),
                              float(row["sep"]), row["distribution"])
    if not scenarios or len(set(scenarios.values())) != len(scenarios):
        raise ValueError(f"{index}: empty or duplicate scenario keys")
    if "parameters" in config:
        p = config["parameters"]
        grid = product(p["p"], p["k"], p["rho"], p["separation"],
                       [d["name"] for d in p["distribution"]])
        if set(grid) != set(scenarios.values()):
            raise ValueError(f"{index}: scenario keys differ from config.json")
    return sim, scenarios


def compare_data(args, report, synthetic, sim, scenarios):
    """PRE: validated design. POST: every expected dataset matches in row order."""
    m = args.m or sim["m"]
    if m > sim["m"]:
        raise ValueError("--m exceeds config.json m")
    original = Path("data/original")
    count = 0
    for folder, pattern in ((original, "OD_*.parquet"), (synthetic, "SD_cart_*.parquet")):
        if folder == original:
            expected = {f"OD_{tag}.parquet" for tag in scenarios}
        else:
            expected = {f"SD_cart_{tag}_syn{i}.parquet" for tag in scenarios for i in range(1, m + 1)}
        for root in (args.a, args.b):
            for file in (root / folder).glob(pattern):
                if file.name in expected:
                    continue
                draw = re.fullmatch(r"SD_cart_(.+)_syn([1-9]\d*)", file.stem)
                if (folder == synthetic and draw and draw[1] in scenarios
                        and m < int(draw[2]) <= sim["m"]):
                    continue
                raise ValueError(f"unexpected file {file}")
        for name in sorted(expected):
            compare_parquet(args, report, folder / name, sim)
            count += 1
    return count


def compare_parquet(args, report, path, sim, scenarios=None):
    """PRE: result tables have a scenario index. POST: compare one pair in memory."""
    try:
        keys = SCENARIO + ("rep",) + TABLES[path.stem] if scenarios is not None else ()
        with pq.ParquetFile(args.a / path) as left, pq.ParquetFile(args.b / path) as right:
            check_schema(left, right, keys, args.allow_string_large, report, path)
            a, b = left.read(use_threads=False), right.read(use_threads=False)
        if len(a) != len(b):
            raise ValueError(f"row count {len(a)} != {len(b)}")
        if keys:
            order = [(key, "ascending") for key in keys]
            a, b = a.sort_by(order), b.sort_by(order)
            check_product(a, b, keys, sim, scenarios)
        elif len(a) != sim["N"] * sim["n"]:
            raise ValueError(f"{len(a)} rows in A, expected {sim['N'] * sim['n']}")
        for name in a.column_names:
            if name not in keys:
                compare_column(a, b, name, keys, path, args.atol_original, report)
        if keys:
            print(f"{path}: {len(a)} rows")
    except (OSError, ValueError, pa.ArrowException) as error:
        raise ValueError(f"{path}: {error}") from error


def check_schema(left, right, keys, allow_string_large, report, path):
    a, b = left.schema_arrow, right.schema_arrow
    if a.names != b.names or len(set(a.names)) != len(a.names):
        raise ValueError(f"ordered columns must be unique and equal: {a.names} vs {b.names}")
    if missing := set(keys).difference(a.names):
        raise ValueError(f"missing key columns {sorted(missing)}")
    for x, y in zip(a, b):
        if x == y:
            continue
        widths = {x.type, y.type} == {pa.string(), pa.large_string()}
        if keys and allow_string_large and widths and x.nullable == y.nullable:
            report["notes"].append(f"{path}: column {x.name}: {x.type} vs {y.type}")
        else:
            raise ValueError(f"column {x.name}: {x} != {y}")
    if not left.schema.equals(right.schema):
        for i in range(len(left.schema)):
            x, y = left.schema.column(i), right.schema.column(i)
            if not x.equals(y):
                raise ValueError(f"column {x.name}: {x} != {y}")
        raise ValueError("different Parquet schemas")


def check_product(a, b, keys, sim, scenarios):
    """Matching the sorted product row for row proves completeness and uniqueness."""
    axes = {"rep": range(1, sim["n"] + 1), "syn_idx": range(1, sim["m"] + 1),
            "b": range(sim["bootstrap_B"]), "algo": ("hc", "km")}
    size = len(scenarios) * math.prod(len(axes[k]) for k in keys if k in axes)
    if len(a) != size:
        raise ValueError(f"{len(a)} rows, expected {size}")
    rows = np.arange(size)
    stride = size // len(scenarios)
    columns = dict(zip(SCENARIO, zip(*sorted(scenarios.values())))) | axes
    # Each axis cycles once per preceding combination. Scenario fields move together.
    for key in keys:
        if key in axes:
            stride //= len(axes[key])
        values = pa.array(columns[key])
        expected = values.take((rows // stride) % len(values))
        for side, table in (("A", a), ("B", b)):
            equal = pc.equal(table[key], expected)
            diff = pc.index(pc.fill_null(equal, False), False).as_py()
            if diff >= 0:
                raise ValueError(f"{side}: duplicate or unexpected key {row_key(table, keys, diff)}, "
                                 f"column {key}: {table[key][diff]} != expected {expected[diff]}")


def row_key(table, keys, i):
    return {key: table[key][i].as_py() for key in keys} if keys else i


def compare_column(a, b, name, keys, path, atol, report):
    x, y = a[name], b[name]
    if pa.types.is_dictionary(x.type):
        levels = x.combine_chunks().dictionary, y.combine_chunks().dictionary
        if not levels[0].equals(levels[1]):
            raise ValueError(f"column {name}: levels {levels[0].to_pylist()} != {levels[1].to_pylist()}")
    if x.equals(y):
        return
    same = pc.or_(pc.fill_null(pc.equal(x, y), False), pc.and_(x.is_null(), y.is_null()))
    if pa.types.is_floating(x.type):
        same = pc.or_(same, pc.fill_null(pc.and_(pc.is_nan(x), pc.is_nan(y)), False))
    diff = pc.indices_nonzero(pc.invert(same))
    if not len(diff):
        return
    i = diff[0].as_py()
    if (atol and path.parent == Path("data/original") and re.fullmatch(r"X[1-9]\d*", name)
            and (pa.types.is_floating(x.type) or pa.types.is_integer(x.type))):
        maximum = 0
        for i in diff.to_pylist():
            u, v = x[i].as_py(), y[i].as_py()
            if u is None or v is None or not abs(u - v) <= atol:
                break
            maximum = max(maximum, abs(u - v))
        else:
            report["tolerance"].append(dict(file=str(path), column=name, max_diff=maximum))
            return
    raise ValueError(f"key {row_key(a, keys, i)}, column {name}: {x[i].as_py()!r} != {y[i].as_py()!r}")


def output_paths(root, results):
    """Collect generated outputs for the selected arm, including shared manuscript files."""
    patterns = ("manuscript/tables/*.tex", "manuscript/supp_table.tex",
                "manuscript/figures/*.pdf", "manuscript/figures/*.png",
                f"{results}/*.md", f"{results}/**/*.json", f"{results}/case_study/*.csv")
    if results == Path("results/nonproper"):
        patterns += ("results/case_study/*_nonproper*.csv", "results/case_study/*_nonproper*.json",
                     "results/arm_split.json")
    return {file.relative_to(root) for pattern in patterns for file in root.glob(pattern)
            if file.is_file() and not (results == Path("results") and
                                       file.is_relative_to(root / "results/nonproper"))}


def compare_output(args, path):
    """PRE: path is relative to A and B. POST: identical bytes or equal JSON values."""
    try:
        a, b = ((root / path).read_bytes() for root in (args.a, args.b))
        if path.suffix == ".json":
            compare_json(json.loads(a, parse_float=Decimal), json.loads(b, parse_float=Decimal),
                         args.ignore_json_keys)
        elif a != b:
            for i, (x, y) in enumerate(zip_longest(a, b)):
                if x != y:
                    raise ValueError(f"byte {i}: {x} != {y}")
    except (OSError, ValueError) as error:
        raise ValueError(f"{path}: {error}") from error


def compare_json(a, b, ignore, key="$"):
    if isinstance(a, dict) and isinstance(b, dict):
        for name in sorted((a.keys() | b.keys()).difference(ignore)):
            if name not in a or name not in b:
                raise ValueError(f"{key}.{name}: missing in {'A' if name not in a else 'B'}")
            compare_json(a[name], b[name], ignore, f"{key}.{name}")
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            raise ValueError(f"{key}: length {len(a)} != {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            compare_json(x, y, ignore, f"{key}[{i}]")
    elif type(a) is not type(b) or a != b:
        raise ValueError(f"{key}: {a!r} != {b!r}")


if __name__ == "__main__":
    sys.exit(main())
