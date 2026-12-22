"""Purpose: Exercise the comparison CLI on small output trees.
Usage:   python -m pytest -q tests/test_compare.py
Reads:   Only temporary study files.
Writes:  Fixtures and reports under tmp_path.
"""
import json
import math
import shutil

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from checks.compare import main

OD = "data/original/OD_example.parquet"
SD = "data/synthetic/SD_cart_example_syn1.parquet"
PNG = "manuscript/figures/fig.png"
JSON = "results/case_study/summary.json"
PAIRS = "results/ari_pairs.parquet"


@pytest.fixture
def trees(tmp_path):
    a, b = tmp_path / "A", tmp_path / "B"
    (a / "results/case_study").mkdir(parents=True)
    (a / "config.json").write_text(json.dumps({"simulation": {"N": 2, "n": 2, "m": 1, "bootstrap_B": 30}}))
    (a / "results/scenario_index.csv").write_text(
        "scenario,p,k,rho,sep,distribution\nexample,2,2,0.4,2,normal\n")
    levels = pa.DictionaryArray.from_arrays([0, 1, 0, 1], ["a", "b", "c"])
    table = pa.table({"X1": [1., 2., math.nan, None], "group": levels, "rep": [1, 1, 2, 2]})
    for path in (OD, SD):
        (a / path).parent.mkdir(parents=True)
        pq.write_table(table, a / path)
    (a / PNG).parent.mkdir(parents=True)
    (a / PNG).write_bytes(b"\x89PNG\r\n\x1a\n")
    (a / JSON).write_text('{"x":[1,2.0],"seconds":4}')
    shutil.copytree(a, b)
    return a, b


def run(trees, *args):
    return main([*args, *map(str, trees)])


def test_identical_and_missing(trees):
    assert run(trees) == 0
    (trees[1] / SD).unlink()
    assert run(trees) == 1


@pytest.mark.parametrize("damage", ["column", "dtype", "order", "levels", "ulp", "null"])
def test_data(trees, damage):
    path = trees[1] / OD
    table = pq.read_table(path)
    if damage == "column":
        table = table.drop(["rep"])
    elif damage == "dtype":
        table = table.set_column(2, "rep", table["rep"].cast(pa.int32()))
    elif damage == "order":
        table = table.take([1, 0, 2, 3])
    elif damage == "levels":
        levels = pa.DictionaryArray.from_arrays([0, 1, 0, 1], ["a", "b", "d"])
        table = table.set_column(1, "group", levels)
    else:
        values = [math.nextafter(1., 2.), 2., math.nan, None] if damage == "ulp" else [1., 2., None, None]
        table = table.set_column(0, "X1", pa.array(values))
    pq.write_table(table, path)
    assert run(trees, "--only", "data") == 1


def test_tolerance_only_on_original_features(trees, tmp_path):
    report = tmp_path / "report.json"
    args = ("--atol-original", "0.5", "--report", str(report))
    table = pq.read_table(trees[1] / OD)
    changed = table.set_column(0, "X1", pa.array([1.25, 2.5, math.nan, None]))
    pq.write_table(changed, trees[1] / OD)
    assert run(trees, *args) == 0
    assert json.loads(report.read_text())["tolerance"] == [
        {"file": OD, "column": "X1", "max_diff": 0.5}]
    pq.write_table(changed, trees[1] / SD)
    assert run(trees, *args) == 1


def test_rows(trees):
    a, b = trees
    for name in ("khat_fidelity_full", "relative_metrics", "ari_pairs", "bootstrap_null", "ari_boot"):
        rows = []
        for rep in (1, 2):
            key = dict(p=2, k=2, rho=0.4, sep=2., distribution="normal", rep=rep, score=rep / 3)
            if name == "bootstrap_null":
                rows.extend(dict(key, b=i, algo=algo) for i in range(30) for algo in ("km", "hc"))
            elif name == "ari_boot":
                rows.extend(dict(key, b=i) for i in range(30))
            else:
                rows.append(dict(key, syn_idx=1))
        for root, records in ((a, rows), (b, rows[::-1])):
            pq.write_table(pa.Table.from_pylist(records), root / f"results/{name}.parquet")
    assert run(trees, "--only", "rows") == 0
    pairs = pq.read_table(b / PAIRS)
    large = pairs.set_column(4, "distribution", pairs["distribution"].cast(pa.large_string()))
    pq.write_table(large, b / PAIRS)
    assert run(trees, "--only", "rows") == 1
    assert run(trees, "--only", "rows", "--allow-string-large") == 0
    pq.write_table(pairs.take([0, 0]), b / PAIRS)
    assert run(trees, "--only", "rows") == 1
    pq.write_table(pairs.take([0, 0]), a / PAIRS)
    assert run(trees, "--only", "rows") == 1


def test_outputs(trees):
    b = trees[1]
    (b / JSON).write_text('{"seconds":1, "x": [1, 2.00]}')
    assert run(trees, "--only", "outputs") == 0
    assert run(trees, "--only", "outputs", "--ignore-json-keys", "") == 1
    (b / JSON).write_text('{"x":[1,2.0000000000000001]}')
    assert run(trees, "--only", "outputs") == 1
    (b / JSON).write_text('{"x":[1,2.0]}')
    (b / PNG).write_bytes(b"\x89PNG\r\n\x1a\x00")
    assert run(trees, "--only", "outputs") == 1


def test_empty(tmp_path):
    assert run((tmp_path, tmp_path)) == 1


def test_nonproper(trees):
    for root in trees:
        (root / "data/synthetic").rename(root / "data/synthetic_nonproper")
        (root / "results/nonproper").mkdir()
        (root / "results/nonproper/summary.json").write_text('{"score":1}')
    args = ("--arm", "nonproper")
    (trees[1] / JSON).write_text("{}")
    assert run(trees, *args) == 0
    (trees[1] / "results/nonproper/summary.json").write_text('{"score":2}')
    assert run(trees, *args) == 1
