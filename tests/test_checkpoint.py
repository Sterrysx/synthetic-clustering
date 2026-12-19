"""Check both scenario key formats, atomic saves and complete merges.

Usage: .venv/bin/python -m pytest tests/test_checkpoint.py
Reads and writes only temporary directories.
"""
import re

import pytest

from analyze import checkpoint
from analyze.checkpoint import ScenarioStore, merge, run_stage, stage_parser
from analyze.design import scenario_key, scenario_tag, unit_list, unit_tag


@pytest.fixture
def store(tmp_path):
    return ScenarioStore(tmp_path, "test")


def test_roundtrip(store):
    tag = scenario_key(2, 2, 0.0, 0.1, "normal")
    assert not store.has(tag)
    store.save(tag, [{"p": 2, "k": 2, "x": 1.0}])
    assert store.has(tag) and store.count() == 1


def test_merge_concatenates_shards(store):
    store.save(scenario_key(2, 2, 0.0, 0.1, "normal"), [{"x": 1.0}, {"x": 2.0}])
    store.save(scenario_key(5, 3, 0.4, 10, "gamma"), [{"x": 9.0}])
    assert sorted(store.load_all()["x"]) == [1.0, 2.0, 9.0]


def test_empty_shard_is_refused(store):
    """Missing inputs must leave the unit available for a retry."""
    with pytest.raises(ValueError, match="0 rows"):
        store.save(scenario_key(2, 2, 0.0, 0.1, "normal"), [])
    assert store.count() == 0          # and nothing was recorded


def test_save_is_atomic_no_temporaries_left(store):
    store.save(scenario_key(2, 2, 0.0, 0.1, "normal"), [{"x": 1.0}])
    assert list(store.dir.glob("*.tmp*")) == []


def test_stale_temporaries_are_cleared(store):
    (store.dir / "junk.tmp999").write_text("x")
    assert store.clear_stale_temporaries() == 1


def test_discard_removes_directory(store):
    store.save(scenario_key(2, 2, 0.0, 0.1, "normal"), [{"x": 1.0}])
    store.discard()
    assert not store.dir.exists()


def test_metrics_tag_is_the_original_filename_stem():
    args = (2, 2, 0.0, 6, "normal")
    assert scenario_tag(*args) == "N1000_p2_k2_rho0_sep6_normal"
    assert scenario_tag(*args) != scenario_key(*args)
    assert scenario_tag is not scenario_key


def test_metrics_unit_tag_carries_the_replicate(store):
    """Two replicates of one scenario must land on separate shards."""
    a = unit_tag(2, 2, 0.0, 6, "normal", 3)
    b = unit_tag(2, 2, 0.0, 6, "normal", 4)
    assert a == "N1000_p2_k2_rho0_sep6_normal_rep3"
    assert a != b and "_rep" in a
    store.save(a, [{"x": 1.0}])
    assert store.has(a) and not store.has(b)


@pytest.mark.parametrize("filename,expected", [
    ("SD_cart_N1000_p2_k2_rho0_sep0.1_normal_syn1", "p2_k2_rho0_sep0.1_normal"),
    ("SD_cart_N1000_p5_k3_rho0.4_sep2_gamma_syn7", "p5_k3_rho0.4_sep2_gamma"),
    ("SD_cart_N1000_p10_k4_rho0_sep10_normal_syn999", "p10_k4_rho0_sep10_normal"),
])
def test_clustering_task_and_row_keys_agree(filename, expected):
    """A parsed filename and the matching DataFrame row give the same key."""
    import pandas as pd

    sd_re = re.compile(
        r"SD_(\w+?)_N(\d+)_p(\d+)_k(\d+)_rho([\d.]+)_sep([\d.]+)_(\w+?)_syn(\d+)")
    m = sd_re.search(filename)

    # Parse the task from a synthetic filename.
    from_task = scenario_key(int(m.group(3)), int(m.group(4)), float(m.group(5)),
                             float(m.group(6)), m.group(7))

    # Read the same fields with NumPy types.
    row = pd.DataFrame([{
        "p": int(m.group(3)), "k": int(m.group(4)),
        "rho": float(m.group(5)), "sep": float(m.group(6)),
        "distribution": m.group(7),
    }]).iloc[0]
    from_row = scenario_key(row["p"], row["k"], row["rho"], row["sep"],
                            row["distribution"])

    assert from_task == from_row == expected


@pytest.mark.parametrize("a,b", [
    ((2, 2, 0, 2, "normal"), (2, 2, 0.0, 2.0, "normal")),      # int vs float
    ((2, 2, 0.4, 10, "gamma"), (2.0, 2.0, 0.4, 10.0, "gamma")),  # all widened
])
def test_numeric_type_does_not_change_the_key(a, b):
    """sep=2 and sep=2.0 are the same scenario and must share one shard.

    Without canonical numbers these would give "sep2" and "sep2.0": two shards
    for one scenario, so a resume would never match and the merged output would
    hold duplicate rows.
    """
    assert scenario_key(*a) == scenario_key(*b)


def test_integral_values_have_no_decimal_point():
    assert scenario_key(2, 2, 0.0, 10.0, "normal") == "p2_k2_rho0_sep10_normal"
    assert scenario_key(2, 2, 0.4, 0.1, "normal") == "p2_k2_rho0.4_sep0.1_normal"


def test_stages_use_separate_directories(tmp_path):
    assert (ScenarioStore(tmp_path, "clustering").dir
            != ScenarioStore(tmp_path, "metrics").dir)


@pytest.mark.parametrize("change", ["config", "missing"])
def test_resume_refuses_unverified_shards(store, tmp_path, monkeypatch, change):
    args = stage_parser("test").parse_args(["--limit", "1"])
    tag = unit_tag(*unit_list()[0][1:])
    config = tmp_path / "config.json"
    config.write_text('{"m": 1}')
    monkeypatch.setattr(checkpoint, "CONFIG", config)
    monkeypatch.setenv("PATH", "")  # An exported copy can run without Git.
    monkeypatch.setattr(checkpoint, "run_pool", lambda fn, todo, workers, label: fn(todo[0]))

    def save(store, unit):
        store.save(unit_tag(*unit[1:]), [{"x": 1}])

    run_stage(args, save, store)
    if change == "config":
        config.write_text('{"m": 2}')
    else:
        (store.dir / "manifest.json").unlink()
    with pytest.raises(SystemExit, match=r"Delete .*\.partial_test"):
        run_stage(args, save, store)
    assert store.has(tag)


def test_merge_refuses_a_wrong_unit_even_when_counts_match(store, tmp_path):
    units = unit_list()[:2]
    store.save(unit_tag(*units[0][1:]), [{"x": 1}])
    store.save("unexpected", [{"x": 2}])
    target = tmp_path / "out.parquet"
    with pytest.raises(ValueError, match="incomplete merge"):
        merge(units, (store, target, 1, None))
    assert store.count() == 2 and not target.exists()


def test_both_ari_tables_must_be_complete_before_writing(tmp_path):
    units = unit_list()[:1]
    tag = unit_tag(*units[0][1:])
    pairs = ScenarioStore(tmp_path, "ari_pairs")
    boot = ScenarioStore(tmp_path, "ari_boot")
    tables = [(pairs, tmp_path / "pairs.parquet", 1, None),
              (boot, tmp_path / "boot.parquet", 2, ["b"])]
    pairs.save(tag, [{"x": 1}])
    with pytest.raises(ValueError, match="incomplete merge"):
        merge(units, *tables)
    boot.save(tag, [{"b": 0}])
    with pytest.raises(ValueError, match="expected 2"):
        merge(units, *tables)
    for store, path, _, _ in tables:
        assert store.has(tag) and not path.exists()
    boot.save(tag, [{"b": 1}, {"b": 0}])
    merge(units, *tables)
    for store, path, _, _ in tables:
        assert path.exists() and not store.dir.exists()
