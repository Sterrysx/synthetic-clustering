"""Purpose: Smoke-test resume and failure through the relative metrics CLI.
Usage:   .venv/bin/python -m pytest -q tests/test_resume.py
Reads:   Tiny original and synthetic Parquet fixtures under tmp_path.
Writes:  Checkpoints and merged tables under tmp_path.
"""
import json
import os
import signal
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import pytest

from analyze.design import scenario_tag, unit_list


@pytest.fixture
def study(tmp_path):
    tag = scenario_tag(*unit_list()[0][1:-1])
    original = tmp_path / "data/original"
    synthetic = tmp_path / "data/synthetic"
    original.mkdir(parents=True)
    synthetic.mkdir()
    frame = pd.DataFrame(np.random.default_rng(16).normal(size=(200, 2)), columns=["X1", "X2"])
    frame["rep"] = np.repeat(range(1, 6), 40)
    frame["group"] = np.tile([1, 2], 100)
    frame.to_parquet(original / f"OD_{tag}.parquet")
    frame.to_parquet(synthetic / f"SD_cart_{tag}_syn1.parquet")
    return tmp_path


def stage(root, folder, workers, *selection):
    env = dict(os.environ, SYNTHCLUST_ARM="proper",
               SYNTHCLUST_DATA=str(root), SYNTHCLUST_RESULTS=str(root / folder))
    return subprocess.Popen(
        [sys.executable, "-m", "analyze.05_floor", "relative", "--draws", "1",
         "--workers", str(workers), *(selection or ("--units", "0", "1", "2", "3", "4"))],
        env=env, start_new_session=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def test_resume_with_matching_manifest(study):
    shards = study / "resume/.partial_relative_metrics"
    with stage(study, "resume", 1) as proc:
        deadline = time.monotonic() + 8
        while not any(shards.glob("*.parquet")) and proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.005)
        os.killpg(proc.pid, signal.SIGINT)
        proc.communicate(timeout=5)
        assert proc.returncode != 0
    completed = len(list(shards.glob("*.parquet")))
    assert 0 < completed < 5
    manifest = json.loads((shards / "manifest.json").read_text())
    assert manifest["arm"] == "proper"
    assert manifest["data_dir"] == str((study / "data").resolve())
    assert "05_floor.py" in manifest["source_sha256"]
    for folder, workers in [("resume", 2), ("full", 1)]:
        with stage(study, folder, workers) as proc:
            log, _ = proc.communicate(timeout=8)
            assert proc.returncode == 0, log
            assert f"todo={5 - completed if folder == 'resume' else 5}" in log
    tables = [pd.read_parquet(study / folder / "relative_metrics.parquet") for folder in ("resume", "full")]
    pd.testing.assert_frame_equal(*tables, check_exact=True)


def test_missing_input(study):
    with stage(study, "failed", 1, "--limit", "2") as proc:
        log, _ = proc.communicate(timeout=8)
        assert proc.returncode == 0, log
    shards = list((study / "failed/.partial_relative_metrics").glob("*.parquet"))
    assert len(shards) == 2
    saved = [p.read_bytes() for p in shards]
    next((study / "data/synthetic").glob("*.parquet")).unlink()
    with stage(study, "failed", 1) as proc:
        log, _ = proc.communicate(timeout=8)
        assert proc.returncode != 0 and "FileNotFoundError" in log, log
    assert [p.read_bytes() for p in shards] == saved
    assert not (study / "failed/relative_metrics.parquet").exists()
