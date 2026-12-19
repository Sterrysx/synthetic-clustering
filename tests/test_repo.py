"""The code and its docs hold no local paths, so the repository can be published as is.

    uv run python -m pytest tests/ -q
"""
import re
import subprocess

from analyze.design import REPO

PRIVATE = re.compile(r"/home/|~/Desktop|ml-research|markov-tfg|claude-science")
ROOTS = ("simulate/", "analyze/", "checks/", "tests/", "docs/", "README.md", "Makefile",
         "config.json", "pyproject.toml")


def test_no_local_paths():
    files = subprocess.run(["git", "ls-files", *ROOTS], cwd=REPO, check=True,
                           capture_output=True, text=True).stdout.split()
    assert files
    hits = [f"{f}:{i}" for f in files if f != "tests/test_repo.py"
            for i, line in enumerate((REPO / f).read_text(errors="ignore").splitlines(), 1)
            if PRIVATE.search(line)]
    assert not hits, hits
