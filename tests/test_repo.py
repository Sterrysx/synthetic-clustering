"""Offline checks for the study source and documentation.

    uv run python -m pytest tests/ -q
"""
import json
import re
import subprocess

from analyze.design import CONFIG, REPO

PRIVATE = re.compile(r"/home/|~/Desktop|ml-research|markov-tfg|claude-science")
ROOTS = ("simulate/", "analyze/", "checks/", "tests/", "docs/", "README.md", "Makefile",
         "config.json", "pyproject.toml")


def test_gamma_uses_population_moments():
    worker = (REPO / "simulate/original_worker.R").read_text()
    assert not re.search(r"\bscale\s*\(", worker)
    assert "shape_p <- dist$shape" in worker and "rate_p <- dist$rate" in worker
    assert "gd <- (gd - shape_p / rate_p) / (sqrt(shape_p) / rate_p)" in worker


def test_centroids_keep_rounding_draws():
    """The origin check must not reject draws by rounding; centroids stay sigma apart."""
    script = r"""
    ex <- parse(file.path(Sys.getenv("REPO"), "simulate/original_worker.R"))
    eval(ex[[which(sapply(ex, function(e) length(e) > 1 && identical(e[[2]], quote(generate_centroids))))]])
    for (sep in c(0.1, 2, 6, 10)) for (p in c(2, 10)) for (s in 1:200) {
      set.seed(s); v <- rnorm(p); first <- v / sqrt(sum(v^2)) * sep
      set.seed(s); c2 <- generate_centroids(2, p, sep)
      stopifnot(identical(c2[2, ], first))  # k = 2: the first draw is always kept
      c4 <- generate_centroids(4, p, sep)
      stopifnot(min(dist(c4)) >= sep * (1 - 1e-12))
    }
    cat("ok")
    """
    out = subprocess.run(["Rscript", "-e", script], capture_output=True, text=True,
                         env={"REPO": str(REPO), "PATH": "/usr/bin:/bin"}, check=True)
    assert out.stdout == "ok"


def test_thread_pins_leave_arrow_io_alone():
    """R workers inherit the pins; ARROW_IO_THREADS=1 makes R arrow hang on read_parquet."""
    import analyze
    assert "ARROW_IO_THREADS" not in analyze.THREAD_VARS


def test_rerun_recipes_use_separate_seed_ranges():
    """The m = 100 and n = 50 recipes draw seeds disjoint from the main run and each other."""
    n50 = (REPO / "docs/RERUN_n50_m100.md").read_text()
    update = re.search(r"update\(n=50, m=100, random_seed_base=(\d+), bootstrap_seed=(\d+)\)", n50)
    m100 = re.search(r"update\(m=100, random_seed_base=(\d+)\)", (REPO / "docs/RERUN_m100.md").read_text())
    assert update and m100
    main = json.loads(CONFIG.read_text())["simulation"]
    assert int(update.group(2)) != main["bootstrap_seed"]
    # g and r contribute only multiples of the replicate stride.
    stride = main["replicate_seed_stride"]
    assert main["scenario_seed_stride"] % stride == 0
    ranges = [{(main["random_seed_base"] + off + d) % stride for d in range(1, main["m"] + 1)}
              for off in (0, main["nonproper_seed_offset"])]
    ranges += [{(int(x.group(1)) + d) % stride for d in range(1, 101)} for x in (update, m100)]
    assert sum(map(len, ranges)) == len(set().union(*ranges))


def test_no_local_paths():
    files = subprocess.run(["git", "ls-files", *ROOTS], cwd=REPO, check=True,
                           capture_output=True, text=True).stdout.split()
    assert files
    hits = [f"{f}:{i}" for f in files if f != "tests/test_repo.py"
            for i, line in enumerate((REPO / f).read_text(errors="ignore").splitlines(), 1)
            if PRIVATE.search(line)]
    assert not hits, hits
