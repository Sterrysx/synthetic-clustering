"""
Purpose: Drive the whole study, from the R data to the PDFs, with progress and
         ETA per phase. It can be stopped and resumed at any point.
Usage:   uv run python scripts/pipeline.py [--from N]   # run, starting at phase N
         uv run python scripts/pipeline.py --watch      # read-only view of a run
Author:  Oriol Farrés
Date:    2026-07-30

Reads:   config.json and every stage's outputs on disk (to measure progress).
Writes:  everything the stages write (data/, results/, manuscript/), and each
         stage's output in results/logs/NN_<phase>.log. Runs on the proper arm
         only; the nonproper arm uses scripts/run_nonproper_arm.sh.

Every phase reads its progress and whether it is done from disk alone. So the run
can be killed at any moment and continued by starting it again, and a second
terminal can follow it read-only with --watch.

Child output goes to the log files, not the terminal. Two stages draw their own
ANSI dashboards (run_clustering._render_dashboard and the per-core block in
R/generate_synthetic.R), and those escape codes would break the Rich Live
display. The last column of the progress bar shows each log's last line.

Stopping: each stage runs in its own session (process group). Ctrl-C here sends
SIGTERM to that whole group, then re-raises. Stages are started from .venv/bin
directly, not through `uv run`, because uv puts its child in a separate group.
The group kill would miss that child and leave its worker pool running.
"""
import argparse
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from math import ceil
from pathlib import Path
from typing import Callable, NamedTuple, Optional

from rich.console import Console
from rich.live import Live
from rich.progress import (BarColumn, MofNCompleteColumn, Progress, ProgressColumn,
                           SpinnerColumn, TaskProgressColumn, TextColumn,
                           TimeElapsedColumn)
from rich.table import Table
from rich.text import Text

from synthclust.paths import (CLUSTERING_RESULTS, CONFIG, FIDELITY_RESULTS,
                              FIGURES_DIR, ORIGINAL_DIR, REPO, RESULTS_DIR,
                              SYNTHETIC_DIR, main_arm_only)

_CONSOLE = Console(highlight=False)
_RULE    = "#004D98"
_ANSI    = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
LOG_DIR  = RESULTS_DIR / "logs"
MANU     = REPO / "manuscript"
BIN      = REPO / ".venv" / "bin"         # console scripts, installed by `uv sync`
UV       = "uv"

_cfg   = json.loads(CONFIG.read_text())["simulation"]
M      = _cfg["m"]
N_OD   = 144
N_SD   = N_OD * M
N_UNIT = N_OD * _cfg["n"]                 # metrics unit = (scenario, replicate)
STAMP  = RESULTS_DIR / f".design-m{M}"
CASE   = REPO / "scripts" / "case_study"
CASE_OUT = RESULTS_DIR / "case_study"
ORDERS = ("glucose-sspg-insulin", "insulin-glucose-sspg", "insulin-sspg-glucose",
          "sspg-glucose-insulin", "sspg-insulin-glucose")
OUT    = {n: RESULTS_DIR / f"{n}.parquet" for n in
          ("bootstrap_null", "relative_metrics", "ari_pairs", "ari_boot")}
TABLE_INPUTS  = [FIDELITY_RESULTS, *OUT.values(), CASE_OUT / "diabetes_summary.json"]
TABLE_OUTPUTS = [RESULTS_DIR / "v5_extra_numbers.json", FIGURES_DIR / "fig_fidelity.pdf",
                 MANU / "tables" / "tabS_n50.tex", FIGURES_DIR / "fig_diabetes.pdf",
                 MANU / "supp_table.tex"]


# ── Probes ───────────────────────────────────────────────────────────────────

def _n(d: Path, pat: str = "*.parquet") -> int:
    return sum(1 for _ in d.glob(pat)) if d.exists() else 0


def _shards(stage: str) -> int:
    # Globbed directly, not through ScenarioStore.count(): the ScenarioStore
    # constructor creates the shard directory, and --watch must never write.
    return _n(RESULTS_DIR / f".partial_{stage}")


def _fresh(out: Path, src: Path) -> bool:
    """True when `out` exists and is no older than `src` — make's own guard."""
    return out.exists() and src.exists() and out.stat().st_mtime >= src.stat().st_mtime


def _newer(outs: list, ins: list) -> bool:
    """True when every output exists and none is older than any existing input."""
    if not all(o.exists() for o in outs):
        return False
    src = [p.stat().st_mtime for p in ins if p.exists()]
    return not src or min(o.stat().st_mtime for o in outs) >= max(src)


def _stamp() -> None:
    """Record that the datasets are complete for this m (see Makefile: STAMP)."""
    if _n(SYNTHETIC_DIR) >= N_SD and not STAMP.exists():
        for old in RESULTS_DIR.glob(".design-m*"):
            old.unlink()
        STAMP.touch()


def py(*args) -> list:
    return [str(BIN / "python"), *map(str, args)]


# ── Phase table ──────────────────────────────────────────────────────────────

class Phase(NamedTuple):
    title:  str
    unit:   str
    cmds:   list
    total:  Optional[int]                 # None → spinner, no ETA
    count:  Callable[[], int]
    done:   Callable[[], bool]
    always: bool = False                  # run even when done() (idempotent setup)
    shards: Optional[str] = None          # checkpoint stage, for --watch's rate
    after:  Optional[Callable[[], None]] = None   # run once the phase is done


def _units(stage: str, title: str, cmd: list, out: list) -> Phase:
    """A checkpointed stage over the (scenario, replicate) units (720 at n = 5)."""
    return Phase(title, "units", [cmd], N_UNIT, lambda: _shards(stage),
                 lambda: _newer(out, [STAMP]), shards=stage)


PHASES = [
    # --extra dev: a bare `uv sync` removes anything outside the default
    # dependency set, including pytest, which `make test` needs.
    Phase("Environment", "",
          [["Rscript", str(REPO / "R/setup.R")], [UV, "sync", "--extra", "dev"]],
          None, lambda: 0, lambda: (REPO / ".venv").exists(), always=True),
    Phase("Original data", "files", [["Rscript", str(REPO / "R/generate_original.R")]],
          N_OD, lambda: _n(ORIGINAL_DIR), lambda: _n(ORIGINAL_DIR) >= N_OD),
    Phase("Synthetic data", "files", [["Rscript", str(REPO / "R/generate_synthetic.R")]],
          N_SD, lambda: _n(SYNTHETIC_DIR), lambda: _n(SYNTHETIC_DIR) >= N_SD,
          after=_stamp),
    # Recovery rates with the capped candidate range. No later phase reads its
    # output; only its run time is reported (Supplementary Table S9).
    Phase("Clustering", "scenarios", [[str(BIN / "run-clustering")]],
          N_OD, lambda: _shards("clustering"),
          lambda: _newer([CLUSTERING_RESULTS], [STAMP]), shards="clustering"),
    _units("metrics", "Fidelity metrics", [str(BIN / "recompute-metrics")],
           [FIDELITY_RESULTS]),
    _units("bootstrap_null", "Bootstrap floor",
           py("-m", "synthclust.bootstrap_null", "boot"), [OUT["bootstrap_null"]]),
    _units("relative_metrics", "Scale-free metrics",
           py("-m", "synthclust.bootstrap_null", "relative"), [OUT["relative_metrics"]]),
    _units("ari_pairs", "Partition agreement (ARI)",
           py("-m", "synthclust.ari_null", "run"), [OUT["ari_pairs"], OUT["ari_boot"]]),
    Phase("Case study", "",
          [["Rscript", str(CASE / "diabetes_synth.R")],
           ["Rscript", str(CASE / "diabetes_orders.R")],
           py(CASE / "diabetes_analysis.py")]
          + [py(CASE / "diabetes_analysis.py", "--synth", f"diabetes_synthetic_{o}.csv",
                "--tag", f"_{o}") for o in ORDERS],
          None, lambda: 0,
          lambda: all((CASE_OUT / f"diabetes_summary{t}.json").exists()
                      for t in ("", *(f"_{o}" for o in ORDERS)))),
    Phase("Tables and figures", "",
          [py("-m", "synthclust.bootstrap_null", "summarize"),
           py("-m", "synthclust.bootstrap_null", "tables"),
           py("-m", "synthclust.ari_null", "summarize"),
           py("-m", "synthclust.ari_null", "table"),
           py("-m", "synthclust.v5_tables"),
           [str(BIN / "make-supp-table")], [str(BIN / "make-figures")],
           py(REPO / "scripts/checks_v5/n50_table.py"),
           py(CASE / "diabetes_table.py"), py(CASE / "diabetes_orders_table.py"),
           py(CASE / "diabetes_figure.py")],
          None, lambda: 0, lambda: _newer(TABLE_OUTPUTS, TABLE_INPUTS)),
    Phase("Manuscript", "PDFs", [[str(MANU / "build.sh"), "main"],
                                 [str(MANU / "build.sh"), "supplementary"]],
          None, lambda: 0,
          lambda: _newer([MANU / "main.pdf", MANU / "supplementary.pdf"], TABLE_OUTPUTS)),
]


# ── ETA ──────────────────────────────────────────────────────────────────────
# Not Rich's TimeRemainingColumn: the estimate uses the average time per unit
# over the whole run, which stays stable when each unit takes minutes. On resume,
# `completed` starts at what is already on disk while `elapsed` starts at zero,
# so the average counts only units finished in this run. The starting count is
# kept in the task field "base".

def fmt_duration(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m:02d}m {s:02d}s"
    if m:
        return f"{m}m {s:02d}s"
    return f"{s}s"


def avg_seconds(elapsed: Optional[float], completed: float) -> Optional[float]:
    if elapsed is None or completed <= 0:
        return None
    return elapsed / completed


def remaining_seconds(total, completed, avg_s) -> Optional[int]:
    if total is None or avg_s is None:
        return None
    return ceil(max(total - completed, 0.0) * avg_s)


def _this_run(task) -> float:
    return task.completed - task.fields.get("base", 0)


class AverageEtaColumn(ProgressColumn):
    def render(self, task) -> Text:
        if task.total is None:
            return Text("", style="progress.remaining")
        eta = remaining_seconds(task.total, task.completed,
                                avg_seconds(task.elapsed, _this_run(task)))
        if eta is None:
            return Text("-:--:--", style="progress.remaining")
        m, s = divmod(int(eta), 60)
        h, m = divmod(m, 60)
        return Text(f"{h:d}:{m:02d}:{s:02d}", style="progress.remaining")


class AverageUnitColumn(ProgressColumn):
    def __init__(self, unit: str):
        super().__init__()
        self.unit = unit

    def render(self, task) -> Text:
        avg_s = avg_seconds(task.elapsed, _this_run(task))
        if avg_s is None:
            return Text(f"-- s/{self.unit}", style="dim")
        return Text(f"{avg_s:.2f} s/{self.unit}", style="green")


# ── Rendering ────────────────────────────────────────────────────────────────

def print_phase_header(phase: str, title: str) -> None:
    _CONSOLE.print()
    _CONSOLE.rule(f"[bold white]{phase}  {title}[/]", style=_RULE)


def meta(rows) -> Table:
    t = Table(show_header=False, box=None, padding=(0, 1))
    t.add_column(style="dim", no_wrap=True)
    t.add_column(no_wrap=True)
    for k, v in rows:
        t.add_row(k, str(v))
    return t


def columns(ph: Phase):
    tail_col = TextColumn("[dim]{task.description}")
    if ph.total is None:
        return (SpinnerColumn(), TimeElapsedColumn(), tail_col)
    return (SpinnerColumn(), MofNCompleteColumn(), BarColumn(), TaskProgressColumn(),
            TimeElapsedColumn(), AverageEtaColumn(), AverageUnitColumn(ph.unit),
            tail_col)


def tail(log: Path, width: int = 56) -> str:
    """Last non-blank line of a log, ANSI stripped. Reads only the final 4 KiB."""
    try:
        with log.open("rb") as fh:
            fh.seek(0, 2)
            fh.seek(max(0, fh.tell() - 4096))
            blob = fh.read().decode("utf-8", "replace")
    except OSError:
        return ""
    lines = [ln for ln in _ANSI.sub("", blob).splitlines() if ln.strip()]
    return lines[-1].strip()[-width:] if lines else ""


# ── Run one phase ────────────────────────────────────────────────────────────

def run_phase(i: int, ph: Phase) -> None:
    """Run every command of one phase, polling its progress off disk.

    PRE:  ph.cmds is a non-empty list of argv lists; LOG_DIR exists
    POST: returns only if all commands exited 0; raises SystemExit otherwise.
          Whatever the phase checkpointed before a failure stays on disk.
    """
    log = LOG_DIR / f"{i:02d}_{ph.title.split()[0].lower()}.log"
    base = ph.count() if ph.total else 0
    print_phase_header(f"{i}/{len(PHASES)}", ph.title)
    _CONSOLE.print(meta([("resuming at", f"{base}/{ph.total} {ph.unit}") if base else
                         ("units", f"{ph.total} {ph.unit}" if ph.total else "n/a"),
                         ("log", log)]))

    with Progress(*columns(ph), console=_CONSOLE, refresh_per_second=1) as prog:
        task = prog.add_task("", total=ph.total, completed=base, base=base)
        stop = threading.Event()
        poll = threading.Thread(target=_poll, args=(prog, task, ph, log, stop),
                                daemon=True)
        poll.start()
        try:
            for cmd in ph.cmds:
                rc = _spawn(cmd, log)
                if rc != 0:
                    raise SystemExit(f"phase {i}/{len(PHASES)} {ph.title!r} failed "
                                     f"(exit {rc}) — see {log}")
        finally:
            stop.set()
            poll.join(timeout=2)
            if ph.total:
                prog.update(task, completed=ph.count())


def _poll(prog, task, ph: Phase, log: Path, stop: threading.Event) -> None:
    while not stop.wait(1.0):
        fields = {"completed": ph.count()} if ph.total else {}
        prog.update(task, description=tail(log), **fields)


def _spawn(cmd: list, log: Path) -> int:
    """Run one command to completion, appending its output to `log`.

    PRE:  cmd is an argv list; log's parent exists
    POST: returns the exit status. On ANY exception -- Ctrl-C included -- the whole
          child process group is torn down before re-raising, so no worker pool is
          ever left running detached.
    """
    with log.open("ab") as fh:
        proc = subprocess.Popen(cmd, cwd=REPO, stdout=fh,
                                stderr=subprocess.STDOUT, start_new_session=True)
    try:
        return proc.wait()
    except BaseException:
        _kill_group(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            _kill_group(proc.pid, signal.SIGKILL)
        raise


def _kill_group(pid: int, sig: int) -> None:
    """Signal a child and every descendant sharing its group.

    PRE:  pid was started with start_new_session=True, so pid == its group id
    POST: sig delivered to the group, or nothing if it has already exited
    """
    try:
        os.killpg(pid, sig)
    except (ProcessLookupError, PermissionError):
        pass


# ── Watch (read-only) ────────────────────────────────────────────────────────

def _shard_rate(stage: Optional[str]) -> Optional[float]:
    """Units per second from the spread of shard mtimes already on disk.

    So a watcher that has just started can show an ETA at once, without waiting
    to see a unit finish.
    """
    if stage is None:
        return None
    d = RESULTS_DIR / f".partial_{stage}"
    ts = sorted(p.stat().st_mtime for p in d.glob("*.parquet")) if d.exists() else []
    span = ts[-1] - ts[0] if len(ts) >= 2 else 0
    return (len(ts) - 1) / span if span > 0 else None


def _watch_eta(seen: dict, i: int, ph: Phase, n: int) -> str:
    rate = _shard_rate(ph.shards)
    if rate is None:
        t = time.time()
        t0, n0 = seen.setdefault(i, (t, n))
        rate = (n - n0) / (t - t0) if n > n0 and t > t0 else None
    if not rate:
        return "[dim]-:--:--[/]"
    return f"eta {fmt_duration((ph.total - n) / rate)}"


def watch() -> None:
    """Render phase state from disk until every phase is done. Never writes.

    PRE:  nothing — the pipeline may or may not be running
    POST: returns when all phases report done; Ctrl-C detaches without effect
    """
    seen: dict = {}
    with Live(console=_CONSOLE, refresh_per_second=1) as live:
        while True:
            state = [(ph, ph.done(), ph.count() if ph.total else 0) for ph in PHASES]
            active = next((i for i, (_, d, _) in enumerate(state, 1) if not d), None)
            tbl = Table(show_header=False, box=None, padding=(0, 1))
            for just in ("left", "left", "left", "right", "left"):
                tbl.add_column(justify=just, no_wrap=True)
            for i, (ph, is_done, n) in enumerate(state, 1):
                label = f"{i}/{len(PHASES)}"
                if is_done:
                    tbl.add_row(label, ph.title, "[green]done[/]", "", "")
                elif i == active:
                    tbl.add_row(label, f"[bold]{ph.title}[/]", "[yellow]running[/]",
                                f"{n}/{ph.total}" if ph.total else "",
                                _watch_eta(seen, i, ph, n) if ph.total else "")
                else:
                    tbl.add_row(label, f"[dim]{ph.title}[/]", "[dim]pending[/]", "", "")
            live.update(tbl)
            if active is None:
                return
            time.sleep(1)


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    main_arm_only("pipeline")     # the other arm has its own driver: scripts/run_nonproper_arm.sh
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--watch", action="store_true",
                    help="read-only: render phase state from disk, then exit")
    ap.add_argument("--from", dest="start", type=int, default=1, metavar="N",
                    help=f"start at phase N (1-{len(PHASES)})")
    args = ap.parse_args()
    if args.watch:
        return watch()

    # 1. Banner
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    _CONSOLE.print(meta([("design", f"m = {M}"), ("phases", len(PHASES)),
                         ("logs", LOG_DIR)]))

    # 2. Walk the phases, skipping whatever disk already says is done
    t0 = time.time()
    for i, ph in enumerate(PHASES, 1):
        if i < args.start:
            continue
        if ph.done() and not ph.always:
            print_phase_header(f"{i}/{len(PHASES)}", ph.title)
            _CONSOLE.print(meta([("status", "[green]done[/] — skipping")]))
        else:
            run_phase(i, ph)
        if ph.after:
            ph.after()

    # 3. Summary
    _CONSOLE.print()
    _CONSOLE.rule(f"[bold green]Pipeline complete   m = {M}   "
                  f"{fmt_duration(time.time() - t0)}[/]", style=_RULE)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        _CONSOLE.print("\n[yellow]stopped[/] — checkpoints kept; rerun to continue")
        sys.exit(130)
