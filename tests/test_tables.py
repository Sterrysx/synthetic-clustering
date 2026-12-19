"""Table writers read the stored summaries under SYNTHCLUST_RESULTS.

    uv run python -m pytest tests/ -q

Each test writes one table from the committed results/ JSONs into tmp_path.
"""
import importlib

from analyze.design import REPO

tables = importlib.import_module("analyze.09_tables")
figures = importlib.import_module("analyze.10_figures")


def test_case_dir_follows_results_env(tmp_path, monkeypatch):
    monkeypatch.setenv("SYNTHCLUST_RESULTS", str(tmp_path))
    try:
        dirs = [importlib.reload(m).CASE_DIR for m in (tables, figures)]
    finally:
        monkeypatch.undo()
        for m in (tables, figures):
            importlib.reload(m)
    assert dirs == [tmp_path / "case_study"] * 2


def test_orders_table_for_nonproper_arm(tmp_path, monkeypatch):
    monkeypatch.setattr(tables, "CASE_DIR", REPO / "results" / "case_study")
    monkeypatch.setattr(tables, "TAB", tmp_path)
    tables.tab_orders("_nonproper")
    text = (tmp_path / "tabS_orders_nonproper.tex").read_text()
    rows = [r for r in text.splitlines() if " & $k$-means & " in r or " & Ward & " in r]
    assert len(rows) == 12
    assert rows[0].startswith("G--I--S & ")  # no "(main text)" tag on the non-proper table
    isg_km = next(r for r in rows if r.startswith("I--S--G & ")).split(" & ")
    assert isg_km[3] == "$-$0.043" and isg_km[6] == "0.052"  # AG and MVD excess, non-proper only


def test_single_order_case_skips_orders_table(tmp_path, monkeypatch):
    monkeypatch.setattr(tables, "CASE_DIR", REPO / "results" / "case_study")
    monkeypatch.setattr(tables, "TAB", tmp_path)
    tables.main(["case", "--tag", "_insulin-sspg-glucose"])
    assert sorted(p.name for p in tmp_path.iterdir()) == ["tab_case_insulin-sspg-glucose.tex"]


def test_n50_table_has_family_by_sigma_rows(tmp_path, monkeypatch):
    monkeypatch.setenv("SYNTHCLUST_RESULTS", str(REPO / "results"))
    monkeypatch.setattr(tables, "TAB", tmp_path)
    tables.tab_n50()
    text = (tmp_path / "tabS_n50.tex").read_text()
    row = next(r for r in text.splitlines() if r.startswith(r"AG (Gamma, $\sigma = 2$)"))
    # k-means, Ward, p at n = 5, then at n = 50
    assert row.split(" & ")[1:3] == ["0.648", "0.603"]
    assert row.split(" & ")[4:6] == ["0.657", "0.565"]
    assert text.count(r"$\sigma =") == 8
