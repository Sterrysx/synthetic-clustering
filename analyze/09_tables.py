"""Purpose: Render the Markdown appendix and all LaTeX table fragments from
         stored summary JSONs and fidelity results.
Usage:   .venv/bin/python -m analyze.09_tables [all|md|arms|arm-split|case] [--tag TAG]
Reads:   results/fullrange_summary.json, results/bootstrap_summary.json,
         results/ari_summary.json, results/v5_extra_numbers.json,
         results/khat_fidelity_full.parquet, results/n50_m100/bootstrap_summary.json,
         results/case_study/diabetes_summary*.json, results/arm_split.json.
Writes:  results/bootstrap_results_tables.md (active arm), manuscript/supp_table.tex,
         manuscript/tables/tab_{factors,null,floor,case}.tex,
         manuscript/tables/tabS_{null_capped,floor,scalefree,range,collapse,
         baseline,ari,orders,n50}.tex; arm stages write tabS_arms.tex,
         tab_case_nonproper.tex and tabS_orders_nonproper.tex.
"""
import argparse
import json
from decimal import ROUND_HALF_EVEN, Decimal

from .design import (FIDELITY_RESULTS, REPO, RESULTS_DIR, main_arm_only,
                     require, results_dir)

import numpy as np
import pandas as pd

ALGOS = ("km", "hc")
RANGES = ("full", "capped")
SEPS = [0.1, 2, 6, 10]
FACTOR_ORDER = ["sep", "k", "p", "rho", "distribution"]
TAB = REPO / "manuscript" / "tables"
CASE_DIR = results_dir("proper") / "case_study"
WH = ["comparison", "n", "n(+)", "n(-)", "ties", "mean diff", "W", "p"]
SPLIT_METRICS = ("ag", "rr", "ari", "mcd", "mvd", "dgini", "rvd")
SPLIT_LABEL = dict(ag="AG", rr="RR", ari="ARI", mcd="MCD", mvd="MVD",
                   dgini=r"$\Delta G$", rvd="RVD")
CASE_ORDERS = [
    "glucose-insulin-sspg", "glucose-sspg-insulin", "insulin-glucose-sspg",
    "insulin-sspg-glucose", "sspg-glucose-insulin", "sspg-insulin-glucose",
]
CASE_VAR_ABBR = {"glucose": "G", "insulin": "I", "sspg": "S"}
ARM_TAGS = ("", "_nonproper")  # case tags that have all six orders; others name one order


# ---- number formatters -----------------------------------------------------
def _f3(x):
    return f"{x:.3f}"


def _f3_minus(x):
    return f"{x:.3f}".replace("-", "$-$")


def _f3_clean(x):
    return (f"{x:.3f}" if round(x, 3) != 0 else "0.000").replace("-", "$-$")


def _signed(x):
    return f"${x:+.3f}$" if abs(x) >= 0.0005 else "$0.000$"


def _pfmt(p):
    if p < 1e-3:
        e = int(np.floor(np.log10(p)))
        m = p / 10 ** e
        return f"${m:.1f}\\times10^{{{e}}}$"
    return f"{p:.3f}"


def _pv_sci(p):
    if p >= 0.001:
        return f"{p:.3f}"
    m, e = f"{p:.1e}".split("e")
    return f"${m}\\times10^{{{int(e)}}}$"


def _md_f(x, nd=3):
    if x is None:
        return "--"
    if isinstance(x, str):
        return x
    if isinstance(x, (int, np.integer)):
        return str(x)
    if abs(x) != 0 and abs(x) < 1e-3:
        return f"{x:.1e}"
    return f"{x:.{nd}f}"


def _md_tab(header, rows):
    s = "| " + " | ".join(header) + " |\n|" + "|".join(["---"] * len(header)) + "|\n"
    for r in rows:
        s += "| " + " | ".join(r) + " |\n"
    return s + "\n"


def _md_pv(p):
    return "--" if p is None else (f"{p:.2e}" if p < 1e-3 else f"{p:.3f}")


def _md_wrow(name, w):
    return [name, str(w["n"]), str(w["n_pos"]), str(w["n_neg"]), str(w["n_zero"]),
            _md_f(w["mean_diff"], 4), _md_f(w["W"], 1) if w["W"] is not None else "--",
            _md_pv(w["p"])]


# ---- markdown appendix (active arm) ----------------------------------------
def _md_item1(bs):
    s = ""
    cols = ["ag_km", "ag0_km", "ex_km", "ag_hc", "ag0_hc", "ex_hc", "ex_diff"]
    hdr = ["stratum", "AG km", "AG0 km", "excess km", "AG Ward", "AG0 Ward",
           "excess Ward", "excess km - Ward"]
    for r in RANGES:
        I = bs["item1_count_null"][r]
        s += f"#### Item 1, {r} range ({'primary' if r == 'full' else 'secondary'})\n\n"
        rows = [["overall"] + [_md_f(I["overall"][c]) for c in cols]]
        keys = ["by_sep", "by_distribution", "by_sep_x_distribution", "by_k", "by_p", "by_rho"]
        if r == "capped":
            keys = ["by_sep", "by_distribution", "by_sep_x_distribution"]
        for kk in keys:
            for lev, v in I[kk].items():
                rows.append([lev] + [_md_f(v[c]) for c in cols])
        s += _md_tab(hdr, rows)
        T = I["wilcoxon_144_scenario_means"]
        names = list(T) if r == "full" else ["all", "normal", "gamma"]
        wr = []
        for nm in names:
            for tn in ("AG_km_vs_AG_hc", "excess_km_vs_excess_hc", "AG0_km_vs_AG0_hc",
                       "excess_km_vs_0", "excess_hc_vs_0"):
                if r == "full" and nm not in ("all", "normal", "gamma") and tn.endswith("vs_0"):
                    continue
                wr.append(_md_wrow(f"{nm}: {tn}", T[nm][tn]))
        s += ("Paired / one-sample Wilcoxon signed-rank on scenario means "
              "(n(+) = scenarios where the first term is larger):\n\n" + _md_tab(WH, wr))
    return s


def _md_floor_block(I, mets, groups):
    hdr = ["stratum", "metric", "floor km", "obs km", "excess km", "floor Ward",
           "obs Ward", "excess Ward"]
    rows = []
    for m in mets:
        def rr(lab, v, m=m):
            return [lab, m] + [_md_f(v[f"{pre}{m}_{a}"]) for a in ALGOS
                               for pre in ("floor_", "", "ex_")]
        rows.append(rr("overall", I["overall"]))
        for kk in groups:
            for lev, v in I[kk].items():
                rows.append(rr(lev, v))
    wr = [_md_wrow(f"{m}: {tn}", w)
          for m, T in I["wilcoxon_144_scenario_means"].items()
          for tn, w in T.items()]
    return _md_tab(hdr, rows), _md_tab(WH, wr)


def _md_item2(bs):
    I = bs["item2_geometric_floor"]
    tab, wtab = _md_floor_block(I, ("mcd", "mvd", "dgini"), ("by_sep", "by_distribution", "by_p"))
    ratio = ("Ratio observed / floor (overall means): "
             + ", ".join(f"{k_} {v:.2f}" for k_, v in I["ratio_observed_to_floor_overall"].items())
             + "\n\n")
    return tab + ratio + wtab


def _md_item3(bs):
    I = bs["item3_scale_free"]
    head = (f"Pairs used: {I['n_pairs']} ({I['draws_per_dataset']} draws per original dataset). "
            "Recomputed vs stored, max |diff|: " + ", ".join(
                f"{k_} {v:.1e}" for k_, v in I["verification_vs_stored"].items()) + "\n\n")
    tab, wtab = _md_floor_block(I, ("rvd", "mvd_pc", "mcd_sd"),
                                ("by_sep", "by_distribution", "by_p", "by_k"))
    return head + tab + wtab


def _md_item4(bs):
    I = bs["item4_collapse"]
    s = "Definitions: " + "; ".join(f"**{k_}**: {v}" for k_, v in I["definitions"].items()) + "\n\n"
    rows = []
    for r in RANGES:
        for a in ALGOS:
            for lab in ("all_k", "k>=3"):
                v = I[r][a][lab]
                rows.append([r, a, lab, _md_f(v["share_datasets_khatR2"]),
                             f"{_md_f(v['share_scenarios_collapse_cell'])} ({v['n_scenarios_collapse_cell']})",
                             _md_f(v["share_datasets_strict"]),
                             _md_f(v["share_of_720000_evals_in_collapse_cells"]),
                             _md_f(v["share_of_720000_evals_in_strict_datasets"]),
                             _md_f(v["AG_inside_collapse_cells"]), _md_f(v["AG_outside_collapse_cells"]),
                             _md_f(v["p10_sep_le2_khatR2"])])
    s += ("Shares in columns 4-6 are of the subset's datasets / scenarios (720/144 for all_k, "
          "480/96 for k>=3); columns 7-8 are shares of ALL 720,000 evaluations.\n\n")
    s += _md_tab(["range", "algo", "subset", "datasets k-hat_R=2", "collapse scenarios (n)",
                  "strict datasets", "evals in collapse cells", "evals in strict datasets",
                  "AG inside cells", "AG outside cells", "k-hat_R=2 at p=10, sep<=2"], rows)
    rows = [[r, a] + [f"{_md_f(x['khatR2'], 2)} / {_md_f(x['cell'], 2)}"
                      for x in I[r][a]["all_k"]["by_sep_x_p"].values()]
            for r in RANGES for a in ALGOS]
    s += ("Share of datasets with k-hat_R = 2 / share of scenarios that are collapse cells, "
          "by sep x p (all k):\n\n" + _md_tab(["range", "algo"] + list(
              I["full"]["km"]["all_k"]["by_sep_x_p"].keys()), rows))
    return s


def _md_item5_full_extras(B5, cols):
    s = ""
    for kk, lab in (("by_k_x_sep", "k x sep (Fig. 3)"),
                    ("by_distribution_x_sep", "distribution x sep (Fig. 5)")):
        rows = [[lev] + [_md_f(v[c]) for c in cols] for lev, v in B5[kk].items()]
        s += f"{lab}:\n\n" + _md_tab(["cell", "RR km", "RR Ward", "AG km", "AG Ward"], rows)
    O = B5["original_recovery"]
    rows = [["overall", _md_f(O["overall"]["orig_km"]), _md_f(O["overall"]["orig_hc"])]]
    for kk in ("by_sep", "by_distribution", "by_distribution_x_sep"):
        rows += [[lev, _md_f(v["orig_km"]), _md_f(v["orig_hc"])] for lev, v in O[kk].items()]
    s += "Original-data recovery, share k-hat_R == k:\n\n" + _md_tab(["stratum", "km", "Ward"], rows)
    W = B5["wilcoxon_km_vs_hc_144_scenarios"]
    s += _md_tab(WH, [_md_wrow("RR km vs Ward", W["RR"]), _md_wrow("AG km vs Ward", W["AG"])])
    s += (f"Same outcome (both algorithms succeed or both fail): RR "
          f"{B5['same_outcome_share']['RR']:.4f}, AG {B5['same_outcome_share']['AG']:.4f}.\n\n")
    P = B5["independent_original_pairs_same_khat"]
    s += (f"Independent original pairs with equal k-hat_R: km {P['overall']['pair_km']:.3f}, "
          f"Ward {P['overall']['pair_hc']:.3f}; by sep " + "; ".join(
              f"{lev}: {v['pair_km']:.3f}/{v['pair_hc']:.3f}" for lev, v in P["by_sep"].items())
          + ".\n\n")
    for kk, lab in (("eta2_main_effects", "main effects"),
                    ("eta2_main_plus_2way", "main effects + all two-way interactions")):
        E = B5[kk]
        terms = list(E["rr_km"]["partial_eta2"].keys())
        rows = [[t] + [_md_f(E[c]["partial_eta2"][t]) for c in cols] for t in terms]
        rows.append(["R^2"] + [_md_f(E[c]["R2"]) for c in cols])
        s += f"Partial eta^2, {lab} (720 dataset-level proportions):\n\n" + _md_tab(
            ["term", "RR km", "RR Ward", "AG km", "AG Ward"], rows)
    for kk, lab in (("by_rho_and_p_at_sep6", "sep = 6"), ("by_rho_and_p_at_sep_le2", "sep <= 2")):
        rows = [[lev] + [_md_f(v[c]) for c in cols]
                for f in ("rho", "p") for lev, v in B5[kk][f].items()]
        s += f"By rho and p at {lab}:\n\n" + _md_tab(["level", "RR km", "RR Ward", "AG km", "AG Ward"], rows)
    return s


def _md_item5(fr):
    s = ""
    cols = ["rr_km", "rr_hc", "ag_km", "ag_hc"]
    for r in RANGES:
        B5 = fr[r]
        s += f"#### Item 5, {r} range\n\n"
        rows = [[lev] + [_md_f(v[c]) for c in cols]
                for f in FACTOR_ORDER for lev, v in B5["by_factor"][f].items()]
        rows.append(["overall"] + [_md_f(B5["overall"][c]) for c in cols])
        s += "Table 2 analogue:\n\n" + _md_tab(["level", "RR km", "RR Ward", "AG km", "AG Ward"], rows)
        if r == "full":
            s += _md_item5_full_extras(B5, cols)
    return s


def write_markdown():
    """Render fullrange_summary.json and bootstrap_summary.json to Markdown."""
    fr = json.loads(require(RESULTS_DIR / "fullrange_summary.json").read_text())
    bs = json.loads(require(RESULTS_DIR / "bootstrap_summary.json").read_text())
    sections = {
        "item1": _md_item1(bs), "item2": _md_item2(bs), "item3": _md_item3(bs),
        "item4": _md_item4(bs), "item5": _md_item5(fr),
    }
    txt = "".join(f"### {k_}\n\n{v}" for k_, v in sections.items())
    dest = RESULTS_DIR / "bootstrap_results_tables.md"
    dest.write_text(txt)
    print(f"[tables] wrote {dest}", flush=True)


# ---- main and supplementary LaTeX tables (proper arm) ----------------------
def tab_factors(fr):
    """Table 2: RR and AG by factor, fixed range {2..8}."""
    bf = fr["full"]["by_factor"]
    lines = [r"\begin{tabular}{llrrrr}", r"\toprule",
             r" & & \multicolumn{2}{c}{Planted $k$ (RR)} & \multicolumn{2}{c}{Original $\hat{k}_R$ (AG)} \\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
             r"Factor & Level & $k$-means & Ward & $k$-means & Ward \\", r"\midrule"]
    blocks = [
        ("Separation $\\sigma$", "sep", [("sep=0.1", "$0.1$\\textsuperscript{a}"),
                                         ("sep=2", "$2$\\textsuperscript{a}"),
                                         ("sep=6", "$6$"), ("sep=10", "$10$")]),
        ("Number of groups $k$", "k", [("k=2", "$2$"), ("k=3", "$3$"), ("k=4", "$4$")]),
        ("Dimensionality $p$", "p", [("p=2", "$2$"), ("p=5", "$5$"), ("p=10", "$10$")]),
        ("Correlation $\\rho$", "rho", [("rho=0", "$0$"), ("rho=0.4", "$0.4$")]),
        ("Distribution $F$", "distribution", [("distribution=normal", "Normal"),
                                              ("distribution=gamma", "Gamma")]),
    ]
    for bi, (name, fac, levels) in enumerate(blocks):
        for li, (key, lab) in enumerate(levels):
            v = bf[fac][key]
            first = name if li == 0 else ""
            lines.append(f"{first} & {lab} & {_f3(v['rr_km'])} & {_f3(v['rr_hc'])} & "
                         f"{_f3(v['ag_km'])} & {_f3(v['ag_hc'])} \\\\")
        if bi < len(blocks) - 1:
            lines.append(r"\addlinespace")
    o = fr["full"]["overall"]
    w = fr["full"]["wilcoxon_km_vs_hc_144_scenarios"]
    lines += [r"\midrule",
              f"Overall & & {_f3(o['rr_km'])} & {_f3(o['rr_hc'])} & {_f3(o['ag_km'])} & {_f3(o['ag_hc'])} \\\\",
              f"Wilcoxon $p$ & & \\multicolumn{{2}}{{c}}{{{_pfmt(w['RR']['p'])}}} & "
              f"\\multicolumn{{2}}{{c}}{{{_pfmt(w['AG']['p'])}}} \\\\",
              r"\bottomrule", r"\end{tabular}"]
    (TAB / "tab_factors.tex").write_text("\n".join(lines) + "\n")


def tab_null(bs, rng="full", fname="tab_null.tex"):
    """Table 3 (full range) or Table S3 (capped range): AG, AG0 and excess."""
    c = bs["item1_count_null"][rng]
    lines = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
             r" & & \multicolumn{3}{c}{$k$-means} & \multicolumn{3}{c}{Ward} \\",
             r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
             r"Stratum & Level & AG & AG$_0$ & Excess & AG & AG$_0$ & Excess \\", r"\midrule"]

    def row(first, lab, v):
        return (f"{first} & {lab} & {_f3(v['ag_km'])} & {_f3(v['ag0_km'])} & {_signed(v['ex_km'])} & "
                f"{_f3(v['ag_hc'])} & {_f3(v['ag0_hc'])} & {_signed(v['ex_hc'])} \\\\")

    for i, s in enumerate(SEPS):
        lines.append(row("Separation $\\sigma$" if i == 0 else "", f"${s:g}$", c["by_sep"][f"sep={s:g}"]))
    lines.append(r"\addlinespace")
    for i, (dist, lab) in enumerate([("normal", "Normal"), ("gamma", "Gamma")]):
        lines.append(row("Distribution $F$" if i == 0 else "", lab, c["by_distribution"][f"distribution={dist}"]))
    lines.append(r"\addlinespace")
    for dist, lab in [("normal", "Normal"), ("gamma", "Gamma")]:
        for i, s in enumerate(SEPS):
            v = c["by_sep_x_distribution"][f"sep={s:g},distribution={dist}"]
            lines.append(row(f"{lab}, $\\sigma$" if i == 0 else "", f"${s:g}$", v))
        lines.append(r"\addlinespace")
    lines[-1] = r"\midrule"
    lines.append(row("Overall", "", c["overall"]))
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / fname).write_text("\n".join(lines) + "\n")


def tab_floor_overall(bs):
    """Table 4: observed, bootstrap floor and excess for geometric metrics."""
    g2, g3 = bs["item2_geometric_floor"], bs["item3_scale_free"]
    w2, w3 = g2["wilcoxon_144_scenario_means"], g3["wilcoxon_144_scenario_means"]
    rows = [("MCD", "mcd", g2, w2), ("MVD", "mvd", g2, w2), ("$\\Delta G$", "dgini", g2, w2),
            ("MCD$_{\\mathrm{sd}}$", "mcd_sd", g3, w3), ("RVD", "rvd", g3, w3)]
    lines = [r"\begin{tabular}{lrrrrrrr}", r"\toprule",
             r" & \multicolumn{3}{c}{$k$-means} & \multicolumn{3}{c}{Ward} & Excess \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
             r"Metric & Observed & Floor & Excess & Observed & Floor & Excess & $p$ \\", r"\midrule"]
    for i, (lab, m, g, w) in enumerate(rows):
        o = g["overall"]
        lines.append(f"{lab} & {_f3(o[f'{m}_km'])} & {_f3(o[f'floor_{m}_km'])} & {_f3(o[f'ex_{m}_km'])} & "
                     f"{_f3(o[f'{m}_hc'])} & {_f3(o[f'floor_{m}_hc'])} & {_f3(o[f'ex_{m}_hc'])} & "
                     f"{_pfmt(w[m]['excess_km_vs_excess_hc']['p'])} \\\\")
        if i == 2:
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "tab_floor.tex").write_text("\n".join(lines) + "\n")


def _floor_block(fname, mets, strata):
    lines = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
             r" & & \multicolumn{3}{c}{$k$-means} & \multicolumn{3}{c}{Ward} \\",
             r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
             r"Metric & Stratum & Obs. & Floor & Excess & Obs. & Floor & Excess \\", r"\midrule"]
    for mi, (lab, m, g) in enumerate(mets):
        for si, (slab, grp, key) in enumerate(strata):
            o = g["overall"] if grp is None else g[grp][key]
            lines.append(f"{lab if si == 0 else ''} & {slab} & {_f3(o[f'{m}_km'])} & {_f3(o[f'floor_{m}_km'])} & "
                         f"{_f3(o[f'ex_{m}_km'])} & {_f3(o[f'{m}_hc'])} & {_f3(o[f'floor_{m}_hc'])} & "
                         f"{_f3(o[f'ex_{m}_hc'])} \\\\")
        if mi < len(mets) - 1:
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / fname).write_text("\n".join(lines) + "\n")


def tab_floor_strata(bs):
    """Supplementary tables tabS_floor.tex and tabS_scalefree.tex."""
    g2, g3 = bs["item2_geometric_floor"], bs["item3_scale_free"]
    groups = {
        "tabS_floor.tex": [("MCD", "mcd", g2), ("MVD", "mvd", g2), ("$\\Delta G$", "dgini", g2)],
        "tabS_scalefree.tex": [("MVD$/p$", "mvd_pc", g3), ("MCD$_{\\mathrm{sd}}$", "mcd_sd", g3),
                               ("RVD", "rvd", g3)],
    }
    strata = ([("$\\sigma=" + f"{s:g}$", "by_sep", f"sep={s:g}") for s in SEPS]
              + [("Normal", "by_distribution", "distribution=normal"),
                 ("Gamma", "by_distribution", "distribution=gamma")]
              + [(f"$p={p}$", "by_p", f"p={p}") for p in (2, 5, 10)]
              + [("Overall", None, None)])
    for fname, mets in groups.items():
        _floor_block(fname, mets, strata)


def tab_range(fr, bs):
    """Supplementary: capped-range sensitivity (full vs capped range)."""
    lines = [r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
             r" & \multicolumn{4}{c}{$\hat{k} \in \{2,\dots,8\}$ (main text)} & "
             r"\multicolumn{4}{c}{$\hat{k} \in \{2,\dots,\min(k+3,8)\}$} \\",
             r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
             r" & \multicolumn{2}{c}{RR} & \multicolumn{2}{c}{AG} & \multicolumn{2}{c}{RR} & \multicolumn{2}{c}{AG} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
             r"Stratum & $k$-m. & Ward & $k$-m. & Ward & $k$-m. & Ward & $k$-m. & Ward \\", r"\midrule"]
    keys = [(f"$\\sigma={s:g}$", "sep", f"sep={s:g}") for s in SEPS] + [
        ("Normal", "distribution", "distribution=normal"), ("Gamma", "distribution", "distribution=gamma")]
    for i, (lab, fac, key) in enumerate(keys):
        a, b = fr["full"]["by_factor"][fac][key], fr["capped"]["by_factor"][fac][key]
        lines.append(f"{lab} & {_f3(a['rr_km'])} & {_f3(a['rr_hc'])} & {_f3(a['ag_km'])} & {_f3(a['ag_hc'])} & "
                     f"{_f3(b['rr_km'])} & {_f3(b['rr_hc'])} & {_f3(b['ag_km'])} & {_f3(b['ag_hc'])} \\\\")
        if i == 3:
            lines.append(r"\addlinespace")
    a, b = fr["full"]["overall"], fr["capped"]["overall"]
    lines += [r"\midrule",
              f"Overall & {_f3(a['rr_km'])} & {_f3(a['rr_hc'])} & {_f3(a['ag_km'])} & {_f3(a['ag_hc'])} & "
              f"{_f3(b['rr_km'])} & {_f3(b['rr_hc'])} & {_f3(b['ag_km'])} & {_f3(b['ag_hc'])} \\\\"]
    wa, wb = fr["full"]["wilcoxon_km_vs_hc_144_scenarios"], fr["capped"]["wilcoxon_km_vs_hc_144_scenarios"]
    lines.append("Wilcoxon $W$ & " + " & ".join(
        f"\\multicolumn{{2}}{{c}}{{{w[m]['W']:g}}}" for w in (wa, wb) for m in ("RR", "AG")) + r" \\")
    lines.append("Wilcoxon $p$ & " + " & ".join(
        f"\\multicolumn{{2}}{{c}}{{{_pfmt(w[m]['p'])}}}" for w in (wa, wb) for m in ("RR", "AG")) + r" \\")
    cn = bs["item1_count_null"]
    lines.append(r"\addlinespace")
    lines.append(f"AG$_0$ (bootstrap) & & & {_f3(cn['full']['overall']['ag0_km'])} & "
                 f"{_f3(cn['full']['overall']['ag0_hc'])} & & & {_f3(cn['capped']['overall']['ag0_km'])} & "
                 f"{_f3(cn['capped']['overall']['ag0_hc'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "tabS_range.tex").write_text("\n".join(lines) + "\n")


def tab_collapse(bs):
    """Supplementary: collapse cells, both algorithms, both ranges."""
    c = bs["item4_collapse"]
    lines = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
             r" & & Datasets & Collapse & Evaluations & \multicolumn{2}{c}{AG} & $\hat{k}_R=2$, \\",
             r"\cmidrule(lr){6-7}",
             r"Range & Algorithm & $\hat{k}_R=2$ & cells & in cells & inside & outside & $p{=}10$, $\sigma{\le}2$ \\",
             r"\midrule"]
    for ri, (rng, rlab) in enumerate([("full", "fixed"), ("capped", "capped")]):
        for ai, (a, alab) in enumerate([("km", "$k$-means"), ("hc", "Ward")]):
            v, vall = c[rng][a]["k>=3"], c[rng][a]["all_k"]
            lines.append(f"{rlab if ai == 0 else ''} & {alab} & {_f3(v['share_datasets_khatR2'])} & "
                         f"{v['n_scenarios_collapse_cell']} & {_f3(v['share_of_720000_evals_in_collapse_cells'])} & "
                         f"{_f3(v['AG_inside_collapse_cells'])} & {_f3(v['AG_outside_collapse_cells'])} & "
                         f"{_f3(vall['p10_sep_le2_khatR2'])} \\\\")
        if ri == 0:
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "tabS_collapse.tex").write_text("\n".join(lines) + "\n")


def tab_baseline(bs, extra):
    """Supplementary: AG, bootstrap null AG0 and independent-pairs baseline."""
    cn = bs["item1_count_null"]["full"]
    pr = extra["independent_pairs"]["full"]
    lines = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
             r" & & \multicolumn{3}{c}{$k$-means} & \multicolumn{3}{c}{Ward} \\",
             r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
             r"Stratum & Level & AG & AG$_0$ & Pairs & AG & AG$_0$ & Pairs \\", r"\midrule"]
    keys = [("Separation $\\sigma$" if i == 0 else "", f"${s:g}$", "by_sep", f"sep={s:g}")
            for i, s in enumerate(SEPS)] + [
        ("Distribution $F$", "Normal", "by_distribution", "distribution=normal"),
        ("", "Gamma", "by_distribution", "distribution=gamma"),
    ]
    for i, (first, lab, grp, key) in enumerate(keys):
        v, q = cn[grp][key], pr[grp][key]
        lines.append(f"{first} & {lab} & {_f3(v['ag_km'])} & {_f3(v['ag0_km'])} & {_f3(q['km'])} & "
                     f"{_f3(v['ag_hc'])} & {_f3(v['ag0_hc'])} & {_f3(q['hc'])} \\\\")
        if i == 3:
            lines.append(r"\addlinespace")
    v, q = cn["overall"], pr["overall"]
    lines += [r"\midrule",
              f"Overall & & {_f3(v['ag_km'])} & {_f3(v['ag0_km'])} & {_f3(q['km'])} & "
              f"{_f3(v['ag_hc'])} & {_f3(v['ag0_hc'])} & {_f3(q['hc'])} \\\\",
              r"\bottomrule", r"\end{tabular}"]
    (TAB / "tabS_baseline.tex").write_text("\n".join(lines) + "\n")


def tab_ari():
    """Supplementary table from ari_summary.json -> manuscript/tables/tabS_ari.tex."""
    A = json.loads(require(RESULTS_DIR / "ari_summary.json").read_text())
    W = A["wilcoxon_144_scenario_means"]
    L = [r"\begin{tabular}{lrrrrrrr}", r"\toprule",
         r" & \multicolumn{3}{c}{$k$-means} & \multicolumn{4}{c}{Ward} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-8}",
         r"Stratum & ARI & ARI$_0$ & Excess & ARI & ARI$_0$ & Excess & Self-transfer \\", r"\midrule"]

    def row(lab, v):
        return (f"{lab} & {_f3_clean(v['ari_km'])} & {_f3_clean(v['ari0_km'])} & {_f3_clean(v['ex_km'])} & "
                f"{_f3_clean(v['ari_hc'])} & {_f3_clean(v['ari0_hc'])} & {_f3_clean(v['ex_hc'])} & "
                f"{_f3_clean(v['ceiling_hc'])} \\\\")

    L.append(row("All scenarios", A["overall"]))
    L.append(r"\addlinespace")
    for g, lab in (("normal", "Normal"), ("gamma", "Gamma")):
        L.append(row(lab, A["by_distribution"][g]))
    L.append(r"\addlinespace")
    for g in ("0.1", "2.0", "6.0", "10.0"):
        L.append(row(f"$\\sigma = {float(g):g}$", A["by_sep"][g]))
    L += [r"\bottomrule", r"\end{tabular}"]
    dest = TAB / "tabS_ari.tex"
    dest.write_text("\n".join(L) + "\n")
    print("[tables] wrote", dest, "| excess km vs hc p:",
          {k: _pv_sci(v["excess_km_vs_hc"]["p"]) for k, v in W.items()}, flush=True)


def _pct1(count, n):
    """count/n as a percentage with one decimal, from exact integers (half to even), so an exact
    tie such as 1957/2000 prints 97.8 like the float means of the other tables, not 97.9."""
    return str((Decimal(int(count)) * 100 / Decimal(int(n))).quantize(Decimal("0.1"), ROUND_HALF_EVEN))


def tab_supp(conv="full"):
    """Supplementary k-hat agreement table -> manuscript/supp_table.tex."""
    d = pd.read_parquet(require(FIDELITY_RESULTS))
    out = [r"\begin{tabular}{llrrrrr}", r"\toprule",
           r" & & \multicolumn{4}{c}{$\hat{k}$ recovered from synthetic data (\%)} & Exact \\",
           r"\cmidrule(lr){3-6}",
           r"$\sigma$ & $\hat{k}$ (original) & 2 & 3 & 4 & $\geq 5$ & agreement \\",
           r"\midrule"]
    for algo, label in [("km", r"\textit{$k$-means}"), ("hc", r"\textit{Ward}")]:
        out.append(rf"\multicolumn{{7}}{{l}}{{{label}}} \\")
        for sep in SEPS:
            s = d[d.sep == sep]
            R, S = s[f"khat_real_{algo}_{conv}"], s[f"khat_syn_{algo}_{conv}"]
            agree, n = (R == S).sum(), len(s)
            Rp, Sp = R.clip(upper=5), S.clip(upper=5)
            for i, rl in enumerate([2, 3, 4, 5]):
                cells = [_pct1(((Rp == rl) & (Sp == cl)).sum(), n) for cl in [2, 3, 4, 5]]
                rlab = r"$\geq 5$" if rl == 5 else str(rl)
                first = rf"\multirow{{4}}{{*}}{{{sep:g}}}" if i == 0 else ""
                ag = rf"\multirow{{4}}{{*}}{{${_pct1(agree, n)}\%$}}" if i == 0 else ""
                out.append(f"{first} & {rlab} & " + " & ".join(cells) + f" & {ag} \\\\")
            if not (algo == "hc" and sep == 10):
                out.append(r"\addlinespace")
        if algo == "km":
            out.append(r"\midrule")
    out += [r"\bottomrule", r"\end{tabular}"]
    dest = REPO / "manuscript" / "supp_table.tex"
    dest.write_text("\n".join(out) + "\n")
    print(f"[tables] wrote {dest}", flush=True)


# ---- case-study, n=50 and cross-arm tables ---------------------------------
def tab_case(tag=""):
    """Case-study table -> manuscript/tables/tab_case<tag>.tex."""
    S = json.loads(require(CASE_DIR / f"diabetes_summary{tag}.json").read_text())
    A = S["algos"]
    rows = [("AG", "ag"), ("ARI", "ari"), ("MCD", "mcd"), ("MVD", "mvd"),
            (r"$\Delta G$", "dgini"), ("RVD", "rvd")]
    L = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
         r" & \multicolumn{3}{c}{$k$-means} & \multicolumn{3}{c}{Ward} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
         r"Metric & Synthetic & Bootstrap & Excess & Synthetic & Bootstrap & Excess \\", r"\midrule"]
    for lab, m in rows:
        c = [_f3_minus(A[a][m][k]) for a in ALGOS for k in ("syn", "boot", "excess")]
        L.append(f"{lab} & " + " & ".join(c) + r" \\")
        if m == "ari":
            L.append(r"\addlinespace")
    L.append(r"\addlinespace")
    c = [_f3_minus(A[a]["ari_clin"][k]) for a in ALGOS for k in ("syn", "boot", "excess")]
    L.append(r"ARI (clinical) & " + " & ".join(c) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    dest = TAB / f"tab_case{tag}.tex"
    dest.write_text("\n".join(L) + "\n")
    print(f"[tables] wrote {dest}", flush=True)


def tab_orders(tag=""):
    """Six synthesis orders of the diabetes case study -> tabS_orders<tag>.tex.

    tag "" reads the proper summaries, "_nonproper" the non-proper ones.
    """
    L = [r"\begin{tabular}{llrrrrrrr}", r"\toprule",
         r"Order & Method & AG & \multicolumn{6}{c}{Excess over the bootstrap null} \\",
         r"\cmidrule(lr){4-9}",
         r" & & & AG & ARI & MCD & MVD & $\Delta G$ & RVD \\", r"\midrule"]
    for i, o in enumerate(CASE_ORDERS):
        name = f"diabetes_summary{tag}.json" if i == 0 else f"diabetes_summary{tag}_{o}.json"
        S = json.loads(require(CASE_DIR / name).read_text())
        lab = "--".join(CASE_VAR_ABBR[v] for v in o.split("-"))
        lab += " (main text)" if i == 0 and not tag else ""
        for j, (a, an) in enumerate((("km", "$k$-means"), ("hc", "Ward"))):
            e = S["algos"][a]
            vals = " & ".join(_f3_minus(e[m]["excess"])
                              for m in ("ag", "ari", "mcd", "mvd", "dgini", "rvd"))
            L.append(f"{lab if j == 0 else ''} & {an} & {_f3_minus(e['ag']['syn'])} & {vals}" + r" \\")
        if i < len(CASE_ORDERS) - 1:
            L.append(r"\addlinespace")
    L += [r"\bottomrule", r"\end{tabular}"]
    dest = TAB / f"tabS_orders{tag}.tex"
    dest.write_text("\n".join(L) + "\n")
    print(f"[tables] wrote {dest}", flush=True)


def _count_stratum(I, g):
    """Count-null cell for g = "all", a family ("gamma") or "sep=<s>,<family>"."""
    if g == "all":
        return I["overall"]
    if "," not in g:
        return I["by_distribution"][f"distribution={g}"]
    sep, fam = g.split(",")
    return I["by_sep_x_distribution"][f"{sep},distribution={fam}"]


def tab_n50():
    """Supplementary table: n = 5, m = 1000 beside n = 50, m = 100.

    Rows: AG and AG excess overall and by family, AG by family x sigma,
    then the geometric and scale-free excesses.
    """
    base = results_dir("proper")
    B = {5: json.loads(require(base / "bootstrap_summary.json").read_text()),
         50: json.loads(require(base / "n50_m100" / "bootstrap_summary.json").read_text())}
    cnt = lambda n, g: _count_stratum(B[n]["item1_count_null"]["full"], g)
    wil = lambda n, g, t: B[n]["item1_count_null"]["full"]["wilcoxon_144_scenario_means"][g][t]["p"]
    geo = lambda n: B[n]["item2_geometric_floor"]["overall"]
    gwil = lambda n, m: B[n]["item2_geometric_floor"]["wilcoxon_144_scenario_means"][m]["excess_km_vs_excess_hc"]["p"]
    rvd = lambda n: B[n]["item3_scale_free"]["overall"]
    rwil = lambda n: B[n]["item3_scale_free"]["wilcoxon_144_scenario_means"]["rvd"]["excess_km_vs_excess_hc"]["p"]

    rows = []
    for grp, lab in (("all", "all"), ("gamma", "Gamma"), ("normal", "Normal")):
        rows.append((f"AG ({lab})", lambda n, g=grp: (cnt(n, g)["ag_km"], cnt(n, g)["ag_hc"], wil(n, g, "AG_km_vs_AG_hc"))))
        rows.append((f"AG excess ({lab})", lambda n, g=grp: (cnt(n, g)["ex_km"], cnt(n, g)["ex_hc"], wil(n, g, "excess_km_vs_excess_hc"))))
    rows.append(None)
    for fam, lab in (("gamma", "Gamma"), ("normal", "Normal")):
        for sep in SEPS:
            g = f"sep={sep:g},{fam}"
            rows.append((rf"AG ({lab}, $\sigma = {sep:g}$)",
                         lambda n, g=g: (cnt(n, g)["ag_km"], cnt(n, g)["ag_hc"], wil(n, g, "AG_km_vs_AG_hc"))))
    rows.append(None)
    for m, lab in (("mcd", "MCD"), ("mvd", "MVD"), ("dgini", r"$\Delta G$")):
        rows.append((f"{lab} excess", lambda n, m=m: (geo(n)[f"ex_{m}_km"], geo(n)[f"ex_{m}_hc"], gwil(n, m))))
    rows.append(("RVD excess", lambda n: (rvd(n)["ex_rvd_km"], rvd(n)["ex_rvd_hc"], rwil(n))))

    L = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
         r" & \multicolumn{3}{c}{$n = 5$, $m = 1000$} & \multicolumn{3}{c}{$n = 50$, $m = 100$} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
         r"Quantity & $k$-means & Ward & $p$ & $k$-means & Ward & $p$ \\", r"\midrule"]
    for row in rows:
        if row is None:
            L.append(r"\addlinespace")
            continue
        lab, fn = row
        a, b = fn(5), fn(50)
        L.append(f"{lab} & {_f3_minus(a[0])} & {_f3_minus(a[1])} & {_pv_sci(a[2])} & "
                 f"{_f3_minus(b[0])} & {_f3_minus(b[1])} & {_pv_sci(b[2])} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    dest = TAB / "tabS_n50.tex"
    dest.write_text("\n".join(L) + "\n")
    print(f"[tables] wrote {dest}", flush=True)


def tab_arms():
    """Supplementary table: three-way arm decomposition -> manuscript/tables/tabS_arms.tex."""
    S = json.loads(require(results_dir("proper") / "arm_split.json").read_text())
    L = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
         r" & & \multicolumn{3}{c}{Mean} & \multicolumn{3}{c}{Difference} \\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
         r"Metric & Method & Bootstrap & Non-proper & Proper & Tree & Resampling & Total \\",
         r"\midrule"]
    for m in SPLIT_METRICS:
        for a, lab in (("km", "$k$-means"), ("hc", "Ward")):
            e = S[f"{m}_{a}"]
            L.append(f"{SPLIT_LABEL[m] if a == 'km' else ''} & {lab} & {_f3_clean(e['floor'])} & "
                     f"{_f3_clean(e['nonproper'])} & {_f3_clean(e['proper'])} & "
                     f"{_f3_clean(e['tree']['mean_diff'])} & {_f3_clean(e['resampling']['mean_diff'])} & "
                     f"{_f3_clean(e['total']['mean_diff'])} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    dest = TAB / "tabS_arms.tex"
    dest.write_text("\n".join(L) + "\n")
    print(f"[tables] wrote {dest}", flush=True)


def write_proper_tables():
    """Write all 13 proper LaTeX fragments and manuscript/supp_table.tex."""
    fr = json.loads(require(RESULTS_DIR / "fullrange_summary.json").read_text())
    bs = json.loads(require(RESULTS_DIR / "bootstrap_summary.json").read_text())
    extra = json.loads(require(RESULTS_DIR / "v5_extra_numbers.json").read_text())
    TAB.mkdir(parents=True, exist_ok=True)
    tab_factors(fr)
    tab_null(bs, "full", "tab_null.tex")
    tab_null(bs, "capped", "tabS_null_capped.tex")
    tab_floor_overall(bs)
    tab_floor_strata(bs)
    tab_range(fr, bs)
    tab_collapse(bs)
    tab_baseline(bs, extra)
    tab_ari()
    tab_supp()
    tab_case("")
    tab_orders()
    tab_n50()


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", nargs="?", default="all",
                    choices=["all", "md", "arms", "arm-split", "case"],
                    help="table group to write (default: all proper tables and appendix)")
    ap.add_argument("--tag", default="", help="suffix for the case stage (e.g. _nonproper)")
    return ap.parse_args(argv)


def main(argv=None):
    # 1. Select the table group and enforce proper-arm guards.
    args = parse_args(argv)
    if args.stage == "md":
        write_markdown()
        return
    main_arm_only(f"09_tables {args.stage}" if args.stage != "all" else "09_tables")
    TAB.mkdir(parents=True, exist_ok=True)

    # 2. Write arm-specific extra TeX tables when requested.
    if args.stage == "arm-split":
        tab_arms()
        return
    if args.stage == "case":
        tab_case(args.tag)
        if args.tag in ARM_TAGS:
            tab_orders(args.tag)
        return
    if args.stage == "arms":
        tab_arms()
        tab_case("_nonproper")
        tab_orders("_nonproper")
        return

    # 3. Write the proper Markdown appendix and all proper LaTeX tables.
    write_markdown()
    write_proper_tables()


if __name__ == "__main__":
    main()
