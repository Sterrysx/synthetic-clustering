"""Three-way split of the distortion: bootstrap floor, non-proper CART, proper CART.

Says how much of the excess over the bootstrap floor comes from the tree step
and how much from the extra resampling of proper synthesis.

Usage (with SYNTHCLUST_ARM unset; it reads both arms):
    PYTHONPATH=src python -m synthclust.arm_split

For each metric and clustering method it reports the mean over the 720 dataset
means of three levels
    floor      B    a bootstrap resample of the original rows
    nonproper  NP   syn(..., proper = FALSE): the trees are fitted to the original data
    proper     P    syn(..., proper = TRUE):  each tree is fitted to its own bootstrap sample
and three contrasts, each with a Wilcoxon signed-rank test on the 144 scenario
means (the test used everywhere else in the paper):
    tree        NP - B    the tree step alone
    resampling  P - NP    what proper synthesis adds
    total       P - B     the excess reported in the main text

PRE:  both arms have khat_fidelity_full, relative_metrics and ari_pairs in their own
      results folder, with the same number of draws for every dataset; the floor
      (bootstrap_null, ari_boot) is in the proper arm's folder.
POST: results/arm_split.json and manuscript/tables/tabS_arms.tex. The Bootstrap and
      Proper columns equal the stored summaries behind the main text (anchor()).

AG and RR use the full candidate range 2..8, as in the main text.
"""
import json

import pandas as pd

from synthclust import bootstrap_null as bn
from synthclust.paths import ARMS, REPO, main_arm_only, results_dir

KEYS, SCEN, ALGOS = bn.KEYS, bn.SCEN, bn.ALGOS
METRICS = ("ag", "rr", "ari", "mcd", "mvd", "dgini", "rvd")
LABEL = dict(ag="AG", rr="RR", ari="ARI", mcd="MCD", mvd="MVD", dgini=r"$\Delta G$", rvd="RVD")
OUT_JSON = results_dir("proper") / "arm_split.json"
OUT_TEX = REPO / "manuscript" / "tables" / "tabS_arms.tex"


def arm_means(arm):
    """Dataset means (720 rows) of every metric for one synthesis arm."""
    R = results_dir(arm)
    d = pd.read_parquet(R / "khat_fidelity_full.parquet")
    for a in ALGOS:
        d[f"ag_{a}"] = (d[f"khat_syn_{a}_full"] == d[f"khat_real_{a}_full"]).astype(float)
        d[f"rr_{a}"] = (d[f"khat_syn_{a}_full"] == d["k"]).astype(float)
    cols = [f"{m}_{a}" for m in ("ag", "rr", "mcd", "mvd", "dgini") for a in ALGOS]
    cols += [f"khat_real_{a}_full" for a in ALGOS]          # constant within a dataset
    out = d.groupby(KEYS)[cols].mean().reset_index()
    for name, m in (("relative_metrics", "rvd"), ("ari_pairs", "ari")):
        t = pd.read_parquet(R / f"{name}.parquet")
        assert len(t) == len(d), (arm, name, len(t), len(d))
        out = out.merge(t.groupby(KEYS)[[f"{m}_{a}" for a in ALGOS]].mean().reset_index(),
                        on=KEYS, validate="one_to_one")
    draws = d.groupby(KEYS).size()
    assert len(out) == 720 and draws.nunique() == 1, (arm, len(out), draws.unique())
    return out.sort_values(KEYS).reset_index(drop=True), int(draws.iloc[0])


def floor_means():
    """Dataset means of the bootstrap floor, as bootstrap_null.summarize builds them."""
    R = results_dir("proper")
    bo = pd.read_parquet(R / "bootstrap_null.parquet")
    bo["ag"] = (bo.khat_boot_full == bo.khat_real_full).astype(float)
    bo["rr"] = (bo.khat_boot_full == bo.k).astype(float)
    fl = bo.pivot_table(index=KEYS, columns="algo", aggfunc="mean",
                        values=["ag", "rr", "mcd", "mvd", "dgini", "rvd", "khat_real_full"])
    fl.columns = [f"khat_real_{a}_full" if m == "khat_real_full" else f"{m}_{a}"
                  for m, a in fl.columns]
    ab = pd.read_parquet(R / "ari_boot.parquet").groupby(KEYS)[[f"ari0_{a}" for a in ALGOS]].mean()
    fl = fl.reset_index().merge(ab.rename(columns=lambda c: c.replace("ari0", "ari")).reset_index(),
                                on=KEYS, validate="one_to_one")
    assert len(fl) == 720, len(fl)
    return fl.sort_values(KEYS).reset_index(drop=True)


def split(B, NP, P):
    """Level means and the three contrasts, overall and by separation.

    PRE: the three tables hold the same 720 datasets in the same row order, and
    agree on k-hat of the original data.
    """
    same = [f"khat_real_{a}_full" for a in ALGOS]
    for t in (NP, P):
        assert (t[KEYS].astype(str).values == B[KEYS].astype(str).values).all()
        assert (t[same].values == B[same].values).all(), "k-hat of the original data differs"
    out = {}
    for m in METRICS:
        for a in ALGOS:
            c = f"{m}_{a}"
            t = B[KEYS].assign(B=B[c], NP=NP[c], P=P[c])
            assert not t[["B", "NP", "P"]].isna().any().any(), c
            sc = t.groupby(SCEN)[["B", "NP", "P"]].mean().reset_index()
            e = dict(floor=float(t.B.mean()), nonproper=float(t.NP.mean()),
                     proper=float(t.P.mean()),
                     tree=bn._wil(sc.NP, sc.B), resampling=bn._wil(sc.P, sc.NP),
                     total=bn._wil(sc.P, sc.B))
            e["by_sep"] = {bn._lvl(s): {k: float(g[k].mean()) for k in ("B", "NP", "P")}
                           for s, g in t.groupby("sep")}
            out[c] = e
    return out


def anchor(S):
    """Formula anchor: the floor and proper means must be the main text's numbers.

    They are read from bootstrap_summary.json, fullrange_summary.json and
    ari_summary.json, which bootstrap_null and ari_null wrote from the same tables.
    """
    R = results_dir("proper")
    b = json.loads((R / "bootstrap_summary.json").read_text())
    cnt = b["item1_count_null"]["full"]["overall"]
    geo = b["item2_geometric_floor"]["overall"]
    rel = b["item3_scale_free"]["overall"]
    rr = json.loads((R / "fullrange_summary.json").read_text())["full"]["overall"]
    ari = json.loads((R / "ari_summary.json").read_text())["overall"]
    for a in ALGOS:
        want = {"ag": (cnt[f"ag0_{a}"], cnt[f"ag_{a}"]), "rr": (cnt[f"rr0_{a}"], rr[f"rr_{a}"]),
                "ari": (ari[f"ari0_{a}"], ari[f"ari_{a}"]),
                "rvd": (rel[f"floor_rvd_{a}"], rel[f"rvd_{a}"])}
        want.update({m: (geo[f"floor_{m}_{a}"], geo[f"{m}_{a}"]) for m in ("mcd", "mvd", "dgini")})
        for m, (floor, proper) in want.items():
            e = S[f"{m}_{a}"]
            assert abs(e["floor"] - floor) < 1e-9 and abs(e["proper"] - proper) < 1e-9, \
                (m, a, e["floor"], floor, e["proper"], proper)


def write_table(S):
    f3 = lambda x: (f"{x:.3f}" if round(x, 3) != 0 else "0.000").replace("-", "$-$")
    L = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
         r" & & \multicolumn{3}{c}{Mean} & \multicolumn{3}{c}{Difference} \\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
         r"Metric & Method & Bootstrap & Non-proper & Proper & Tree & Resampling & Total \\",
         r"\midrule"]
    for m in METRICS:
        for a, lab in (("km", "$k$-means"), ("hc", "Ward")):
            e = S[f"{m}_{a}"]
            L.append(f"{LABEL[m] if a == 'km' else ''} & {lab} & {f3(e['floor'])} & "
                     f"{f3(e['nonproper'])} & {f3(e['proper'])} & "
                     f"{f3(e['tree']['mean_diff'])} & {f3(e['resampling']['mean_diff'])} & "
                     f"{f3(e['total']['mean_diff'])} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    OUT_TEX.write_text("\n".join(L) + "\n")


def main():
    main_arm_only("arm_split")
    (P, m_p), (NP, m_np) = (arm_means(a) for a in ARMS)
    S = split(floor_means(), NP, P)
    anchor(S)
    S["_draws_per_dataset"] = dict(proper=m_p, nonproper=m_np)
    OUT_JSON.write_text(json.dumps(S, indent=1))
    write_table(S)
    print(f"wrote {OUT_JSON} and {OUT_TEX}  (draws per dataset: proper {m_p}, nonproper {m_np})")
    p = lambda w: "none" if w["p"] is None else f"{w['p']:.2g}"    # none: all 144 differences are 0
    for c, e in S.items():
        if not c.startswith("_"):
            print(f"{c:9s} B {e['floor']:.4f}  NP {e['nonproper']:.4f}  P {e['proper']:.4f}  "
                  f"tree {e['tree']['mean_diff']:+.4f} (p={p(e['tree'])})  "
                  f"resampling {e['resampling']['mean_diff']:+.4f} (p={p(e['resampling'])})  "
                  f"total {e['total']['mean_diff']:+.4f}")


if __name__ == "__main__":
    main()
