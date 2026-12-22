"""Independent number check of the v5 manuscript (Phase 3).

Recomputes, from the stored per-row results only
    results/khat_fidelity_full.parquet   (720,000 original-synthetic pairs)
    results/bootstrap_null.parquet       (720 datasets x B=30 x 2 algorithms)
    results/relative_metrics.parquet     (scale-free metrics, 720,000 pairs)
    results/khat_fidelity_full_m100.parquet
    results/nonproper/relative_metrics.parquet (the three-way split in the abstract)
    results/logs/v5check_seed_test_rows.parquet (make seeds; checked against its summary JSON)
    results/nonproper/{khat_fidelity_full,bootstrap_null,relative_metrics,ari_pairs}.parquet
    results/ari_pairs.parquet, results/ari_boot.parquet (transferred ARI)
    results/case_study/diabetes_original.csv and diabetes_draws*.csv (case study, 12 runs)
and the summaries of the timing checks,
results/scaling_timings.json, results/logs/v5check_scaling.json and v5check_thread_bench.json (make timing), the numbers reported in the abstract, Sections 2-6 and Tables 2-5 of main.tex,
in Tables S1-S8, S10, S11, S13, S14 and the related prose of supplementary.tex, and in the cover
letter, and
compares each with the value printed in the manuscript. It does not import analyze/08_numbers.py
or analyze/09_tables.py, so it is independent of the code that wrote the summaries and tables;
it does rely on the per-row files written by analyze/04_fidelity.py and 05_floor.py.
One exception: the block "summary files" reads the JSON summaries that analyze/ writes for the
transferred ARI, the split into trees and extra resampling, and the n = 50 replication; those
checks tie the prose to the stored results but are not independent of analyze/.
Table S12 (n = 50) is checked from that run's per-row files when SYNTHCLUST_N50 names its results
directory. Not checked: Table S9 (stage times of an earlier run), the leaf counts of the
non-proper trees, and facts about the diabetes data taken from the literature.

Run from anywhere:  python manuscript/joc_prep/verify_numbers.py [--lines OUT.json]
The large parquet files are not in git: set SYNTHCLUST_RESULTS to the results directory of a
complete run (default: results/ of this repository).
Writes manuscript/joc_prep/VERIFICATION.md and prints a one-line summary. Each prose number
is tied to one line of the .tex files (section heading plus an optional `at` hint); the
report lists that line, any number it cannot tie to exactly one line, and other places that
print the same value (possible repeats). --lines also writes every prose number with its
line as JSON, for edit planning.
"""
import argparse, itertools, json, os, pathlib, re
import numpy as np, pandas as pd
from scipy import stats

ap = argparse.ArgumentParser(description="Check the numbers printed in the manuscript against the results.")
ap.add_argument("--lines", type=pathlib.Path, help="also write every prose number with its line as JSON")
args = ap.parse_args()

J = pathlib.Path(__file__).resolve().parent
M = J.parent
R = pathlib.Path(os.environ.get("SYNTHCLUST_RESULTS", M.parent / "results"))  # proper arm
F = ["p", "k", "rho", "sep", "distribution"]
SEPS = [0.1, 2.0, 6.0, 10.0]

# ---------------------------------------------------------------- data
def scen(R):
    """PRE: R holds khat_fidelity_full, bootstrap_null and relative_metrics parquet files of one
    complete run (720,000 pairs). POST: (S, d, repl, kr): the 144 scenario means with the floor,
    observed and excess columns, the per-pair rows, replicate means and replicate k-hats."""
    kf = pd.read_parquet(R / "khat_fidelity_full.parquet")
    bn = pd.read_parquet(R / "bootstrap_null.parquet")
    rm = pd.read_parquet(R / "relative_metrics.parquet")
    assert len(kf) == 720_000 and len(rm) == 720_000 and len(bn) == kf.groupby(F + ["rep"]).ngroups * 30 * 2

    d = kf.copy()
    for a in ["km", "hc"]:
        for r in ["full", "capped"]:
            d[f"rr_{a}_{r}"] = (d[f"khat_syn_{a}_{r}"] == d.k).astype(float)
            d[f"ag_{a}_{r}"] = (d[f"khat_syn_{a}_{r}"] == d[f"khat_real_{a}_{r}"]).astype(float)
            d[f"or_{a}_{r}"] = (d[f"khat_real_{a}_{r}"] == d.k).astype(float)
    cnt = [c for c in d.columns if c[:3] in ("rr_", "ag_", "or_")]
    S = d.groupby(F)[cnt + [f"{m}_{a}" for m in ("mcd", "mvd", "dgini", "sil_real", "sil_syn")
                             for a in ("km", "hc")]].mean().reset_index()
    repl = d.groupby(F + ["rep"])[cnt].mean().reset_index()
    kr = d.groupby(F + ["rep"])[[f"khat_real_{a}_{r}" for a in ("km", "hc")
                                 for r in ("full", "capped")]].first().reset_index()

    b = bn.copy()
    for r in ["full", "capped"]:
        khat = f"khat_boot_{r}_copyfree" if f"khat_boot_{r}_copyfree" in b else f"khat_boot_{r}"
        b[f"ag0_{r}"] = (b[khat] == b[f"khat_real_{r}"]).astype(float)
    MET = ["mcd", "mvd", "dgini", "rvd", "mvd_pc", "mcd_sd"]
    bd = b.groupby(F + ["rep", "algo"])[["ag0_full", "ag0_capped"] + MET + ["khat_real_full"]].mean().reset_index()
    # bootstrap file's k-hat of the original must equal the fidelity file's
    chk = bd.pivot_table(index=F + ["rep"], columns="algo", values="khat_real_full").reset_index().merge(kr, on=F + ["rep"])
    assert (chk.km == chk.khat_real_km_full).all() and (chk.hc == chk.khat_real_hc_full).all()
    bs = bd.groupby(F + ["algo"])[["ag0_full", "ag0_capped"] + MET].mean().reset_index()
    bw = bs.pivot_table(index=F, columns="algo").reset_index()
    bw.columns = [c[0] if c[1] == "" else f"fl_{c[0]}_{c[1]}" for c in bw.columns]
    rms = rm.groupby(F)[[f"{m}_{a}" for m in MET for a in ("km", "hc")]].mean().reset_index()
    rms.columns = [c if c in F else "o_" + c for c in rms.columns]
    S = S.merge(bw, on=F).merge(rms, on=F)
    assert len(S) == 144
    for a in ("km", "hc"):
        assert np.allclose(S[f"mcd_{a}"], S[f"o_mcd_{a}"]) and np.allclose(S[f"mvd_{a}"], S[f"o_mvd_{a}"])
        S[f"ag0_{a}"] = S[f"fl_ag0_full_{a}"]
        S[f"ex_{a}"] = S[f"ag_{a}_full"] - S[f"ag0_{a}"]
        S[f"exc_{a}"] = S[f"ag_{a}_capped"] - S[f"fl_ag0_capped_{a}"]
        for m in MET:
            S[f"ex_{m}_{a}"] = S[f"o_{m}_{a}"] - S[f"fl_{m}_{a}"]
    return S, d, repl, kr


S, d, repl, kr = scen(R)
MET = ["mcd", "mvd", "dgini", "rvd", "mvd_pc", "mcd_sd"]
cnt = [c for c in d.columns if c[:3] in ("rr_", "ag_", "or_")]

def wil(x, y):
    """scipy default Wilcoxon signed-rank on paired scenario means; differences
    rounded to 1e-12 so that floating-point noise does not break ties."""
    dd = np.round(np.asarray(x, float) - np.asarray(y, float), 12)
    r = stats.wilcoxon(dd)
    return dict(W=float(r.statistic), p=float(r.pvalue),
                pos=int((dd > 0).sum()), neg=int((dd < 0).sum()), tie=int((dd == 0).sum()))


def mean(df, col, **flt):
    for k_, v in flt.items():
        df = df[df[k_].isin(v) if isinstance(v, (list, tuple)) else df[k_] == v]
    return float(df[col].mean())


G = lambda **f: S.pipe(lambda s: s[np.logical_and.reduce([s[k_] == v for k_, v in f.items()])] if f else s)

# ---------------------------------------------------------------- tests
T = {}
T["RR"] = wil(S.rr_km_full, S.rr_hc_full); T["AG"] = wil(S.ag_km_full, S.ag_hc_full)
T["RRc"] = wil(S.rr_km_capped, S.rr_hc_capped); T["AGc"] = wil(S.ag_km_capped, S.ag_hc_capped)
T["AGnull_km"] = wil(S.ag_km_full, S.ag0_km); T["AGnull_hc"] = wil(S.ag_hc_full, S.ag0_hc)
T["null"] = wil(S.ag0_km, S.ag0_hc); T["ex"] = wil(S.ex_km, S.ex_hc); T["exc"] = wil(S.exc_km, S.exc_hc)
for dist in ("gamma", "normal"):
    s = G(distribution=dist)
    T[f"AG_{dist}"] = wil(s.ag_km_full, s.ag_hc_full); T[f"null_{dist}"] = wil(s.ag0_km, s.ag0_hc)
    T[f"ex_{dist}"] = wil(s.ex_km, s.ex_hc)
    for sp in SEPS:
        t = s[s.sep == sp]; T[f"AG_{dist}_{sp}"] = wil(t.ag_km_full, t.ag_hc_full)
for m in MET:
    T[f"obs_{m}"] = wil(S[f"o_{m}_km"], S[f"o_{m}_hc"]); T[f"floor_{m}"] = wil(S[f"fl_{m}_km"], S[f"fl_{m}_hc"])
    T[f"exdiff_{m}"] = wil(S[f"ex_{m}_km"], S[f"ex_{m}_hc"])
    for a in ("km", "hc"):
        T[f"cart_{m}_{a}"] = wil(S[f"o_{m}_{a}"], S[f"fl_{m}_{a}"])


def eta2(col, inter=False):
    """partial eta^2 in the balanced 3x4x3x2x2 design (x5 replicates) from
    orthogonal effect decomposition; identical to OLS with factor coding."""
    df = repl.copy(); y = df[col].values; gm = y.mean(); fitted = np.full(len(y), gm); SS = {}
    for f in F:
        e = df.groupby(f)[col].transform("mean") - gm; SS[f] = float((e ** 2).sum()); fitted = fitted + e
    if inter:
        for f1, f2 in itertools.combinations(F, 2):
            e = (df.groupby([f1, f2])[col].transform("mean") - df.groupby(f1)[col].transform("mean")
                 - df.groupby(f2)[col].transform("mean") + gm)
            SS[f"{f1}:{f2}"] = float((e ** 2).sum()); fitted = fitted + e
    rss = float(((y - fitted) ** 2).sum()); tss = float(((y - gm) ** 2).sum())
    return {"R2": 1 - rss / tss, **{k_: v / (v + rss) for k_, v in SS.items()}}


E = {c: eta2(c) for c in ("rr_km_full", "rr_hc_full", "ag_km_full", "ag_hc_full")}
E2 = {c: eta2(c, True) for c in ("ag_km_full", "ag_hc_full")}

# collapse cells, rho/p shares
o = kr.copy()
def collapse(a, r):
    t = o[o.k >= 3]
    cs = t.groupby(F)[f"khat_real_{a}_{r}"].apply(lambda x: bool((x == 2).all()))
    cells = set(cs[cs].index)
    Sk = S.set_index(F); k3 = Sk[Sk.index.get_level_values("k") >= 3]
    ins = k3[[i in cells for i in k3.index]][f"ag_{a}_{r}"].mean()
    out = k3[[i not in cells for i in k3.index]][f"ag_{a}_{r}"].mean()
    seps = {i[F.index("sep")] for i in cells}
    return dict(share2=float((t[f"khat_real_{a}_{r}"] == 2).mean()), n=len(cells), evals=len(cells) * 5000 / 720000,
                inside=float(ins), outside=float(out), maxsep=max(seps),
                p10=float((o[(o.p == 10) & (o.sep <= 2)][f"khat_real_{a}_{r}"] == 2).mean()))
COL = {(r, a): collapse(a, r) for r in ("full", "capped") for a in ("km", "hc")}
le2 = o[o.sep <= 2]
SH = {(rh, a): float((le2[le2.rho == rh][f"khat_real_{a}_full"] == 2).mean()) for rh in (0.0, 0.4) for a in ("km", "hc")}

def pairs(a):
    return kr.groupby(F)[f"khat_real_{a}_full"].apply(
        lambda x: np.mean([u == v for u, v in itertools.combinations(x.values, 2)])).rename(f"pair_{a}").reset_index()
S = S.merge(pairs("km"), on=F).merge(pairs("hc"), on=F)

same_rr = float(((d.khat_syn_km_full == d.k) == (d.khat_syn_hc_full == d.k)).mean())

# contingency table S1
def cont(a):
    out = {}
    for sp in SEPS:
        t = d[d.sep == sp]
        ro, sy = t[f"khat_real_{a}_full"].clip(upper=5), t[f"khat_syn_{a}_full"].clip(upper=5)
        ct = pd.crosstab(ro, sy).reindex(index=[2, 3, 4, 5], columns=[2, 3, 4, 5], fill_value=0) / len(t) * 100
        lo = float((t[f"khat_syn_{a}_full"] < t[f"khat_real_{a}_full"]).mean() * 100)
        hi = float((t[f"khat_syn_{a}_full"] > t[f"khat_real_{a}_full"]).mean() * 100)
        out[sp] = (ct, float((t[f"khat_syn_{a}_full"] == t[f"khat_real_{a}_full"]).mean() * 100), lo, hi, len(t))
    return out
CT = {a: cont(a) for a in ("km", "hc")}

# m = 100 against m = 1000 (Supplementary Section S8)
k100 = pd.read_parquet(R / "khat_fidelity_full_m100.parquet")
def margins(df):
    dd = df.copy(); cols = []
    for a in ("km", "hc"):
        for r in ("full", "capped"):
            dd[f"rr_{a}_{r}"] = (dd[f"khat_syn_{a}_{r}"] == dd.k).astype(float)
            dd[f"ag_{a}_{r}"] = (dd[f"khat_syn_{a}_{r}"] == dd[f"khat_real_{a}_{r}"]).astype(float)
            cols += [f"rr_{a}_{r}", f"ag_{a}_{r}"]
    cols += [f"{m}_{a}" for m in ("mcd", "mvd", "dgini") for a in ("km", "hc")]
    out = {("all", c): float(dd[c].mean()) for c in cols}
    for f in F:
        for lvl, row in dd.groupby(f)[cols].mean().iterrows():
            out.update({(f, lvl, c): float(row[c]) for c in cols})
    return out
m1, m0 = margins(d), margins(k100)
M100 = max(abs(m1[x] - m0[x]) for x in m1)
TIM = json.loads((R / "scaling_timings.json").read_text())
SP = {int(w): TIM["1"] / v for w, v in TIM.items()}
SCAL = json.loads((R / "logs" / "v5check_scaling.json").read_text())  # make timing
BENCH = json.loads((R / "logs" / "v5check_thread_bench.json").read_text())
assert TIM == SCAL["seconds"], "scaling_timings.json and logs/v5check_scaling.json disagree"
SR0 = pd.read_parquet(R / "logs" / "v5check_seed_test_rows.parquet")  # make seeds: one row per pair
SEED = dict(pairs=len(SR0), khat_same=(SR0.khat_syn_km_full == SR0.khat_syn_km_full_indep).mean(),
            AG_seed42=(SR0.khat_syn_km_full == SR0.khat_real_km_full).mean(),
            AG_indep=(SR0.khat_syn_km_full_indep == SR0.khat_real_km_full).mean(),
            **{f"{m}_{t}": SR0[f"{c_}_km{x}"].mean() for m, c_ in (("MCD", "mcd"), ("MVD", "mvd"), ("dG", "dgini"))
               for t, x in (("seed42", ""), ("indep", "_indep"))})
_js = json.loads((R / "logs" / "v5check_seed_test.json").read_text())
assert all(np.isclose(SEED[k_], _js[k_]) for k_ in _js if k_ not in ("AG_p_t", "data_dir")), "seed rows and their summary JSON disagree"
NP = pd.read_parquet(R / "nonproper" / "relative_metrics.parquet")  # non-proper synthesis, same 720,000 pairs
assert len(NP) == 720_000

# ---------------------------------------------------------------- claims
# (where, value shown in the manuscript, recomputed value, kind)
# kind: 'd' decimal as printed; 'pct' printed as percentage; 'int'; 'p' two
# significant figures (a x 10^-b); 'W' test statistic; 'lt:<bound>' upper bound
# at: text printed before the number with no other digit in between (it may itself hold
# numbers), needed when the same value is printed twice in the section of `where`.
# words: for a check whose number is not printed, the words that carry the claim.
C = []
seq = lambda xs, i, first: first if i == 0 else f"${xs[i - 1]}$" + ("," if i < len(xs) - 1 else " and")  # hint in "a, b and c"
def c(where, shown, val, kind="d", at=None, words=None): C.append((where, shown, val, kind, (at, words)))

g = lambda col, **f: mean(S, col, **f)
A = {"km": "k-means", "hc": "Ward"}
# Abstract
c("Abstract", "0.84", g("ag_km_full")); c("Abstract", "0.81", g("ag_hc_full"), at="vs.")
c("Abstract", "0.81", g("ag_km_full", distribution="gamma"), at="Gamma data ("); c("Abstract", "0.73", g("ag_hc_full", distribution="gamma"))
c("Abstract", "0.87", g("ag_km_full", distribution="normal")); c("Abstract", "0.89", g("ag_hc_full", distribution="normal"))
# shares of the observed distortion (proper synthesis): floor, trees (non-proper minus floor), extra resampling
SPL = {(m, a): (g(f"fl_{m}_{a}"), NP[f"{m}_{a}"].mean(), g(f"o_{m}_{a}")) for m in ("mcd", "mvd", "rvd", "mcd_sd") for a in ("km", "hc")}
FLS = [f / o for f, n, o in SPL.values()]; TRS = [(n - f) / o for f, n, o in SPL.values()]; RSS = [(o - n) / o for f, n, o in SPL.values()]
for w in ("Abstract", "Cover letter"):
    c(f"{w} floor share of centroid/dispersion distortion, min", "63", min(FLS), "pct0"); c(f"{w} floor share of centroid/dispersion distortion, max", "88", max(FLS), "pct0")
c("Abstract tree share, min", "4", min(TRS), "pct0", at="the trees"); c("Abstract tree share, max", "16", max(TRS), "pct0", at="the trees $4$--")
c("Cover letter tree share, min", "4", min(TRS), "pct0", at="smaller part ("); c("Cover letter tree share, max", "16", max(TRS), "pct0", at="smaller part (4–")
c("Abstract extra-resampling share, min", "8", min(RSS), "pct0", at="proper synthesis"); c("Abstract extra-resampling share, max", "21", max(RSS), "pct0", at="proper synthesis $8$--")
# 2 Synthetic data: k-means refits with independent seeds
c("S2 seeds pairs", "14,400", SEED["pairs"], "int"); c("S2 seeds khat unchanged", "95.5", SEED["khat_same"], "pct")
c("S2 seeds AG", "0.8414", SEED["AG_seed42"]); c("S2 seeds AG", "0.8400", SEED["AG_indep"], at="versus")
SR = pd.read_parquet(R / "logs" / "v5check_seed_test_rows.parquet")  # per-scenario AG with the shared and the independent seeds
SR = SR.assign(a=SR.khat_syn_km_full == SR.khat_real_km_full, b=SR.khat_syn_km_full_indep == SR.khat_real_km_full).groupby(["p", "k", "rho", "sep", "distribution"])[["a", "b"]].mean()
c("S2 seeds AG paired t-test p", "0.27", stats.ttest_rel(SR.a, SR.b).pvalue, "p")
c("S2 seeds AG change", "0.0014", abs(SEED["AG_seed42"] - SEED["AG_indep"]), at="changed mean AG by")
c("S2 seeds MCD/MVD/dG change", "0.001", max(abs(SEED[f"{m}_seed42"] - SEED[f"{m}_indep"]) for m in ("MCD", "MVD", "dG")), "lt:0.001", at="by less than")
# 3.2 Number of groups
for sp, (x, y) in zip(SEPS, [("0.247", "0.280"), ("0.295", "0.297"), ("0.816", "0.801"), ("0.941", "0.940")]):
    c(f"S3.2 RR sigma={sp:g}", x, g("rr_km_full", sep=sp)); c(f"S3.2 RR sigma={sp:g}", y, g("rr_hc_full", sep=sp))
c("S3.2 AG sigma=0.1", "0.694", g("ag_km_full", sep=0.1)); c("S3.2 AG sigma=0.1", "0.667", g("ag_hc_full", sep=0.1))
c("S3.2 AG sigma=10", "0.978", g("ag_km_full", sep=10.0)); c("S3.2 AG sigma=10", "0.973", g("ag_hc_full", sep=10.0))
c("S3.2 AG overall", "0.844", g("ag_km_full"), at="overall agreement of"); c("S3.2 AG overall", "0.811", g("ag_hc_full"))
c("S3.2 orig. recovery sigma=0.1", "0.239", g("or_km_full", sep=0.1)); c("S3.2 orig. recovery sigma=0.1", "0.322", g("or_hc_full", sep=0.1))
for kk, x in zip((2, 3, 4), ("0.799", "0.479", "0.446")): c(f"S3.2 RR k={kk} (k-means)", x, g("rr_km_full", k=kk))
c("S3.2 RR k>=3, sigma<=2, max", "0.14", float(S[(S.k >= 3) & (S.sep <= 2)].groupby(["k", "sep"])[["rr_km_full", "rr_hc_full"]].mean().max().max()), "ub")
c("S3.2 RR k>=3, sigma=10, min (about)", "0.90", float(S[(S.k >= 3) & (S.sep == 10)].groupby("k")[["rr_km_full", "rr_hc_full"]].mean().min().min()), "d", at="about")
for kk, x in zip((2, 3, 4), ("0.847", "0.835", "0.848")): c(f"S3.2 AG k={kk} (k-means)", x, g("ag_km_full", k=kk))
c("S3.2 eta2 RR sep", "0.533", E["rr_km_full"]["sep"]); c("S3.2 eta2 RR sep", "0.556", E["rr_hc_full"]["sep"])
c("S3.2 eta2 RR k", "0.235", E["rr_km_full"]["k"]); c("S3.2 eta2 RR k", "0.308", E["rr_hc_full"]["k"])
c("S3.2 eta2 AG sep", "0.243", E["ag_km_full"]["sep"]); c("S3.2 eta2 AG sep", "0.241", E["ag_hc_full"]["sep"])
c("S3.2 eta2 AG rho", "0.127", E["ag_km_full"]["rho"]); c("S3.2 eta2 AG rho", "0.062", E["ag_hc_full"]["rho"])
c("S3.2 eta2 AG distribution", "0.020", E["ag_km_full"]["distribution"]); c("S3.2 eta2 AG distribution", "0.112", E["ag_hc_full"]["distribution"])
c("S3.2 eta2 AG k (about)", "0.001", max(E["ag_km_full"]["k"], E["ag_hc_full"]["k"]), at="with $k$ at about"); c("S3.2 eta2 AG k (about, min)", "0.001", min(E["ag_km_full"]["k"], E["ag_hc_full"]["k"]), at="with $k$ at about")
c("S3.2 R2 main effects AG", "0.333", E["ag_km_full"]["R2"]); c("S3.2 R2 main effects AG", "0.368", E["ag_hc_full"]["R2"])
c("S3.2 R2 two-way AG", "0.573", E2["ag_km_full"]["R2"]); c("S3.2 R2 two-way AG", "0.579", E2["ag_hc_full"]["R2"])
c("S3.2 eta2 rho x sep", "0.272", E2["ag_km_full"]["rho:sep"]); c("S3.2 eta2 rho x sep", "0.164", E2["ag_hc_full"]["rho:sep"])
# Table 2 footnote
c("Table 2 note: collapse cells k-means", "19", COL[("full", "km")]["n"], "int"); c("Table 2 note: collapse cells Ward", "24", COL[("full", "hc")]["n"], "int")
c("Table 2 note: share of evaluations", "13.2", COL[("full", "km")]["evals"], "pct"); c("Table 2 note: share of evaluations", "16.7", COL[("full", "hc")]["evals"], "pct")
for a in ("km", "hc"):
    c(f"Table 2 note: AG inside ({A[a]})", {"km": "0.938", "hc": "0.919"}[a], COL[("full", a)]["inside"])
    c(f"Table 2 note: AG outside ({A[a]})", {"km": "0.818", "hc": "0.770"}[a], COL[("full", a)]["outside"])
c("Table 2 note: all collapse cells at sigma<=2", "2", max(COL[(r, a)]["maxsep"] for r in ("full", "capped") for a in ("km", "hc")), "le:2", words="All collapse cells lie at")
# 3.2 further patterns
c("S3.2 AG rho=0.4 vs 0 (k-means)", "0.921", g("ag_km_full", rho=0.4)); c("S3.2 AG rho=0.4 vs 0 (k-means)", "0.766", g("ag_km_full", rho=0.0))
c("S3.2 AG rho=0.4 vs 0 (Ward)", "0.869", g("ag_hc_full", rho=0.4)); c("S3.2 AG rho=0.4 vs 0 (Ward)", "0.754", g("ag_hc_full", rho=0.0))
c("S3.2 khatR=2, sigma<=2, rho=0.4", "84.4", SH[(0.4, "km")], "pct"); c("S3.2 khatR=2, sigma<=2, rho=0.4", "85.6", SH[(0.4, "hc")], "pct")
c("S3.2 khatR=2, sigma<=2, rho=0", "43.3", SH[(0.0, "km")], "pct"); c("S3.2 khatR=2, sigma<=2, rho=0", "63.9", SH[(0.0, "hc")], "pct")
ge6 = S[S.sep >= 6]
c("S3.2 AG sigma>=6 rho=0.4/0 (k-means)", "0.944", mean(ge6, "ag_km_full", rho=0.4)); c("S3.2 AG sigma>=6 rho=0.4/0 (k-means)", "0.964", mean(ge6, "ag_km_full", rho=0.0), at="$0.944$ versus")
c("S3.2 AG sigma>=6 rho=0.4/0 (Ward)", "0.916", mean(ge6, "ag_hc_full", rho=0.4)); c("S3.2 AG sigma>=6 rho=0.4/0 (Ward)", "0.948", mean(ge6, "ag_hc_full", rho=0.0), at="$0.916$ versus")
le2S = S[S.sep <= 2]
XS = ("0.521", "0.704", "0.849")
for i, pp in enumerate((2, 5, 10)): c(f"S3.2 Ward AG sigma<=2 p={pp}", XS[i], mean(le2S, "ag_hc_full", p=pp), at=seq(XS, i, "rises with $p$ ("))
c("S3.2 khatR=2 at p=10, sigma<=2", "85.0", COL[("full", "km")]["p10"], "pct"); c("S3.2 khatR=2 at p=10, sigma<=2", "89.2", COL[("full", "hc")]["p10"], "pct")
for pp, x, y in zip((2, 5, 10), ("0.948", "0.932", "0.907"), ("0.923", "0.894", "0.854")):
    c(f"S3.2 AG sigma=6 p={pp}", x, g("ag_km_full", sep=6.0, p=pp), at="$k$-means" if pp == 2 else None)
    c(f"S3.2 AG sigma=6 p={pp} (Ward)", y, g("ag_hc_full", sep=6.0, p=pp), at="Ward" if pp == 2 else None)
# 3.3 null
c("S3.3 AG0 overall", "0.887", g("ag0_km")); c("S3.3 AG0 overall", "0.833", g("ag0_hc"), at="$k$-means and")
c("S3.3 excess overall", "-0.043", g("ex_km")); c("S3.3 excess overall", "-0.021", g("ex_hc"))
for a, (n1, n2, n3, pv) in (("km", ("98", "10", "36", "9.4e-15")), ("hc", ("93", "25", "26", "1.0e-9"))):
    t = T[f"AGnull_{a}"]
    c(f"S3.3 AG below null ({A[a]})", n1, t["neg"], "int"); c(f"S3.3 AG above null ({A[a]})", n2, t["pos"], "int", at="$k$-means (" if a == "km" else "for Ward (")
    c(f"S3.3 ties ({A[a]})", n3, t["tie"], "int", at="above,"); c(f"S3.3 Wilcoxon p ({A[a]})", pv, t["p"], "p")
c("S3.3 bootstrap fails", "11.3", 1 - g("ag0_km"), "pct"); c("S3.3 bootstrap fails", "16.7", 1 - g("ag0_hc"), "pct")
c("S3.3 independent pairs", "0.767", g("pair_km")); c("S3.3 independent pairs", "0.757", g("pair_hc"))
# 3.4 geometry
c("S3.4 MCD sigma=0.1", "0.608", g("o_mcd_km", sep=0.1), at="from"); c("S3.4 MCD sigma=0.1", "0.865", g("o_mcd_hc", sep=0.1))
c("S3.4 MCD sigma=10", "0.089", g("o_mcd_km", sep=10.0)); c("S3.4 MCD sigma=10", "0.095", g("o_mcd_hc", sep=10.0))
c("S3.4 MVD sigma=0.1", "0.365", g("o_mvd_km", sep=0.1)); c("S3.4 MVD sigma=0.1", "0.618", g("o_mvd_hc", sep=0.1))
c("S3.4 MVD sigma=10", "0.109", g("o_mvd_km", sep=10.0)); c("S3.4 MVD sigma=10", "0.132", g("o_mvd_hc", sep=10.0))
c("S3.4 observed lower for k-means: MCD", "133", T["obs_mcd"]["neg"], "int"); c("S3.4 ... MVD", "143", T["obs_mvd"]["neg"], "int", at="for MCD, in")
c("S3.4 ... Delta G", "138", T["obs_dgini"]["neg"], "int", at="for MVD and in")
c("S3.4 obs. k-means vs Ward p (max of 3)", "1e-20", max(T[f"obs_{m}"]["p"] for m in ("mcd", "mvd", "dgini")), "lt:1e-20", at="paired Wilcoxon")
for m, (fk, ok, fh, oh) in (("mcd", ("0.227", "0.306", "0.404", "0.457")), ("mvd", ("0.154", "0.224", "0.322", "0.392")),
                            ("dgini", ("0.022", "0.031", "0.052", "0.060"))):
    c(f"S3.4 floor/observed {m}", fk, g(f"fl_{m}_km"), at="for MVD, and" if m == "dgini" else None)
    c(f"S3.4 floor/observed {m}", ok, g(f"o_{m}_km"), at=f"${fk}$ of")
    c(f"S3.4 floor/observed {m}", fh, g(f"fl_{m}_hc"), at=f"${ok}$")
    c(f"S3.4 floor/observed {m}", oh, g(f"o_{m}_hc"), at=f"${fh}$ of")
DG = ("138", "0.031", "0.060", "0.022", "0.052")  # k-means vs Ward Delta G, repeated at the end of 3.4
c("S3.4 Delta G lower for k-means (again)", DG[0], T["obs_dgini"]["neg"], "int", at="Ward (in")
c("S3.4 Delta G observed (again)", DG[1], g("o_dgini_km"), at="scenarios;"); c("S3.4 Delta G observed (again, Ward)", DG[2], g("o_dgini_hc"), at=f"${DG[1]}$ versus")
c("S3.4 Delta G floor (again)", DG[3], g("fl_dgini_km"), at="ordering ("); c("S3.4 Delta G floor (again, Ward)", DG[4], g("fl_dgini_hc"), at=f"${DG[3]}$ versus")
for m, x in (("mcd", "124"), ("mvd", "134"), ("dgini", "129")): c(f"S3.4 floor lower for k-means: {m}", x, T[f"floor_{m}"]["neg"], "int")
for m, (xk, xh) in (("mcd", ("144", "139")), ("mvd", ("144", "140")), ("dgini", ("144", "125"))):
    c(f"S3.4 positive CART excess {m} k-means", xk, T[f"cart_{m}_km"]["pos"], "int", at={"mcd": "(MCD", "mvd": "Ward; MVD", "dgini": "; $\\Delta G$"}[m]); c(f"S3.4 positive CART excess {m} Ward", xh, T[f"cart_{m}_hc"]["pos"], "int", at={"mcd": "MCD", "mvd": "MVD", "dgini": "$\\Delta G$"}[m] + f" {xk} and")
c("S3.4 CART excess p (max of 6)", "1e-18", max(T[f"cart_{m}_{a}"]["p"] for m in ("mcd", "mvd", "dgini") for a in ("km", "hc")), "lt:1e-18", at="; $p <")
for m, (xk, xh, pv) in (("mcd", ("0.079", "0.053", "4.3e-6")), ("mvd", ("0.070", "0.069", "0.963")), ("dgini", ("0.009", "0.007", "0.044"))):
    c(f"S3.4 excess {m}", xk, g(f"ex_{m}_km"), at={"mcd": "larger for MCD (", "mvd": "similar for MVD (", "dgini": "larger for\n$\\Delta G$ ("}[m])
    c(f"S3.4 excess {m}", xh, g(f"ex_{m}_hc"), at=f"${xk}$ versus"); c(f"S3.4 excess {m} p", pv, T[f"exdiff_{m}"]["p"], "p")
    if m != "dgini":  # repeated where the excess is split into trees and extra resampling
        c(f"S3.4 excess {m} (tree split)", xk, g(f"ex_{m}_km"), at="of"); c(f"S3.4 excess {m} (tree split, Ward)", xh, g(f"ex_{m}_hc"), at="of")
c("S3.4 MCDsd sigma=0.1", "0.608", g("o_mcd_sd_km", sep=0.1), at="falls with separation ($k$-means"); c("S3.4 MCDsd sigma=10", "0.197", g("o_mcd_sd_km", sep=10.0))
c("S3.4 MCDsd sigma=0.1 (Ward)", "0.866", g("o_mcd_sd_hc", sep=0.1)); c("S3.4 MCDsd sigma=10 (Ward)", "0.211", g("o_mcd_sd_hc", sep=10.0))
c("S3.4 MCDsd excess 'about'", "0.11", g("ex_mcd_sd_km"), at="centroids by about"); c("S3.4 MCDsd excess 'about'", "0.08", g("ex_mcd_sd_hc"))
c("S3.4 RVD observed", "9.2", g("o_rvd_km"), "pct"); c("S3.4 RVD observed", "16.5", g("o_rvd_hc"), "pct")
c("S3.4 RVD floor (points)", "5.8", g("fl_rvd_km"), "pct", at="of which"); c("S3.4 RVD floor (points)", "13.3", g("fl_rvd_hc"), "pct")
c("S3.4 RVD excess 'about 3.3 points' (mean of both)", "3.3", (g("ex_rvd_km") + g("ex_rvd_hc")) / 2, "pct")
c("S3.4 RVD excess", "0.034", g("ex_rvd_km"), at="for both ("); c("S3.4 RVD excess", "0.032", g("ex_rvd_hc"), at="versus"); c("S3.4 RVD excess p", "0.627", T["exdiff_rvd"]["p"], "p")
XK, XH = ("0.021", "0.022", "0.042", "0.050"), ("0.013", "0.011", "0.050", "0.052")
for i, (sp, xk, xh) in enumerate(zip(SEPS, XK, XH)):
    c(f"S3.4 RVD excess sigma={sp:g}", xk, g("ex_rvd_km", sep=sp), at=seq(XK, i, "separation ($k$-means"))
    c(f"S3.4 RVD excess sigma={sp:g} (Ward)", xh, g("ex_rvd_hc", sep=sp), at=seq(XH, i, "$\\sigma$; Ward"))
for pp, m_ in ((2, "0.07"), (10, "0.40")): c(f"S3.4 MVD p={pp} (k-means)", m_, g("o_mvd_km", p=pp), "d2")
c("S3.4 MVD p=2 (Ward)", "0.15", g("o_mvd_hc", p=2)); c("S3.4 MVD p=10 (Ward)", "0.64", g("o_mvd_hc", p=10))
XK, XH, EK, EH = ("0.034", "0.041", "0.040"), ("0.073", "0.078", "0.064"), ("0.009", "0.011", "0.014"), ("0.005", "0.011", "0.015")
for i, pp in enumerate((2, 5, 10)):
    c(f"S3.4 MVD/p p={pp}", XK[i], g("o_mvd_pc_km", p=pp), at=seq(XK, i, "constant ($k$-means"))
    c(f"S3.4 MVD/p p={pp} (Ward)", XH[i], g("o_mvd_pc_hc", p=pp), at=seq(XH, i, "10$; Ward"))
    c(f"S3.4 MVD/p excess p={pp}", EK[i], g("ex_mvd_pc_km", p=pp), at=seq(EK, i, "with $p$ ($k$-means"))
    c(f"S3.4 MVD/p excess p={pp} (Ward)", EH[i], g("ex_mvd_pc_hc", p=pp), at=seq(EH, i, f"${EK[-1]}$; Ward"))
c("S3.4 dG Normal/Gamma k-means", "0.028", g("o_dgini_km", distribution="normal"), at="S3b; $\\Delta G$ $"); c("S3.4 dG Normal/Gamma k-means", "0.034", g("o_dgini_km", distribution="gamma"), at="$0.028$ versus")
c("S3.4 dG Normal/Gamma Ward", "0.055", g("o_dgini_hc", distribution="normal"), at="for $k$-means,")
c("S3.4 dG Normal/Gamma Ward", "0.064", g("o_dgini_hc", distribution="gamma"), at="versus")
# 3.5 distribution
for dist, xk, xh, ok, oh in (("normal", "88.1", "86.3", "90.0", "90.0"), ("gamma", "75.1", "73.9", "78.9", "82.2")):
    c(f"S3.5 RR sigma=6 {dist}", xk, g("rr_km_full", sep=6.0, distribution=dist), "pct"); c(f"S3.5 RR sigma=6 {dist} (Ward)", xh, g("rr_hc_full", sep=6.0, distribution=dist), "pct")
    c(f"S3.5 orig. recovery sigma=6 {dist}", ok, g("or_km_full", sep=6.0, distribution=dist), "pct", at={"normal": "recovered in"}.get(dist)); c(f"S3.5 orig. recovery sigma=6 {dist} (Ward)", oh, g("or_hc_full", sep=6.0, distribution=dist), "pct", at={"normal": "$k$-means; Ward"}.get(dist))
for sp, nk, gk, nh, gh in ((0.1, "0.669", "0.720", "0.786", "0.549"), (2.0, "0.868", "0.677", "0.839", "0.592"),
                           (6.0, "0.973", "0.885", "0.957", "0.824"), (10.0, "0.980", "0.977", "0.980", "0.967")):
    c(f"S3.5 AG Normal sigma={sp:g}", nk, g("ag_km_full", sep=sp, distribution="normal"), at={10.0: "$0.967$; $k$-means"}.get(sp)); c(f"S3.5 AG Gamma sigma={sp:g}", gk, g("ag_km_full", sep=sp, distribution="gamma"))
    c(f"S3.5 AG Normal sigma={sp:g} (Ward)", nh, g("ag_hc_full", sep=sp, distribution="normal"), at={0.1: "agreement is", 10.0: "for Ward ("}.get(sp)); c(f"S3.5 AG Gamma sigma={sp:g} (Ward)", gh, g("ag_hc_full", sep=sp, distribution="gamma"))
    c(f"S3.6 AG Gamma sigma={sp:g}", gk, g("ag_km_full", sep=sp, distribution="gamma"))  # repeated in S3.6
    c(f"S3.6 AG Gamma sigma={sp:g} (Ward)", gh, g("ag_hc_full", sep=sp, distribution="gamma"), at=f"${gk}$ versus")
c("S3.6 AG Normal sigma=0.1 (Ward)", "0.786", g("ag_hc_full", sep=0.1, distribution="normal"), at="numerically higher (")
c("S3.6 AG Normal sigma=0.1", "0.669", g("ag_km_full", sep=0.1, distribution="normal"), at="versus")
c("S3.5 Ward AG0 sigma=0.1 Gamma", "0.548", g("ag0_hc", sep=0.1, distribution="gamma"), at="$\\mathrm{AG}_0$ is")
c("S3.5 Ward AG0 sigma=0.1 Gamma (again)", "0.548", g("ag0_hc", sep=0.1, distribution="gamma"), at="versus"); c("S3.5 Ward AG0 sigma=0.1 Normal", "0.816", g("ag0_hc", sep=0.1, distribution="normal"))
gx = [g("ex_hc", sep=sp, distribution="gamma") for sp in SEPS]
c("S3.5 Ward Gamma excess, min", "-0.055", min(gx)); c("S3.5 Ward Gamma excess, max", "0.001", max(gx))
c("S3.5 k-means AG0 Gamma sigma=0.1", "0.786", g("ag0_km", sep=0.1, distribution="gamma"), at="much higher than for Ward ("); c("S3.5 k-means AG0 Gamma sigma=2", "0.757", g("ag0_km", sep=2.0, distribution="gamma"))
c("S3.5 Ward AG0 Gamma sigma=2", "0.629", g("ag0_hc", sep=2.0, distribution="gamma"), at="versus")
c("S3.5 k-means Gamma excess sigma=0.1", "-0.066", g("ex_km", sep=0.1, distribution="gamma")); c("S3.5 k-means Gamma excess sigma=2", "-0.080", g("ex_km", sep=2.0, distribution="gamma"))
c("S3.5 Normal excess", "-0.033", g("ex_km", distribution="normal")); c("S3.5 Normal excess (Ward)", "-0.017", g("ex_hc", distribution="normal"))
# 3.6 algorithms
c("S3.6 AG overall", "0.844", g("ag_km_full")); c("S3.6 AG overall", "0.811", g("ag_hc_full"), at="$0.844$ versus")
c("S3.6 AG0 overall", "0.887", g("ag0_km")); c("S3.6 AG0 overall", "0.833", g("ag0_hc"))
c("S3.6 RR overall", "0.575", g("rr_km_full")); c("S3.6 RR overall", "0.579", g("rr_hc_full"))
c("S3.6 RR W", "3339.5", T["RR"]["W"], "W"); c("S3.6 RR p", "0.761", T["RR"]["p"], "p", at="$p =")
c("S3.6 same outcome (RR)", "91.8", same_rr, "pct")
c("S3.6 AG higher/lower/ties", "90", T["AG"]["pos"], "int"); c("S3.6 AG lower", "28", T["AG"]["neg"], "int"); c("S3.6 AG ties", "26", T["AG"]["tie"], "int")
c("S3.6 AG W", "1802.5", T["AG"]["W"], "W"); c("S3.6 AG p", "4.5e-6", T["AG"]["p"], "p")
c("S3.6 Gamma AG", "0.815", g("ag_km_full", distribution="gamma"), at="Gamma data ("); c("S3.6 Gamma AG", "0.733", g("ag_hc_full", distribution="gamma"))
c("S3.6 Gamma higher in", "58", T["AG_gamma"]["pos"], "int"); c("S3.6 Gamma p", "1.0e-7", T["AG_gamma"]["p"], "p")
for sp, pv in ((0.1, "0.002"), (6.0, "0.001"), (10.0, "0.019"), (2.0, "0.0025")): c(f"S3.6 Gamma sigma={sp:g} p", pv, T[f"AG_gamma_{sp}"]["p"], "p", at=", $p =")
c("S3.6 Normal AG", "0.872", g("ag_km_full", distribution="normal")); c("S3.6 Normal AG", "0.890", g("ag_hc_full", distribution="normal"))
c("S3.6 Normal p", "0.403", T["AG_normal"]["p"], "p"); c("S3.6 Normal sigma=0.1 p", "0.136", T["AG_normal_0.1"]["p"], "p")
c("S3.6 null W", "996.5", T["null"]["W"], "W"); c("S3.6 null p", "8.6e-6", T["null"]["p"], "p")
c("S3.6 Gamma AG0", "0.869", g("ag0_km", distribution="gamma")); c("S3.6 Gamma AG0", "0.758", g("ag0_hc", distribution="gamma"), at="against"); c("S3.6 Gamma null p", "7.2e-8", T["null_gamma"]["p"], "p")
c("S3.6 Normal AG0", "0.905", g("ag0_km", distribution="normal")); c("S3.6 Normal AG0", "0.907", g("ag0_hc", distribution="normal")); c("S3.6 Normal null p", "0.781", T["null_normal"]["p"], "p")
c("S3.6 difference in excess", "-0.022", g("ex_km") - g("ex_hc")); c("S3.6 excess W", "2530.5", T["ex"]["W"], "W"); c("S3.6 excess p", "0.008", T["ex"]["p"], "p")
c("S3.6 Gamma difference in excess", "-0.028", g("ex_km", distribution="gamma") - g("ex_hc", distribution="gamma")); c("S3.6 Gamma excess p", "0.024", T["ex_gamma"]["p"], "p")
c("S3.6 Gamma diff. in excess sigma=0.1", "-0.067", g("ex_km", sep=0.1, distribution="gamma") - g("ex_hc", sep=0.1, distribution="gamma"))
c("S3.6 Gamma diff. in excess sigma=2", "-0.042", g("ex_km", sep=2.0, distribution="gamma") - g("ex_hc", sep=2.0, distribution="gamma"))
c("S3.6 Normal excess p", "0.163", T["ex_normal"]["p"], "p")
c("S3.6 Normal difference in excess", "-0.016", g("ex_km", distribution="normal") - g("ex_hc", distribution="normal"), at="Normal data (")
c("S3.5 Gamma excess", "-0.054", g("ex_km", distribution="gamma"), at="larger on Gamma data ("); c("S3.5 Gamma excess (Ward)", "-0.025", g("ex_hc", distribution="gamma"), at="both families (")
c("S5 Discussion Normal excess", "0.033", -g("ex_km", distribution="normal"), at="both families, by"); c("S5 Discussion Normal excess (Ward)", "0.017", -g("ex_hc", distribution="normal"), at="$0.033$ and")
GMAX = max(T[f"AG_gamma_{sp}"]["p"] for sp in SEPS)  # k-means above Ward on Gamma data at each separation
assert all(g("ag_km_full", sep=sp, distribution="gamma") > g("ag_hc_full", sep=sp, distribution="gamma") for sp in SEPS)
c("S3.6 Gamma significant at every separation", "0.05", GMAX, "lt:0.05", words="significant at every separation")
c("S5 Discussion Gamma at every separation", "0.05", GMAX, "lt:0.05", words="at every separation, and not on")
c("Supp n50 main-design Ward Gamma AG sigma=2", "0.592", g("ag_hc_full", sep=2.0, distribution="gamma"), at="at $\\sigma = 2$,")
c("Supp n50 main-design Normal excess p", "0.163", T["ex_normal"]["p"], "p", at="Normal data ($p =")
c("Supp n50 main-design Normal sigma=6 p", "0.028", T["AG_normal_6.0"]["p"], "p", at="differs at $n = 5$ ($p =")
c("Supp n50 main-design Delta G excess p", "0.044", T["exdiff_dgini"]["p"], "p", at="both sizes ($p ="); c("Supp n50 main-design RVD excess p", "0.627", T["exdiff_rvd"]["p"], "p", at="RVD excess ($p =")
c("Supp n50 main-design excess p", "0.008", T["ex"]["p"], "p"); c("Cover letter main-design excess p", "0.008", T["ex"]["p"], "p")
sil = {a: [g(f"sil_syn_{a}", sep=sp) - g(f"sil_real_{a}", sep=sp) for sp in SEPS] for a in ("km", "hc")}
c("S3.6 silhouette max |diff| (Ward, sigma=0.1)", "0.0137", max(abs(x) for v in sil.values() for x in v))
c("S3.6 silhouette max at Ward sigma=0.1", "0.0137", abs(sil["hc"][0]))
c("S3.6 silhouette k-means real/syn", "0.396", g("sil_real_km"), at="($k$-means"); c("S3.6 silhouette k-means real/syn", "0.397", g("sil_syn_km"), at="$0.396$ versus")
c("S3.6 silhouette Ward real/syn", "0.376", g("sil_real_hc")); c("S3.6 silhouette Ward real/syn", "0.377", g("sil_syn_hc"))
# Discussion (Section 5) -- repeats; listed so that every occurrence is covered
prev = None
for x, col, f, at in (("0.694", "ag_km_full", dict(sep=0.1), "rises from"), ("0.667", "ag_hc_full", dict(sep=0.1), "($k$-means) and"),
                      ("0.978", "ag_km_full", dict(sep=10.0), "overlap to"), ("0.973", "ag_hc_full", dict(sep=10.0), "PREV and"),
                      ("0.247", "rr_km_full", dict(sep=0.1), "count rises from"), ("0.280", "rr_hc_full", dict(sep=0.1), "PREV and"),
                      ("0.941", "rr_km_full", dict(sep=10.0), "PREV to"), ("0.940", "rr_hc_full", dict(sep=10.0), "PREV and"),
                      ("0.799", "rr_km_full", dict(k=2), "planted count ("), ("0.479", "rr_km_full", dict(k=3), "against"),
                      ("0.446", "rr_km_full", dict(k=4), "PREV and")):
    c("S5 Discussion first finding", x, g(col, **f), at=at.replace("PREV", f"${prev}$")); prev = x
prev = None
for x, col, f, at in (("0.844", "ag_km_full", {}, "Ward's linkage ("), ("0.811", "ag_hc_full", {}, "PREV versus"),
                      ("0.815", "ag_km_full", dict(distribution="gamma"), "Gamma data ("), ("0.733", "ag_hc_full", dict(distribution="gamma"), "PREV versus"),
                      ("0.872", "ag_km_full", dict(distribution="normal"), "Normal data ("), ("0.890", "ag_hc_full", dict(distribution="normal"), "PREV versus"),
                      ("0.887", "ag0_km", {}, "$\\mathrm{AG}_0$"), ("0.833", "ag0_hc", {}, "PREV versus")):
    c("S5 Discussion second finding", x, g(col, **f), at=at.replace("PREV", f"${prev}$")); prev = x
c("S5 Discussion second finding: lost beyond resampling", "0.043", -g("ex_km")); c("S5 Discussion second finding: lost beyond resampling", "0.021", -g("ex_hc"))
c("S5 Discussion third finding: relative dispersion excess (mean of both)", "3.3", (g("ex_rvd_km") + g("ex_rvd_hc")) / 2, "pct")
for x, v, k, at in (("0.694", g("ag_km_full", sep=0.1), "d", None), ("0.978", g("ag_km_full", sep=10.0), "d", None),
                    ("0.043", -g("ex_km"), "d", None), ("0.021", -g("ex_hc"), "d", None),
                    ("0.844", g("ag_km_full"), "d", None), ("0.811", g("ag_hc_full"), "d", "0.844 versus"), ("4.5e-6", T["AG"]["p"], "p", None),
                    ("0.815", g("ag_km_full", distribution="gamma"), "d", "Gamma data ("), ("0.733", g("ag_hc_full", distribution="gamma"), "d", None),
                    ("0.872", g("ag_km_full", distribution="normal"), "d", None), ("0.890", g("ag_hc_full", distribution="normal"), "d", None),
                    ("0.887", g("ag0_km"), "d", None), ("0.833", g("ag0_hc"), "d", None),
                    ("0.575", g("rr_km_full"), "d", None), ("0.579", g("rr_hc_full"), "d", None), ("3.3", (g("ex_rvd_km") + g("ex_rvd_hc")) / 2, "pct", "by about")):
    c("Cover letter findings", x, v, k, at=at)
for w, at in (("S3.2", "tab:factors}, $"), ("S5 Discussion", "overlap, $")):
    c(f"{w} collapse cells, share of the design (k-means)", "13", COL[("full", "km")]["evals"], "pct0", at=at)
    c(f"{w} collapse cells, share of the design (Ward)", "17", COL[("full", "hc")]["evals"], "pct0", at="$13$--$")
# Supplementary prose
c("Supp S2 exact agreement sigma=0.1/10 (k-means)", "69.4", CT["km"][0.1][1] / 100, "pct"); c("Supp S2", "97.8", CT["km"][10.0][1] / 100, "pct")
c("Supp S2 exact agreement sigma=0.1/10 (Ward)", "66.7", CT["hc"][0.1][1] / 100, "pct"); c("Supp S2", "97.3", CT["hc"][10.0][1] / 100, "pct")
c("Supp S2 lower estimate sigma=0.1 (k-means)", "13.6", CT["km"][0.1][2] / 100, "pct"); c("Supp S2 higher estimate", "17.0", CT["km"][0.1][3] / 100, "pct")
c("Supp S2 cell khatR>=5, khatS=2", "6.8", CT["km"][0.1][0].loc[5, 2] / 100, "pct")
for sp, xk, xh in ((0.1, "75.2", "69.7"), (2.0, "80.6", "73.8")):
    c(f"Supp Table S1 caption capped AG sigma={sp:g}", xk, g("ag_km_capped", sep=sp), "pct"); c(f"Supp Table S1 caption capped AG sigma={sp:g} (Ward)", xh, g("ag_hc_capped", sep=sp), "pct")
c("Supp Table S1 caption: capped vs fixed at sigma>=6 (pp)", "0.1", 100 * max(abs(g(f"ag_{a}_capped", sep=sp) - g(f"ag_{a}_full", sep=sp)) for a in ("km", "hc") for sp in (6.0, 10.0)), "le:0.1", at="differ by at most")
c("Supp Table S1 caption n per level", "180,000", CT["km"][0.1][4], "int")
c("Supp S3 capped Gamma AG", "0.833", g("ag_km_capped", distribution="gamma")); c("Supp S3 capped Gamma AG", "0.752", g("ag_hc_capped", distribution="gamma"))
c("Supp S3 capped Normal AG", "0.900", g("ag_km_capped", distribution="normal")); c("Supp S3 capped Normal AG", "0.898", g("ag_hc_capped", distribution="normal"))
c("Supp S3 capped AG0", "0.905", g("fl_ag0_capped_km")); c("Supp S3 capped AG0", "0.844", g("fl_ag0_capped_hc"))
c("Supp S3 capped difference in excess", "-0.019", g("exc_km") - g("exc_hc")); c("Supp S3 capped excess p", "0.004", T["exc"]["p"], "p")
c("Supp S3 'indistinguishable' = Table S2 capped RR p", "0.843", T["RRc"]["p"], "p", words="remain indistinguishable")
c("Supp S8 m=100 vs m=1000 max |diff|", "0.0043", M100, "ub")
c("Supp S8 thread benchmark workers", "18", BENCH["workers"], "int", at="reference machine,")
c("Supp S8 thread benchmark pinned (s)", "1.4", BENCH["pinned_s"], "d1", at="complete in")
c("Supp S8 thread benchmark unpinned (s)", "44.2", BENCH["unpinned_s"], "d1", at="pinned and")
c("Supp S8 thread benchmark ratio", "31.0", BENCH["unpinned_s"] / BENCH["pinned_s"], "d1", at="a factor of")
c("Supp Fig S2 units", "720", SCAL["units"], "int", at="reference")
c("Supp Fig S2 speed-up 8 workers", "6.7", SP[8], "d1"); c("Supp Fig S2 efficiency 8", "84", SP[8] / 8, "pct0")
c("Supp Fig S2 efficiency 18", "39", SP[18] / 18, "pct0", at="falls to $7.0\\times$ (")
c("Supp Fig S2 efficiency 24", "20", SP[24] / 24, "pct0", at="$4.9\\times$ (")
c("Supp Fig S2 speed-up 12", "8.4", SP[12], "d1", at="core count ("); c("Supp Fig S2 efficiency 12", "70", SP[12] / 12, "pct0", at="$8.4\\times$,")
c("Supp Fig S2 speed-up 18", "7.0", SP[18], "d1", at="throughput falls to"); c("Supp Fig S2 speed-up 24", "4.9", SP[24], "d1", at="($39\\%$) at $18$ workers and")
c("Supp S8 efficiency 12", "70", SP[12] / 12, "pct0", at="speed-up,"); c("Supp S8 speed-up 24", "4.9", SP[24], "d1", at="$7.0\\times$ at $18$ workers and")
c("Supp S8 speed-up 18", "7.0", SP[18], "d1", at="efficiency) and falls to"); c("Supp S8 speed-up 12", "8.4", SP[12], "d1", at="physical cores (")

# ---------------------------------------------------------------- summary files
# Transferred ARI, the split into trees and extra resampling, and the n = 50 replication.
# These read the summary JSON files that analyze/ writes, so they tie the prose to the
# stored results but are not independent of the code that computed them.
ARI = json.loads((R / "ari_summary.json").read_text())
ASP = json.loads((R / "arm_split.json").read_text())
N50 = json.loads((R / "n50_m100" / "bootstrap_summary.json").read_text())
N50F = json.loads((R / "n50_m100" / "fullrange_summary.json").read_text())
AO, AW = ARI["overall"], ARI["wilcoxon_144_scenario_means"]["all"]
N50W = N50["item1_count_null"]["full"]["wilcoxon_144_scenario_means"]
N50G = N50["item2_geometric_floor"]["wilcoxon_144_scenario_means"]["dgini"]
N50R = N50["item3_scale_free"]["wilcoxon_144_scenario_means"]["rvd"]
N50M = N50["item2_geometric_floor"]["wilcoxon_144_scenario_means"]["mvd"]
tree = lambda m, a: ASP[f"{m}_{a}"]["tree"]; ext = lambda m, a: ASP[f"{m}_{a}"]["resampling"]
cell = lambda m, a, key, grp="by_sep": ASP[f"{m}_{a}"][grp][key]  # B (floor), NP (non-proper), P (proper)
# Section 2: self-transfer ARI
c("S2 self-transfer ARI k-means", "1.000", AO["ceiling_km"], at="It averages")
c("S2 self-transfer ARI Ward", "0.798", AO["ceiling_hc"])
# Section 3.3: non-proper agreement against the null
c("S3.3 non-proper AG k-means", "0.883", ASP["ag_km"]["nonproper"], at="synthesis agreement is")
c("S3.3 non-proper AG Ward", "0.834", ASP["ag_hc"]["nonproper"], at="synthesis agreement is $0.883$ and")
c("S3.3 trees AG k-means", "-0.004", tree("ag", "km")["mean_diff"]); c("S3.3 trees AG k-means p", "0.037", tree("ag", "km")["p"], "p", at="($-0.004$, $p =")
c("S3.3 trees AG Ward p", "0.40", tree("ag", "hc")["p"], "p", at="for Ward ($p =")
# Section 3.4: transferred ARI and the split of the geometric excess
for w in ("S3.4 ARI", "Supp S10 ARI"):
    c(f"{w} k-means", "0.825", AO["ari_km"]); c(f"{w} Ward", "0.665", AO["ari_hc"])
    c(f"{w} null k-means", "0.859", AO["ari0_km"]); c(f"{w} null Ward", "0.673", AO["ari0_hc"])
    c(f"{w} excess k-means", "0.035", -AO["ex_km"], at="null ($0.859$ and $0.673$) by"); c(f"{w} excess Ward", "0.009", -AO["ex_hc"], at="by $0.035$ and")
    c(f"{w} excess k-means p", "1.1e-24", AW["excess_km_vs_0"]["p"], "p"); c(f"{w} excess Ward p", "1.6e-15", AW["excess_hc_vs_0"]["p"], "p")
    c(f"{w} k-means vs Ward p", "2.7e-18", AW["excess_km_vs_hc"]["p"], "p")
    c(f"{w} self-transfer Ward", "0.798", AO["ceiling_hc"], at="only")
c("Supp S10 ARI self-transfer k-means", "1.000", AO["ceiling_km"], at="it averages"); c("Supp S10 ARI self-transfer Ward (first)", "0.798", AO["ceiling_hc"], at="nearest-centroid one, and")
c("Supp S10 ARI self-transfer k-means (caption)", "1.000", AO["ceiling_km"], at="for $k$-means it is")
for m, a, x in (("mcd", "km", "0.020"), ("mcd", "hc", "0.018"), ("mvd", "km", "0.027"), ("mvd", "hc", "0.036")):
    c(f"S3.4 split trees {m} {a}", x, tree(m, a)["mean_diff"], at={"km": "contribute", "hc": f"for $k$-means and"}[a] if m == "mcd" else {"km": "Ward,", "hc": "and"}[a])
c("S3.4 split trees ARI k-means", "0.010", -tree("ari", "km")["mean_diff"], at="for MVD, and"); c("S3.4 split total ARI k-means", "0.035", -ASP["ari_km"]["total"]["mean_diff"], at="for MVD, and $0.010$ of")
c("S3.4 split trees ARI Ward", "0.006", -tree("ari", "hc")["mean_diff"], at="of $0.035$ and"); c("S3.4 split total ARI Ward", "0.009", -ASP["ari_hc"]["total"]["mean_diff"], at="and $0.006$ of")
c("S3.4 split MCD trees positive k-means", "115", tree("mcd", "km")["n_pos"], "int", at="MCD increases in"); c("S3.4 split MCD trees positive Ward", "115", tree("mcd", "hc")["n_pos"], "int", at="increases in 115 and")
c("S3.4 split MCD trees p (max of 2)", "1e-10", max(tree("mcd", a)["p"] for a in ("km", "hc")), "lt:1e-10", at="scenarios, $p <")
c("S3.4 split resampling MCD k-means", "0.059", ext("mcd", "km")["mean_diff"]); c("S3.4 split resampling MCD Ward", "0.034", ext("mcd", "hc")["mean_diff"], at="($0.059$ versus")
c("S3.4 split resampling MCD p", "1.4e-13", ASP["_km_vs_hc"]["mcd"]["resampling"]["p"], "p")
c("S3.4 split trees MCD k-means (again)", "0.020", tree("mcd", "km")["mean_diff"], at="not significant ("); c("S3.4 split trees MCD Ward (again)", "0.018", tree("mcd", "hc")["mean_diff"], at="not significant ($0.020$ versus")
c("S3.4 split trees MCD p", "0.59", ASP["_km_vs_hc"]["mcd"]["tree"]["p"], "p")
c("S3.4 split RVD trees sigma=0.1", "0.002", cell("rvd", "km", "0.1")["NP"] - cell("rvd", "km", "0.1")["B"], at="rises from")
c("S3.4 split RVD trees sigma=10", "0.029", cell("rvd", "km", "10")["NP"] - cell("rvd", "km", "10")["B"], at="to")
for sp in ("0.1", "2", "6", "10"):
    c(f"S3.4 split RVD resampling sigma={sp}", "0.02", cell("rvd", "km", sp)["P"] - cell("rvd", "km", sp)["NP"], at="stays near")
# Section 3.5: Gamma loss of k-means split
for sp, xr, xt in (("0.1", "-0.062", "-0.004"), ("2", "-0.077", "-0.003")):
    v = cell("ag", "km", f"{sp},gamma", "by_sep_x_distribution")
    c(f"S3.5 split AG Gamma sigma={sp} resampling", xr, v["P"] - v["NP"]); c(f"S3.5 split AG Gamma sigma={sp} trees", xt, v["NP"] - v["B"], at={"0.1": "rather than the trees (", "2": "trees ($-0.004$ and"}[sp])
for dist, xr, xt in (("normal", "-0.030", "-0.003"), ("gamma", "-0.049", "-0.005")):
    v = cell("ag", "km", dist, "by_distribution")
    c(f"S3.5 split AG {dist} resampling", xr, v["P"] - v["NP"]); c(f"S3.5 split AG {dist} trees", xt, v["NP"] - v["B"], at={"normal": "further loss on both (", "gamma": "on both ($-0.003$ and"}[dist])
# n = 50 replication (main text, supplement, cover letter)
c("S3.6 n50 excess difference", "-0.021", N50W["all"]["excess_km_vs_excess_hc"]["mean_diff"]); c("S3.6 n50 excess difference p", "3.9e-5", N50W["all"]["excess_km_vs_excess_hc"]["p"], "p")
c("S3.6 n50 Normal excess difference p", "0.007", N50W["normal"]["excess_km_vs_excess_hc"]["p"], "p", at="Normal data as well ($p =")
c("S3.4 n50 Delta G excess p", "0.002", N50G["excess_km_vs_excess_hc"]["p"], "p", at="0.044$, and $p ="); c("S3.4 n50 RVD excess p", "0.024", N50R["excess_km_vs_excess_hc"]["p"], "p", at="but $p =")
c("Supp n50 excess difference p", "3.9e-5", N50W["all"]["excess_km_vs_excess_hc"]["p"], "p")
c("Supp n50 Gamma excess difference", "-0.026", N50W["gamma"]["excess_km_vs_excess_hc"]["mean_diff"]); c("Supp n50 Gamma excess difference p", "0.001", N50W["gamma"]["excess_km_vs_excess_hc"]["p"], "p")
c("Supp n50 Normal excess difference", "-0.015", N50W["normal"]["excess_km_vs_excess_hc"]["mean_diff"]); c("Supp n50 Normal excess difference p", "0.007", N50W["normal"]["excess_km_vs_excess_hc"]["p"], "p", at="$-0.015$, $p =")
c("Supp n50 Normal sigma=6 AG p", "0.070", N50W["sep=6,normal"]["AG_km_vs_AG_hc"]["p"], "p", at="not at $n = 50$ ($p =")
c("Supp n50 Delta G excess p", "0.002", N50G["excess_km_vs_excess_hc"]["p"], "p"); c("Supp n50 RVD excess p", "0.024", N50R["excess_km_vs_excess_hc"]["p"], "p", at="0.627$ and")
c("Supp n50 Delta G excess k-means", "0.0089", N50G["excess_km_vs_0"]["mean_diff"]); c("Supp n50 Delta G excess Ward", "0.0071", N50G["excess_hc_vs_0"]["mean_diff"])
c("Supp n50 Normal AG p", "0.140", N50W["normal"]["AG_km_vs_AG_hc"]["p"], "p", at="between the methods ($p =")
c("Supp n50 Ward Gamma sigma=2 AG", "0.536", N50F["full"]["by_distribution_x_sep"]["distribution=gamma,sep=2"]["ag_hc"])
c("Cover letter n50 excess difference p", "3.9e-5", N50W["all"]["excess_km_vs_excess_hc"]["p"], "p")

RSH = {m: [ASP[f"{m}_{a}"]["shares"]["resampling_of_excess"] for a in ("km", "hc")] for m in ("mcd", "mvd")}
NPOS = [tree(m, a)["n_pos"] for m in ("mcd", "mvd", "dgini", "rvd") for a in ("km", "hc")]  # the metrics of Table S13
for w in ("S5 Discussion", "S6 Conclusions", "Cover letter"):
    c(f"{w} resampling share of MCD excess, min", "65", min(RSH["mcd"]), "pct0", at="accounts for"); c(f"{w} resampling share of MCD excess, max", "74", max(RSH["mcd"]), "pct0")
    c(f"{w} resampling share of MVD excess, min", "48", min(RSH["mvd"]), "pct0", at={"S5 Discussion": "excess and"}.get(w, "(MCD) and")); c(f"{w} resampling share of MVD excess, max", "62", max(RSH["mvd"]), "pct0")
c("S5 Discussion trees positive, min", "90", min(NPOS), "int", at="positive in"); c("S5 Discussion trees positive, max", "115", max(NPOS), "int", at="to")
c("S5 Discussion trees AG k-means", "-0.004", tree("ag", "km")["mean_diff"], at="for $k$-means ($")
c("S4 simulation ARI excess k-means", "0.035", -AO["ex_km"], at="whole simulation ($"); c("S4 simulation ARI excess Ward", "0.009", -AO["ex_hc"], at="$0.035$ and $")
c("S3.4 n50 MVD excess p", "0.028", N50M["excess_km_vs_excess_hc"]["p"], "p", at="0.963$, but $p =")
c("Supp n50 main-design MVD excess p", "0.963", T["exdiff_mvd"]["p"], "p", at="MVD excess ($p ="); c("Supp n50 MVD excess p", "0.028", N50M["excess_km_vs_excess_hc"]["p"], "p", at="0.963$ and")

# ---------------------------------------------------------------- case study (Section 4)
# From the per-draw rows (results/case_study/diabetes_draws*.csv) and the original data;
# values of the original partitions that need the transfer of analyze/ come from its summary.
CS = R / "case_study"
ORD = ["glucose-insulin-sspg", "glucose-sspg-insulin", "insulin-glucose-sspg",
       "insulin-sspg-glucose", "sspg-glucose-insulin", "sspg-insulin-glucose"]  # Table S11 rows
CMET = ["ag", "ari", "mcd", "mvd", "dgini", "rvd", "ari_clin"]


def case(tag="", order=ORD[0]):
    """PRE: tag "" (proper) or "_nonproper"; order one of ORD. POST: {(algo, metric): (syn, boot,
    standard error of the excess)} and the rows; means over m = 1000 draws and B = 1000 resamples."""
    x = pd.read_csv(CS / (f"diabetes_draws{tag}.csv" if order == ORD[0] else f"diabetes_draws{tag}_{order}.csv"))
    assert len(x) == 4000 and set(x.kind) == {"syn", "boot"}
    out = {}
    for (a, m) in itertools.product(("km", "hc"), CMET):
        sy, bo = (x[(x.algo == a) & (x.kind == k_)][m] for k_ in ("syn", "boot"))
        out[(a, m)] = (sy.mean(), bo.mean(), float(np.hypot(sy.sem(), bo.sem())))
    return out, x


CP, CX = case(); CN, _ = case("_nonproper")
CO = {o: case(order=o)[0] for o in ORD}; CON = {o: case("_nonproper", o)[0] for o in ORD}
cex = lambda D, a, m: D[(a, m)][0] - D[(a, m)][1]
GEO = ("mcd", "mvd", "dgini", "rvd")
CSUM = json.loads((CS / "diabetes_summary.json").read_text())["algos"]  # summary file: original-side values


def mcnemar(kind):
    """Exact McNemar test of AG, k-means against Ward, paired by draw (or resample)."""
    w = CX[CX.kind == kind].pivot(index="draw", columns="algo", values="ag")
    k_, h_ = int(((w.km == 1) & (w.hc == 0)).sum()), int(((w.km == 0) & (w.hc == 1)).sum())
    return k_, h_, stats.binomtest(k_, k_ + h_, 0.5).pvalue


orig = pd.read_csv(CS / "diabetes_original.csv"); OX = orig[["glucose", "insulin", "sspg"]].to_numpy(float)
c("S4 skewness glucose", "1.8", stats.skew(OX[:, 0]), at="skewness $"); c("S4 skewness insulin", "1.8", stats.skew(OX[:, 1]), at="$1.8$, $")
c("S4 skewness SSPG", "0.7", stats.skew(OX[:, 2])); c("S4 r glucose SSPG", "0.77", np.corrcoef(OX[:, 0], OX[:, 2])[0, 1])
for a, x1, x2, at in (("km", "0.571", "0.547", "width $"), ("hc", "0.567", "0.544", "k$-means, $")):
    sil = CSUM[a]["sil_scan_original"]
    c(f"S4 original silhouette k=2 ({A[a]}) [summary file]", x1, sil["2"], at=at); c(f"S4 original silhouette k=3 ({A[a]}) [summary file]", x2, sil["3"], at=f"{x1}$ versus $")
c("S4 AG k-means (%)", "62.9", CP[("km", "ag")][0], "pct"); c("S4 AG Ward (%)", "63.2", CP[("hc", "ag")][0], "pct")
MS, MB = mcnemar("syn"), mcnemar("boot")
c("S4 McNemar synthetic, k-means only", "58", MS[0], "int"); c("S4 McNemar synthetic, Ward only", "61", MS[1], "int"); c("S4 McNemar synthetic p", "0.85", MS[2], "p")
c("S4 McNemar resamples, k-means only", "88", MB[0], "int"); c("S4 McNemar resamples, Ward only", "51", MB[1], "int"); c("S4 McNemar resamples p", "0.002", MB[2], "p", at="discordant, $p =")
for i, at in ((0, "AG}_0 = "), (1, "AG}_0$ $")):
    c(f"S4 AG0 k-means ({i + 1})", "0.692", CP[("km", "ag")][1], at=at); c(f"S4 AG0 Ward ({i + 1})", "0.655", CP[("hc", "ag")][1], at="0.692$ and $" if i == 0 else "0.692$ versus\n$")
c("S4 AG excess k-means", "-0.063", cex(CP, "km", "ag")); c("S4 AG excess Ward", "-0.023", cex(CP, "hc", "ag"))
c("S4 AG excess standard error", "0.021", CP[("km", "ag")][2], at="standard error $")
c("S4 Ward AG loss within about one SE", "1", abs(cex(CP, "hc", "ag")) / CP[("hc", "ag")][2], "lt:1.5", words="within about one standard error")
OAG = {a: [cex(CO[o], a, "ag") for o in ORD] for a in ("km", "hc")}
c("S4 orders AG excess k-means, min", "-0.141", min(OAG["km"])); c("S4 orders AG excess k-means, max", "-0.042", max(OAG["km"]))
c("S4 orders AG excess Ward, min", "-0.154", min(OAG["hc"])); c("S4 orders AG excess Ward, max", "-0.013", max(OAG["hc"]))
GL = [i for i, o in enumerate(ORD) if o.endswith("glucose")]
glast = max(min(OAG[a][i] for i in GL) - min(v for i, v in enumerate(OAG[a]) if i not in GL) for a in ("km", "hc"))
c("S4 AG loss largest with glucose last", "0", glast, "le:0", words="is largest when glucose area")
c("Supp S11 AG loss largest with glucose last", "0", glast, "le:0", words="falls furthest below its null when glucose area")
c("S4 1 - AG0 k-means", "0.308", 1 - CP[("km", "ag")][1]); c("S4 1 - AG0 Ward", "0.345", 1 - CP[("hc", "ag")][1])
c("S4 Ward self-transfer ARI [summary file]", "0.955", CSUM["hc"]["ari_ceiling"])
zgeo = min(cex(CP, a, m) / CP[(a, m)][2] for a in ("km", "hc") for m in GEO)
c("S4 geometric excess above 4 MC SE", "4", zgeo, "gt:4", words="by more than four Monte Carlo standard errors")
c("S4 ARI k-means", "0.856", CP[("km", "ari")][0]); c("S4 ARI Ward", "0.797", CP[("hc", "ari")][0])
c("S4 ARI below null k-means", "0.066", -cex(CP, "km", "ari")); c("S4 ARI below null Ward", "0.040", -cex(CP, "hc", "ari"))
c("S4 clinical ARI original k-means [summary file]", "0.504", CSUM["km"]["ari_clin_original"]); c("S4 clinical ARI original Ward [summary file]", "0.536", CSUM["hc"]["ari_clin_original"])
c("S4 clinical ARI synthetic k-means", "0.481", CP[("km", "ari_clin")][0]); c("S4 clinical ARI synthetic Ward", "0.471", CP[("hc", "ari_clin")][0])
c("S4 clinical ARI resamples k-means", "0.495", CP[("km", "ari_clin")][1]); c("S4 clinical ARI resamples Ward", "0.480", CP[("hc", "ari_clin")][1])
c("S4 non-proper MCD k-means", "0.232", CN[("km", "mcd")][0]); c("S4 non-proper MCD floor", "0.229", CN[("km", "mcd")][1])
c("S4 non-proper ARI k-means", "0.919", CN[("km", "ari")][0]); c("S4 non-proper ARI floor", "0.922", CN[("km", "ari")][1])
worse = max([cex(CN, a, m) / CN[(a, m)][2] for a in ("km", "hc") for m in GEO] + [-cex(CN, a, m) / CN[(a, m)][2] for a in ("km", "hc") for m in ("ag", "ari")])
c("S4 non-proper: no metric worse than its floor beyond 2 SE", "2", worse, "lt:2", words="no metric is worse than its bootstrap floor beyond Monte Carlo error")
c("S4 non-proper Ward dispersion below the floor", "0", max(cex(CN, "hc", m) for m in ("mvd", "rvd")), "lt:0", words="dispersion metrics are even below the floor")
c("S4 non-proper AG above the null", "0", min(cex(CN, a, "ag") for a in ("km", "hc")), "gt:0", words="rises above the bootstrap null for both methods")
NGL = [cex(CON[ORD[i]], a, "mcd") for i in GL for a in ("km", "hc")]
c("S4 non-proper MCD excess glucose last, min", "0.054", min(NGL), at="glucose area is synthesised last, the MCD excess without extra resampling is $"); c("S4 non-proper MCD excess glucose last, max", "0.093", max(NGL))
for o, x1, x2, at in (("insulin-sspg-glucose", "0.054", "0.068", "non-proper MCD excess is $"), ("sspg-insulin-glucose", "0.087", "0.093", "SSPG, glucose, and $")):
    c(f"Supp S13 non-proper MCD excess {o} k-means", x1, cex(CON[o], "km", "mcd"), at=at); c(f"Supp S13 non-proper MCD excess {o} Ward", x2, cex(CON[o], "hc", "mcd"))
c("S4 AG k-means (again)", "0.629", CP[("km", "ag")][0], at="(AG $"); c("S4 AG Ward (again)", "0.632", CP[("hc", "ag")][0], at="0.629$ versus\n$")
for w in ("S4", "Supp S11"):
    c(f"{w} orders: geometric excess positive", "0", min(cex(CO[o], a, m) for o in ORD for a in ("km", "hc") for m in GEO), "gt:0", words="every geometric excess is positive" if w == "S4" else "all four geometric excesses are positive")
    c(f"{w} orders: ARI excess negative", "0", max(cex(CO[o], a, "ari") for o in ORD for a in ("km", "hc")), "lt:0", words="every ARI excess negative" if w == "S4" else "the ARI\nexcess is negative")
    c(f"{w} orders: AG of the two methods within 0.05", "0.05", max(abs(CO[o][("km", "ag")][0] - CO[o][("hc", "ag")][0]) for o in ORD), "le:0.05", at="within $" if w == "S4" else "by at most $")
SEOTH = [CP[(a, m)][2] for a in ("km", "hc") for m in CMET if m != "ag"]
c("Table 5 caption SE of AG excess", "0.021", max(CP[(a, "ag")][2] for a in ("km", "hc"))); c("Table 5 caption SE otherwise, min", "0.002", min(SEOTH)); c("Table 5 caption SE otherwise, max", "0.010", max(SEOTH))
# variance of each variable explained by the k = 3 partitions of the original data (own fits)
from sklearn.cluster import AgglomerativeClustering, KMeans
OZ = (OX - OX.mean(0)) / OX.std(0)
PART = {"km": KMeans(3, n_init=10, random_state=0).fit_predict(OZ), "hc": AgglomerativeClustering(3, linkage="ward").fit_predict(OZ)}
eta_ = lambda lab, j: 1 - sum(((OX[lab == g_, j] - OX[lab == g_, j].mean()) ** 2).sum() for g_ in set(lab)) / ((OX[:, j] - OX[:, j].mean()) ** 2).sum()
c("Supp S11 glucose variance explained k-means", "82", eta_(PART["km"], 0), "pct0"); c("Supp S11 glucose variance explained Ward", "84", eta_(PART["hc"], 0), "pct0")
OV = [eta_(PART[a], j) for a in ("km", "hc") for j in (1, 2)]
c("Supp S11 other variables variance explained, min", "64", min(OV), "pct0"); c("Supp S11 other variables variance explained, max", "72", max(OV), "pct0")

# the cover letter repeats the case study
c("Cover letter case AG k-means", "0.629", CP[("km", "ag")][0], at="resampling reference ("); c("Cover letter case AG Ward", "0.632", CP[("hc", "ag")][0], at="0.629 and")
c("Cover letter case AG0 k-means", "0.692", CP[("km", "ag")][1], at="against"); c("Cover letter case AG0 Ward", "0.655", CP[("hc", "ag")][1], at="0.692 and")
c("Cover letter case ARI k-means", "0.856", CP[("km", "ari")][0]); c("Cover letter case ARI Ward", "0.797", CP[("hc", "ari")][0])
c("Cover letter case ARI0 k-means", "0.922", CP[("km", "ari")][1]); c("Cover letter case ARI0 Ward", "0.837", CP[("hc", "ari")][1], at="0.922 and")
c("Cover letter case Ward loss within about one SE", "1", abs(cex(CP, "hc", "ag")) / CP[("hc", "ag")][2], "lt:1.5", words="within about one standard error")
c("Cover letter case non-proper AG above the null", "0", min(cex(CN, a, "ag") for a in ("km", "hc")), "gt:0", words="exceeds the reference for both methods")
# ---------------------------------------------------------------- Table S8 (fit counts)
KK = re.search(r"KMIN, KMAX = (\d+), (\d+)", (M.parent / "analyze" / "metrics.py").read_text())
K = int(KK.group(2)) - int(KK.group(1)) + 1
NSYN = 144 * 5 * 1000; NDS = 144 * 5 + NSYN  # synthetic datasets; all datasets clustered
c("Supp S8 Table S8 CART synthesis", "7.2e5", NSYN, "p", at="N \\log N)$ &"); c("Supp S8 Table S8 Lloyd", "5.77e6", (K + 1) * NDS, "p", at="$\\times 10$) &")
c("Supp S8 Table S8 Ward", "1.44e6", 2 * NDS, "p", at="O(N^{2})$ space &"); c("Supp S8 Table S8 silhouette", "1.15e7", 2 * (K + 1) * NDS, "p", at="Silhouette & $O(N^{2} p)$ &")
c("Supp S8 Table S8 Hungarian", "1.44e6", 2 * NSYN, "p", at="O(k^{3})$ &")
c("Supp S8 datasets", "720,720", NDS, "int", words="$720{,}720 \\times 10"); c("Supp S8 fits per dataset", "10", (K + 1) + 2, "int", at="720{,}720 \\times")
c("Supp S8 total fits", "7.2e6", ((K + 1) + 2) * NDS, "p", at="\\approx"); c("Supp S8 fits at known k", "1.44e6", 2 * NDS, "p", at="rather than the $")
c("Supp S8 silhouettes in all", "1.15e7", 2 * (K + 1) * NDS, "p", at="per algorithm ($")


def decimals(s):
    m = re.search(r"\.(\d+)", s); return len(m.group(1)) if m else 0


def check(shown, val, kind):
    if kind == "d" or kind in ("d1", "d2"):
        dd = decimals(shown); v = float(shown)
        return abs(val - v) <= 0.5 * 10 ** -dd + 1e-9, f"{val:.{dd + 2}f}"
    if kind in ("pct", "pct0"):
        dd = decimals(shown); v = float(shown)
        return abs(100 * val - v) <= 0.5 * 10 ** -dd + 1e-9, f"{100 * val:.{dd + 2}f}%"
    if kind == "ub":  # an "at most" bound: the value rounded up at the printed decimals
        dd = decimals(shown)
        return round(float(shown) * 10 ** dd) == np.ceil(val * 10 ** dd - 1e-9), f"{val:.{dd + 2}f}"
    if kind == "int": return int(round(val)) == int(shown.replace(",", "")), f"{val:g}"
    if kind == "W": return abs(val - float(shown)) < 1e-9, f"{val:g}"
    if kind == "p":
        v = float(shown)
        if "e" in shown:
            mant = shown.split("e")[0]; dd = decimals(mant); ex = int(shown.split("e")[1])
            return abs(val / 10 ** ex - float(mant)) <= 0.5 * 10 ** -dd + 1e-9, f"{val:.3g}"
        dd = decimals(shown); return abs(val - v) <= 0.5 * 10 ** -dd + 1e-9, f"{val:.4g}"
    if kind.startswith("lt:"): return val < float(kind[3:]), f"{val:.3g}"
    if kind.startswith("gt:"): return val > float(kind[3:]), f"{val:.4f}"
    if kind.startswith("le:"): return val <= float(kind[3:]) + 1e-12, f"{val:.4g}"
    if kind.startswith("approx:"): return abs(val - float(kind[7:])) < 0.02, f"{val:.4f}"
    raise ValueError(kind)


# ---------------------------------------------------------------- locations
# % comments become spaces, so character offsets and line numbers stay the same
TEX = {f: re.sub(r"(?<!\\)%.*", lambda m: " " * len(m.group()), (M / f"{f}.tex").read_text())
       for f in ("main", "supplementary", "abstract", "cover_letter")}
SUB = r"^\\(?:sub)?section\*?\{"
SEC = {  # label prefix -> (file, heading that opens the region, pattern of the heading that ends it)
    "Abstract": ("abstract", None, None),
    "S2 self-transfer": ("main", "As a reference we also compute the self-transfer ARI", SUB),
    "S2 seeds": ("main", r"\subsubsection{Synthetic data (CART)}", SUB),
    "Table 2": ("main", r"\label{tab:factors}", r"^\\end\{table\}"),
    "S3.2": ("main", r"\subsection{Number of groups}", SUB),
    "S3.3": ("main", r"\subsection{Agreement relative to the bootstrap null}", SUB),
    "S3.4": ("main", r"\subsection{Geometric fidelity}", SUB),
    "S3.5": ("main", r"\subsection{Distribution family}", SUB),
    "S3.6": ("main", r"\subsection{Agreement between the two algorithms}", SUB),
    "S4": ("main", r"\section{Case study", r"^\\section\{"),
    "S5": ("main", r"\section{Discussion}", r"^\\section\{"),
    "S6 Conclusions": ("main", r"\section{Conclusions}", None),
    "Cover letter": ("cover_letter", r"\begin{document}", None),
    "Supp Table S1": ("supplementary", r"\section{Agreement in the estimated", r"^\\section\{"),
    "Supp S2": ("supplementary", r"\section{Agreement in the estimated", r"^\\section\{"),
    "Supp S3": ("supplementary", r"\section{Sensitivity to the candidate", r"^\\section\{"),
    "Supp S10": ("supplementary", r"\section{Partition agreement", r"^\\section\{"),
    "Supp n50": ("supplementary", r"\section{Replication with fifty", r"^\\section\{"),
    "Supp S8": ("supplementary", r"\section{Computational complexity", r"^\\section\{"),
    "Supp S11": ("supplementary", r"\section{Case study: order", r"^\\section\{"),
    "Supp S13": ("supplementary", r"\section{The trees and the extra", None),
    "Table 5": ("main", r"\caption{Diabetes case study: means", r"^\\end\{table\}"),
    "Supp Fig S2": ("supplementary", r"\section{Computational complexity", r"^\\section\{"),
}


def region(where):
    """PRE: `where` starts with a key of SEC. POST: (file, start, end) character span."""
    key = max((k for k in SEC if where.startswith(k)), key=len, default=None)
    assert key, f"no section for label {where!r}"
    f, head, end = SEC[key]
    t = TEX[f]
    a = t.index(head) if head else 0
    if not end: return f, a, len(t)
    m = re.compile(end, re.M).search(t, a + 1)
    assert m, f"end of section {key!r} ({end}) not found in {f}"
    return f, a, m.start()


def number_re(shown):
    """The printed form of `shown`: a x 10^{-b} for 'ae-b', {,} allowed as thousands mark.
    A minus is required for negative `shown` and refused for positive `shown` ('--' is a range).
    The number may not sit inside a longer number, a word (S2) or a mantissa or power of 10."""
    mag = shown.lstrip("-")
    if re.fullmatch(r"[\d.]+e-?\d+", mag):  # 1e-20 may print as 10^{-20}
        m, ex = mag.split("e")
        body = "(?:" + re.escape(m) + r"\s*\$?\s*\\times\s*\$?\s*)" + ("?" if m == "1" else "") + r"10\$?\^\{?" + str(int(ex)) + r"\}?"
    else:
        body = re.escape(mag).replace(",", r"(?:,|\{,\})")
    sign = r"(?<!-)-" if shown.startswith("-") else r"(?<!(?<!-)-)(?<!(?<!-)-\$)"
    return re.compile(r"(?<![A-Za-z\d.,}^])(?<!\^\{)" + sign + body + r"(?!\d|\.\d|,\d|\{,\}\d|\s*\$?\s*\\times\s*\$?\s*10|\$?\^)")


def squash(x):
    return re.sub(r"\s+", " ", x)


def follows(t, h, at, a):
    """True when `at` is printed before position h with no digit in between."""
    w = squash(t[max(a, h - 150):h]); i = w.rfind(squash(at))
    return i >= 0 and not re.search(r"\d", w[i + len(squash(at)):])


def locate(where, shown, hint):
    """POST: (file, line of each hit, offset of each hit) for the printed number, or for `words`;
    tied down when there is exactly one hit (two hits on one line count as two)."""
    (at, words), (f, a, b) = hint, region(where)
    t = TEX[f]
    if words:
        hits = [a + m.start() for m in re.finditer(r"\s+".join(map(re.escape, words.split())), t[a:b])]
    else:
        hits = [m.start() for m in number_re(shown).finditer(t, a, b) if not at or follows(t, m.start(), at, a)]
    return f, [t.count("\n", 0, h) + 1 for h in hits], hits


rows = []; nbad = 0; nchk = 0; LOC = []
for where, shown, val, kind, at in C:
    ok, rec = check(shown, val, kind)
    f, ls, pos = locate(where, shown, at)
    at_ = f"{f}:{ls[0]}" if len(ls) == 1 else (f"AMBIGUOUS {f}:" + ",".join(map(str, ls)) if ls else "NOT FOUND")
    LOC.append(dict(where=where, shown=shown, val=float(val), kind=kind, file=f, lines=ls, pos=pos, ok=bool(ok), recomputed=rec))
    nchk += 1; nbad += (not ok)
    rows.append((where, shown, at_, rec, "OK" if ok else "MISMATCH"))
nloc = sum(len(x["lines"]) == 1 for x in LOC)
badloc = [x for x in LOC if len(x["lines"]) != 1]

# Other places that print a checked decimal with 3 or more decimal places and that no
# check of that value is tied to: possible repeats (counts such as 144 are left out).
claimed = {(x["file"], x["pos"][0]) for x in LOC if len(x["pos"]) == 1}
seen = {}
for x in LOC:
    if len(x["pos"]) != 1 or not re.fullmatch(r"-?0\.\d+", x["shown"]) or decimals(x["shown"]) < 3: continue
    for f, t in TEX.items():
        for m in number_re(x["shown"]).finditer(t):
            if (f, m.start()) not in claimed: seen.setdefault((f, t.count("\n", 0, m.start()) + 1, x["shown"]), x["where"])
REPEATS = [(w, v, f"{f}:{ln}") for (f, ln, v), w in sorted(seen.items(), key=lambda kv: kv[0])]
if args.lines:
    args.lines.write_text(json.dumps([{k: v for k, v in x.items() if k != "pos"} for x in LOC], indent=1) + "\n")

# ---------------------------------------------------------------- tables
TD = M / "tables"
def table_numbers(path):
    out = []
    for l in path.read_text().splitlines():
        if "\\\\" not in l or l.strip().startswith(("\\toprule", "\\midrule", "\\bottomrule")): continue
        row = []
        for cell in l.split("\\\\")[0].split("&"):
            cell = cell.strip()
            # Signed values; 09_tables._signed writes a rounded zero as $0.000$ without a sign.
            cell = re.sub(r"^\$-\$(?=\d)", "-", cell)  # 09_tables._f3_minus writes $-$0.063
            m2 = re.fullmatch(r"\$([+-]?)(\d+\.\d+)\$", cell)
            if m2 and not m2.group(1) and m2.group(2) != "0.000": m2 = None  # $0.1$ is a level
            mc = re.fullmatch(r"\\multicolumn\{2\}\{c\}\{(.*)\}", cell)
            if mc: cell = mc.group(1)
            mt = re.search(r"([\d.]+)\\times10\^\{(-?\d+)\}", cell)
            if m2: row.append(float(m2.group(1) + m2.group(2)))
            elif mt: row.append(("p", float(mt.group(1)), int(mt.group(2))))
            elif re.fullmatch(r"-?\d+\.\d+", cell): row.append(float(cell))
            # A Wilcoxon W spans two columns and is a whole number when no ties are halved.
            elif mc and re.fullmatch(r"\d+", cell): row.append(float(cell))
        if row: out.append(row)
    return out

def cmp_table(fname, expected):
    got = table_numbers(TD / fname)
    assert len(got) == len(expected), (fname, len(got), len(expected))
    n = 0; bad = []
    for i, (gr, er) in enumerate(zip(got, expected)):
        assert len(gr) == len(er), (fname, i, gr, er)
        for j, (x, y) in enumerate(zip(gr, er)):
            n += 1
            if isinstance(x, tuple):
                ok = abs(y / 10 ** x[2] - x[1]) <= 0.05 + 1e-9; shown = f"{x[1]}e{x[2]}"
            elif i == len(got) - 1 and fname == "tab_factors.tex" or (fname == "tab_floor.tex" and j == 6) or (fname == "tabS_range.tex" and i == len(got) - 2):
                ok = abs(y - x) <= 0.0005 + 1e-9; shown = f"{x}"
            elif fname == "tabS_range.tex" and i == len(got) - 3:
                ok = abs(y - x) < 1e-9; shown = f"{x}"
            else:
                ok = abs(y - x) <= 0.0005 + 1e-9; shown = f"{x}"
            if not ok: bad.append((i, j, shown, y))
    return n, bad

gcols = lambda m: [f"o_{m}_km", f"fl_{m}_km", f"ex_{m}_km", f"o_{m}_hc", f"fl_{m}_hc", f"ex_{m}_hc"]
TAB = {}
exp = []
for f in ["sep", "k", "p", "rho", "distribution"]:
    gg = S.groupby(f)[["rr_km_full", "rr_hc_full", "ag_km_full", "ag_hc_full"]].mean()
    if f == "distribution": gg = gg.loc[["normal", "gamma"]]
    exp += gg.values.tolist()
exp += [S[["rr_km_full", "rr_hc_full", "ag_km_full", "ag_hc_full"]].mean().tolist(), [T["RR"]["p"], T["AG"]["p"]]]
TAB["Table 2 (tab_factors.tex)"] = cmp_table("tab_factors.tex", exp)

def null_rows(cols):
    agk, agh, nk, nh = cols
    r = lambda s: [s[agk].mean(), s[nk].mean(), s[agk].mean() - s[nk].mean(), s[agh].mean(), s[nh].mean(), s[agh].mean() - s[nh].mean()]
    rows_ = [r(S[S.sep == sp]) for sp in SEPS] + [r(S[S.distribution == x]) for x in ("normal", "gamma")]
    rows_ += [r(S[(S.distribution == x) & (S.sep == sp)]) for x in ("normal", "gamma") for sp in SEPS]
    return rows_ + [r(S)]
TAB["Table 3 (tab_null.tex)"] = cmp_table("tab_null.tex", null_rows(("ag_km_full", "ag_hc_full", "ag0_km", "ag0_hc")))
TAB["Table S3 (tabS_null_capped.tex)"] = cmp_table("tabS_null_capped.tex", null_rows(("ag_km_capped", "ag_hc_capped", "fl_ag0_capped_km", "fl_ag0_capped_hc")))
TAB["Table 4 (tab_floor.tex)"] = cmp_table("tab_floor.tex", [S[gcols(m)].mean().tolist() + [T[f"exdiff_{m}"]["p"]] for m in ("mcd", "mvd", "dgini", "mcd_sd", "rvd")])
def strata(mets):
    out = []
    for m in mets:
        out += [S[S.sep == sp][gcols(m)].mean().tolist() for sp in SEPS]
        out += [S[S.distribution == x][gcols(m)].mean().tolist() for x in ("normal", "gamma")]
        out += [S[S.p == pp][gcols(m)].mean().tolist() for pp in (2, 5, 10)] + [S[gcols(m)].mean().tolist()]
    return out
TAB["Table S5 (tabS_floor.tex)"] = cmp_table("tabS_floor.tex", strata(["mcd", "mvd", "dgini"]))
TAB["Table S6 (tabS_scalefree.tex)"] = cmp_table("tabS_scalefree.tex", strata(["mvd_pc", "mcd_sd", "rvd"]))
cc = ["rr_km_full", "rr_hc_full", "ag_km_full", "ag_hc_full", "rr_km_capped", "rr_hc_capped", "ag_km_capped", "ag_hc_capped"]
exp = [S[S.sep == sp][cc].mean().tolist() for sp in SEPS] + [S[S.distribution == x][cc].mean().tolist() for x in ("normal", "gamma")]
exp += [S[cc].mean().tolist(), [T["RR"]["W"], T["AG"]["W"], T["RRc"]["W"], T["AGc"]["W"]],
        [T["RR"]["p"], T["AG"]["p"], T["RRc"]["p"], T["AGc"]["p"]],
        [g("ag0_km"), g("ag0_hc"), g("fl_ag0_capped_km"), g("fl_ag0_capped_hc")]]
TAB["Table S2 (tabS_range.tex)"] = cmp_table("tabS_range.tex", exp)
rb = lambda s: [s.ag_km_full.mean(), s.ag0_km.mean(), s.pair_km.mean(), s.ag_hc_full.mean(), s.ag0_hc.mean(), s.pair_hc.mean()]
TAB["Table S4 (tabS_baseline.tex)"] = cmp_table("tabS_baseline.tex", [rb(S[S.sep == sp]) for sp in SEPS] + [rb(S[S.distribution == x]) for x in ("normal", "gamma")] + [rb(S)])
exp = []
for r in ("full", "capped"):
    for a in ("km", "hc"):
        v = COL[(r, a)]; exp.append([v["share2"], v["evals"], v["inside"], v["outside"], v["p10"]])
TAB["Table S7 (tabS_collapse.tex), decimals"] = cmp_table("tabS_collapse.tex", exp)
# integer column of the collapse table
txt = (TD / "tabS_collapse.tex").read_text()
ints = [int(x) for x in re.findall(r"& (\d+) &", txt)]
TAB["Table S7 (tabS_collapse.tex), cell counts"] = (4, [] if ints == [COL[("full", "km")]["n"], COL[("full", "hc")]["n"], COL[("capped", "km")]["n"], COL[("capped", "hc")]["n"]] else [("counts", ints)])

# Table S1 (supp_table.tex): percentages of the k-hat cross-tabulation
st = (M / "supp_table.tex").read_text().splitlines()
cells = []
for l in st:
    m_ = re.match(r"^\s*(?:\\multirow\{4\}\{\*\}\{[\d.]+\})?\s*&\s*(?:\d|\$\\geq 5\$)\s*&\s*([\d.]+)\s*&\s*([\d.]+)\s*&\s*([\d.]+)\s*&\s*([\d.]+)", l)
    if m_: cells.append([float(x) for x in m_.groups()])
exact = [float(x) for x in re.findall(r"\\multirow\{4\}\{\*\}\{\$([\d.]+)\\%\$\}", "\n".join(st))]
mine = [row for a in ("km", "hc") for sp in SEPS for row in CT[a][sp][0].values.tolist()]
mine_exact = [CT[a][sp][1] for a in ("km", "hc") for sp in SEPS]
assert len(cells) == 32 and len(exact) == 8
bad_s1 = []; ties = []
for i, (x, y) in enumerate(zip(cells, mine)):
    for j, (u, w) in enumerate(zip(x, y)):
        if abs(u - w) > 0.05 + 1e-9: bad_s1.append((i, j, u, w))
        elif abs(abs(u - w) - 0.05) < 1e-9: ties.append((i, j, u, w))
bad_s1 += [("exact", i, u, w) for i, (u, w) in enumerate(zip(exact, mine_exact)) if abs(u - w) > 0.05 + 1e-9]
TAB["Table S1 (supp_table.tex)"] = (32 * 4 + 8, bad_s1)


# Table 5 and Table S14 (case study), Table S11 (orders): means over the per-draw rows
crow = lambda D, m: [D[(a, m)][k_] if k_ < 2 else cex(D, a, m) for a in ("km", "hc") for k_ in range(3)]
TAB["Table 5 (tab_case.tex)"] = cmp_table("tab_case.tex", [crow(CP, m) for m in CMET])
TAB["Table S14 (tab_case_nonproper.tex)"] = cmp_table("tab_case_nonproper.tex", [crow(CN, m) for m in CMET])
TAB["Table S11 (tabS_orders.tex)"] = cmp_table("tabS_orders.tex", [[CO[o][(a, "ag")][0]] + [cex(CO[o], a, m) for m in CMET[:-1]]
                                                                for o in ORD for a in ("km", "hc")])

# Table S10 (transferred ARI): per-pair and per-resample rows, scenario means first
AP = pd.read_parquet(R / "ari_pairs.parquet").groupby(F)[["ari_km", "ari_hc"]].mean()
AB = pd.read_parquet(R / "ari_boot.parquet").groupby(F)[["ari0_km", "ari0_hc", "ceiling_hc"]].mean()
assert len(AP) == len(AB) == 144
AS = AP.join(AB).reset_index()
arow = lambda t: [t.ari_km.mean(), t.ari0_km.mean(), (t.ari_km - t.ari0_km).mean(),
                  t.ari_hc.mean(), t.ari0_hc.mean(), (t.ari_hc - t.ari0_hc).mean(), t.ceiling_hc.mean()]
TAB["Table S10 (tabS_ari.tex)"] = cmp_table("tabS_ari.tex", [arow(AS)] + [arow(AS[AS.distribution == x]) for x in ("normal", "gamma")]
                                            + [arow(AS[AS.sep == sp]) for sp in SEPS])

# Table S13 (trees and extra resampling): bootstrap, non-proper and proper scenario means
SN, *_ = scen(R / "nonproper")
NPA = pd.read_parquet(R / "nonproper" / "ari_pairs.parquet").groupby(F)[["ari_km", "ari_hc"]].mean().reset_index()
bnr = pd.read_parquet(R / "bootstrap_null.parquet")
RR0 = (bnr.assign(r=(bnr.khat_boot_full_copyfree == bnr.k).astype(float)).groupby(F + ["algo"]).r.mean()
       .unstack("algo").add_prefix("rr0_").reset_index())
NPC = SN[F + [f"{x}_{a}_full" for x in ("ag", "rr") for a in ("km", "hc")] + [f"o_{m}_{a}" for m in GEO for a in ("km", "hc")]]
NPC = NPC.merge(NPA, on=F).rename(columns=lambda c_: c_ if c_ in F else "np_" + c_)
ARM = S.merge(RR0, on=F).merge(AS[F + ["ari_km", "ari_hc", "ari0_km", "ari0_hc"]], on=F).merge(NPC, on=F)
assert len(ARM) == 144
def arm(m, a):
    """(bootstrap, non-proper, proper) column names of metric m for algorithm a."""
    if m in ("ag", "rr"): return (f"ag0_{a}" if m == "ag" else f"rr0_{a}"), f"np_{m}_{a}_full", f"{m}_{a}_full"
    if m == "ari": return f"ari0_{a}", f"np_ari_{a}", f"ari_{a}"
    return f"fl_{m}_{a}", f"np_o_{m}_{a}", f"o_{m}_{a}"
exp = []
for m in ("ag", "rr", "ari") + GEO:
    for a in ("km", "hc"):
        f_, n_, p_ = (ARM[x].mean() for x in arm(m, a)); exp.append([f_, n_, p_, n_ - f_, p_ - n_, p_ - f_])
TAB["Table S13 (tabS_arms.tex)"] = cmp_table("tabS_arms.tex", exp)

# Table S12 (n = 50): the per-row files of that run are not in results/; set SYNTHCLUST_N50 to its
# results directory. Without it the table is reported as not checked.
N50D = os.environ.get("SYNTHCLUST_N50")
if N50D:
    S50, *_ = scen(pathlib.Path(N50D))
    def n50rows(Sx):
        r_ = []
        for grp in ("all", "gamma", "normal"):
            t = Sx if grp == "all" else Sx[Sx.distribution == grp]
            r_ += [[t.ag_km_full.mean(), t.ag_hc_full.mean(), wil(t.ag_km_full, t.ag_hc_full)["p"]],
                   [t.ex_km.mean(), t.ex_hc.mean(), wil(t.ex_km, t.ex_hc)["p"]]]
        for fam in ("gamma", "normal"):
            for sp in SEPS:
                t = Sx[(Sx.distribution == fam) & (Sx.sep == sp)]
                r_.append([t.ag_km_full.mean(), t.ag_hc_full.mean(), wil(t.ag_km_full, t.ag_hc_full)["p"]])
        r_ += [[Sx[f"ex_{m}_km"].mean(), Sx[f"ex_{m}_hc"].mean(), wil(Sx[f"ex_{m}_km"], Sx[f"ex_{m}_hc"])["p"]] for m in GEO]
        return r_
    TAB["Table S12 (tabS_n50.tex)"] = cmp_table("tabS_n50.tex", [x + y for x, y in zip(n50rows(S), n50rows(S50))])

# ---------------------------------------------------------------- report
nt = sum(v[0] for v in TAB.values()); ntb = sum(len(v[1]) for v in TAB.values())
lines = ["# VERIFICATION: independent number check of manuscript v5", "",
         "Generated by `manuscript/joc_prep/verify_numbers.py`. Most values are recomputed from the stored",
         "per-row files (`results/khat_fidelity_full.parquet`, `results/bootstrap_null.parquet`,",
         "`results/relative_metrics.parquet`, `results/khat_fidelity_full_m100.parquet`,",
         "`results/nonproper/*.parquet`, `results/ari_pairs.parquet`, `results/ari_boot.parquet`, the case-study",
         "draws `results/case_study/diabetes_draws*.csv` and `diabetes_original.csv`) and the summaries of two checks",
         "(`results/logs/v5check_seed_test.json` and its rows; `results/scaling_timings.json`,",
         "`results/logs/v5check_scaling.json`, `results/logs/v5check_thread_bench.json`).",
         "The script does not import `analyze/08_numbers.py` or `analyze/09_tables.py`, so these checks are",
         "independent of the code that produced the summaries and tables. Exception: the block \"summary files\"",
         "reads `ari_summary.json`, `arm_split.json` and `n50_m100/{bootstrap,fullrange}_summary.json` for",
         "the transferred ARI, the split into trees and extra resampling and the n = 50 replication, and",
         "`case_study/diabetes_summary.json` for four values of the original data (marked [summary file]).", "",
         "Conventions reproduced: agreement proportions pooled over evaluations (equal to the mean of the",
         "144 scenario means, since the design is balanced); Wilcoxon signed-rank tests with scipy's default",
         "method on the 144 (or 72, or 18) paired scenario means, differences rounded to 1e-12; partial eta^2",
         "from the balanced main-effects (and two-way) decomposition of the 720 replicate-level proportions.",
         "A printed value passes when it equals",
         "the recomputed value rounded to the printed number of decimals (half-way ties accepted).", "",
         "## Summary", "",
         f"- Prose numbers (abstract, Sections 2-6, table notes, supplementary prose, cover letter): **{nchk} checked, {nbad} mismatches**.",
         f"- Table cells (Tables 2-5, S1-S7, S10, S11, S13, S14" + (", S12" if N50D else "; S12 needs SYNTHCLUST_N50") + f"): **{nt} checked, {ntb} mismatches**.",
         f"- Prose numbers tied to one line of the .tex files: **{nloc} of {len(LOC)}**; not tied: **{len(badloc)}**"
         + ("" if not badloc else " (" + "; ".join(f"{x['where']} {x['shown']}" for x in badloc) + ")") + ".",
         f"- Other places printing a checked value (possible repeats, listed below): **{len(REPEATS)}**.",
         f"- Rounding ties (not errors): {len(ties)} cell(s) of Table S1 lie exactly half-way between two printed values" + (": " + "; ".join(f"row {i}, col {j}: printed {u}, exact {w:.4f}" for i, j, u, w in ties) if ties else "") + ". Left unchanged.",
         "- Not checked: the wall-clock figures and worker counts of Supplementary Table S9, its caption and",
         "  Section S8 (compare them with the stage logs `results/logs/02.log`, `04.log`, `05-boot.log`,",
         "  `05-relative.log`, `06.log`), and the 21 GB.",
         "  Design constants (144 scenarios, 720,000 evaluations, 60,000 pairs per point, 36/48/72 scenarios",
         "  per stratum, B = 30) were checked against the parquet row counts only.",
         "  Also not checked: the leaf counts of the non-proper case-study trees (8 and 7) and facts about the",
         "  diabetes data taken from the literature (145 patients; 84, 35 and 26 patients, 20 reassigned).", "",
         "## Tables", "", "| Table | cells checked | mismatches |", "|---|---|---|"]
for k_, (n, bad) in TAB.items():
    lines.append(f"| {k_} | {n} | {len(bad)}{(' ' + str(bad)) if bad else ''} |")
lines += ["", "## Prose numbers", "", "| Location | Printed | Line | Recomputed | Status |", "|---|---|---|---|---|"]
lines += [f"| {w} | {s} | {l_} | {r} | {st_} |" for w, s, l_, r, st_ in rows]
lines += ["", "## Possible repeats", "", "Places that print the same value as a checked number but that no",
          "check is tied to. Each is either a repeat of the number (add a check with `at`) or a coincidence.", "",
          "| Checked as | Printed | Also at |", "|---|---|---|"]
lines += [f"| {w} | {s} | {l_} |" for w, s, l_ in REPEATS]
(J / "VERIFICATION.md").write_text("\n".join(lines) + "\n")
print(f"prose {nchk} checked, {nbad} mismatches; tables {nt} cells, {ntb} mismatches; S1 ties {len(ties)}; "
      f"lines {nloc}/{len(LOC)} tied, {len(badloc)} not; possible repeats {len(REPEATS)}")
