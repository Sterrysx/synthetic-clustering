<!-- Cover letter for the Journal of Classification submission (v5).
     Selected proper-synthesis findings are checked in VERIFICATION.md;
     case study, n = 50 replication and affiliations updated 27 Oct 2026.
     Remaining placeholders are in [[double brackets]]; they are administrative
     and must be completed by the corresponding author.
     PDF: python joc_prep/make_cover_letter.py (from manuscript/). -->

December 2026

To: Professor Paul D. McNicholas, Editor-in-Chief, *Journal of Classification*

Dear Professor McNicholas,

We submit our manuscript **"Cluster Analysis of CART-Synthesised Data: A Factorial Simulation of k-Means and Ward's Linkage"** for consideration as an article in the *Journal of Classification*.

**What the paper does.** Synthetic data are increasingly released in place of confidential records, but little is known about whether a *cluster analysis* of a synthetic release gives the same answers as the same analysis of the original data. We study this for sequential CART synthesis, the default engine of the R package *synthpop*, in a factorial simulation of 144 scenarios crossing group separation, number of groups, dimensionality, correlation and component distribution (Normal and Gamma), with 720,000 synthetic-versus-original evaluations. We compare *k*-means with Ward's linkage, measure agreement against both the planted structure and the analysis of the original data, and read every result against a bootstrap null: the same analysis applied to bootstrap resamples of the original data, with the repeated copies of a resampled row left out of its silhouette. A second run of the whole design with non-proper synthesis splits what synthesis adds beyond that null into the effect of the trees and the effect of the extra resampling of proper synthesis, which draws a new bootstrap sample for every variable.

**Main findings.**

- Agreement between the numbers of groups estimated from synthetic and original data is governed by separation (for *k*-means from 0.694 when groups overlap to 0.978 when they are well separated) and depends little on the number of groups. Most of what the planted-truth comparison records as a failure of synthesis is a failure of clustering under overlap. Beyond resampling, synthesis lowers agreement by 0.043 (*k*-means) and 0.021 (Ward), a small but consistent loss. It comes mostly from the extra resampling of proper synthesis; the trees add a small loss for *k*-means and none for Ward.
- For a researcher who clusters a synthetic release, *k*-means reproduces the original number of groups more often than Ward (0.844 versus 0.811; Wilcoxon *p* = 4.5 × 10⁻⁶ over the 144 scenarios). This happens on skewed Gamma data (0.815 versus 0.733), not on Normal data (0.872 versus 0.890). The bootstrap null shows that the advantage reflects the greater stability of the *k*-means estimate of *k* under resampling (bootstrap agreement 0.887 versus 0.833), not smaller damage from synthesis: beyond resampling, *k*-means loses more agreement than Ward. Against the planted truth the two methods do not differ (0.575 versus 0.579).
- Resampling alone reproduces most of the centroid, dispersion and group-balance distortion (63–88% of centroid and dispersion distortion). Synthesis adds a positive excess in almost every scenario, and this excess is not smaller for *k*-means. Across the 144 scenarios, the extra resampling of proper synthesis accounts for 65–74% of the mean centroid excess (MCD) and 48–62% of the mean dispersion excess (MVD), and the trees are the smaller part (4–16% of centroid and dispersion distortion), except for Ward's dispersion, where the two parts are about equal; the visible block artefact on skewed data does not make the trees' part consistently larger. In relative terms synthesis changes within-cluster dispersion by about 3.3 percentage points beyond resampling, more at high than at low separation. Mean silhouette width changes little after synthesis, so it would not flag these distortions.
- A case study on the Reaven–Miller diabetes data (145 patients) shows the same pattern. Agreement on the number of groups is below its resampling reference (0.629 and 0.632, against 0.692 and 0.655 under resampling): as in the simulation, *k*-means loses agreement beyond resampling, while the loss for Ward is within about one standard error. Synthesis adds distortion to every geometric metric and moves patients between groups: the adjusted Rand index between the original partition and the partition transferred from the synthetic data is 0.856 (*k*-means) and 0.797 (Ward), against 0.922 and 0.837 under resampling. With non-proper synthesis in the same variable order, no geometric metric is detectably worse than its bootstrap reference, several are lower for Ward, and agreement on the number of groups exceeds the reference for both methods; in this order the excess comes from the extra resampling of proper synthesis, not from coarse trees.

**Scope of the claims.** The conclusions hold for one synthesiser (CART with the settings stated in the paper, under proper and non-proper synthesis), two clustering algorithms, simulated Normal and Gamma mixtures with equal group sizes and N = 1000, and the silhouette rule for choosing the number of clusters. A replication of the proper-synthesis analyses with ten times as many original datasets (50 per scenario, 7,200 in all) leaves the direction of every conclusion it covers unchanged and confirms the larger loss of *k*-means beyond resampling (Wilcoxon *p* = 3.9 × 10⁻⁵, against 0.008 in the main design). We do not claim that the results generalise to other synthesisers, to other clustering methods or, beyond the single case study, to real data. The paper frames utility as a property of the combination of data, generator and analysis, to be checked against a resampling reference for each intended use.

**Fit with the journal.** The paper deals with the recovery and stability of cluster structure and the choice of the number of clusters, topics central to the *Journal of Classification*, and it builds on work published in it (e.g. Hubert and Arabie, 1985; Aschenbruck et al., 2023). It should interest statistical agencies and data holders who evaluate synthetic releases, and analysts who intend to cluster them.

**Declarations.** The manuscript is original. It has not been published and is not under consideration elsewhere. All five authors have approved the submission. The study extends a bachelor's thesis by one of the authors (Universitat Politècnica de Catalunya, 2025), which is cited in the manuscript (in anonymised form in the version for review); the thesis is not a peer-reviewed publication. Because the journal uses double-anonymous review, the manuscript and the supplementary material have been anonymised. Author details, funding, competing interests and author contributions are on the separate title page. During review the code is available through an anonymised repository link. The authors have no competing interests to declare.

Thank you for considering our manuscript.

Yours sincerely,

Victoria López, corresponding author, on behalf of all authors
School of Engineering, CUNEF Universidad, Madrid, Spain; victoria.lopez@cunef.edu; +34 914 445 161 (ext. 244); Calle Pirineos, 55, 28040 Madrid, Spain

Oriol Farrés Vilar (AI Research Department, XC Gradient, Barcelona, Spain)
Jordi Cortés (Research Group in Biostatistics and Bioinformatics (GRBIO), Department of Statistics and Operations Research, and Institute for Research and Innovation in Health (IRIS), Universitat Politècnica de Catalunya)
Xinnuo Chen (Department of Statistical Science, University College London)
Victoria López (CUNEF Universidad, Madrid)
Daniel Fernández (Research Group in Biostatistics and Bioinformatics (GRBIO), Department of Statistics and Operations Research, and Institute for Research and Innovation in Health (IRIS), Universitat Politècnica de Catalunya)
