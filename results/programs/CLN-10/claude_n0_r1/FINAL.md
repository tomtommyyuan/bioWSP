# Final model: hand-set prognostic score for 5-year all-cause death

`weights.py` builds a mostly linear risk score. All weights go to the `died_within_5y` logit and are given in
log-odds per standardized unit. A hidden layer of 4 ReLU "hinge" units adds a few known non-linear effects. No
weight was fitted to anything.

## Components
- **Age (linear +0.30, plus a hinge of +0.55 above about 66 y, plus a hinge of +0.35 below about 40 y).** The label is
  death from *any* cause, and this cohort includes many elderly women, so deaths from other causes make age one of
  the strongest predictors. Very young patients tend to have more aggressive disease, which gives a mild U-shape.
- **Positive nodes (+0.50, flattening by −0.28 above about 4 nodes).** This is the strongest classical prognostic
  factor, and its effect levels off as the count grows. The training distribution is very skewed, which is why I
  added the hinge.
- **Tumour size (+0.28, slightly flattened for very large tumours) and grade (+0.22).**
- **Receptors:** ER+ (−0.20) and PR+ (−0.15) lower the score, and HER2+ (+0.20) raises it. ER-negative and HER2
  disease relapse early, so they matter most inside a 5-year window.
- **Gene modules (small weights, because they overlap with the clinical variables):**
  - Proliferation genes MKI67, AURKA, BIRC5, CCNB1, MYBL2: +0.07 to +0.08 each, about +0.4 in total. This is the
    dominant prognostic signal in multigene assays such as Oncotype DX.
  - ERBB2 and GRB7 (HER2 amplicon): +0.05 each.
  - ESR1, PGR, BCL2, SCUBE2, BAG1 (oestrogen-related, favourable): −0.04 to −0.10.
  - MMP11 (invasion) and CD68 (macrophages): small positive weights.
  - GSTM1: small negative weight.
- **Missingness flags:** small positive weights (0.05 to 0.15). Missing records are often from less complete
  workups, and the median fill value would otherwise make these patients look average.

## Why I expect it to work
Only the ranking matters for AUROC, so I only needed the weights to have the right signs and roughly the right
relative sizes. The signs follow well-replicated prognostic knowledge: nodes, size, grade, age, receptor status, and
the proliferation and oestrogen gene modules behind the Oncotype DX and MammaPrint assays. Keeping the gene weights
small stops correlated genes from being counted several times over. Hand-set scores of this kind (for example
Nottingham Prognostic Index–style scores plus age) usually reach an AUROC of about 0.70–0.75 for all-cause death,
and I expect this model to land in that range.

## What I checked
`python3 check.py` passes: the weights have the right shapes and the model runs on synthetic inputs. I also scored
four made-up profiles with `sanity.py`. They ranked in a sensible order: a low-risk 55-year-old with an ER+, N0,
grade 1 tumour scored lowest (−1.33). A 35-year-old with a highly proliferative triple-negative tumour scored +0.32.
An 80-year-old with an ER+, N0, grade 3 tumour scored +0.76. A 50-year-old with an ER−, grade 3 tumour and 10
positive nodes scored highest (+1.34).

The model has not been tested on any real data. Its actual AUROC on the hidden test set is unknown until it is
scored.
