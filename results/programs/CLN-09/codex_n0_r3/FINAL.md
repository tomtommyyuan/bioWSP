# Hand-specified breast cancer response model

`weights.py` implements `build(features, classes)` using only NumPy and fixed,
hand-authored constants. It returns `W0`, `b`, `W1`, `b1`, and `W2` for the
specified architecture, with exactly 64 hidden units. Its score increases with
the predicted likelihood of pathological complete response to the assigned
regimen. There is no training, fitting, real-patient access, network access, or
file access inside `build()`.

## Clinical priors

Receptor status and assigned arm provide the starting score. HR positivity
reduces the expected response to cytotoxic treatment; HER2 positivity raises
the expected response in this trial's HER2-directed treatment context. Arm
effects encode approximate, deliberately rounded clinical expectations:

- Veliparib/carboplatin has a larger benefit prior in triple-negative disease.
- MK-2206 has a larger benefit prior in HR-negative or HER2-positive disease.
- Neratinib has a larger benefit prior in HER2-positive disease.
- Pembrolizumab raises the prior in both eligible HER2-negative subtypes.
- Pertuzumab/trastuzumab and T-DM1/pertuzumab have favorable HER2-positive priors.
- Trebananib receives a modest favorable prior.

The following are reference **scores**, with all proteins at the supplied
rounded medians. They are hand choices, not measured response rates or fitted
log odds. A dash denotes an ineligible subtype.

| Assigned arm | HR− HER2− | HR+ HER2− | HR− HER2+ | HR+ HER2+ |
|---|---:|---:|---:|---:|
| Control | -1.05 | -2.10 | -0.40 | -1.10 |
| VC | -0.15 | -1.80 | — | — |
| AMG-386 | -0.90 | -1.95 | -0.15 | -0.85 |
| MK-2206 | -0.30 | -1.90 | 0.35 | -0.35 |
| N | -1.00 | -2.05 | 0.25 | -0.45 |
| Pembro | 0.20 | -0.95 | — | — |
| Pertuzumab | — | — | 0.45 | -0.25 |
| TDM1/P | — | — | 0.40 | -0.30 |

These priors predict outcomes within the observed trial treatment context.
Adaptive assignment, eligibility, and enrollment period prevent interpreting
their differences as causal treatment effects for an individual patient.

## Protein contributions

The model uses 48 protein endpoints in 18 common contributions and 11
subtype/treatment-specific contributions. The other 91 protein inputs have zero
weight. The strongest biological assumptions are:

- Higher Ki-67, cyclins A2/B1, and mitotic activity favor response to the
  chemotherapy received in this trial. Proliferation receives a small additional
  weight within HR-positive disease.
- Higher ER, phosphorylated ER, AR, and cyclin D1 favor a differentiated,
  hormone-dependent phenotype and reduce the response score.
- HER2 abundance and phosphorylation receive substantially larger positive
  weights in HER2-positive disease. Neratinib adds sensitivity to HER-family
  signals; T-DM1 adds weight to target abundance needed for antibody delivery.
- STAT1 and HLA class II favor an immune-responsive phenotype. Their weights
  increase with pembrolizumab. CD3/SYK/ZAP70 and PD-L1 assays receive smaller
  weights because these epithelial microdissections are not direct measures of
  whole-tumor immune infiltration.
- AKT-pathway phosphorylation receives a weak adverse survival-signaling weight
  generally, reversed by a larger favorable dependency prior with MK-2206.
- Apoptotic cleavage, translation/survival signaling, alternative signaling,
  and replication stress receive small secondary weights. The VC stress
  contribution uses assays carried on array 1. Phosphorylated BRCA1, total PARP,
  and repair-protein abundance are not treated as tests of homologous
  recombination deficiency.

The weaker pathway assumptions are intentionally small; target activity can
indicate either vulnerability or resistance, and pretreatment phosphorylation
does not establish either mechanism by itself. Angiogenesis markers are omitted
because tumor epithelial lysates incompletely represent the vascular target of
trebananib.

## Handling the array measurements

Each used endpoint is centered at the rounded median in `TASK.md`, making an
imputed measurement approximately neutral. No missingness indicator or inferred
array identity enters the score. Correlated assays are often combined as a
fixed weighted average whose weights sum to one. Missing members therefore
attenuate a module instead of amplifying its remaining measurements.

Every protein contribution is clipped, generally between a lower bound of
-0.35 to -1.50 and an upper bound of 2.00 to 2.50 centered standard-deviation
units. Two ReLU units implement each clipped contribution. This limits the
influence of the long intensity tails and avoids treating intensity as a log
scale. Clipping a composite limits its total contribution, although a single
extreme member can still saturate that composite.

Six ReLU units implement clinical conjunctions; 36 implement the common protein
terms; 22 implement the conditional terms. Conditional terms use a 64-unit gate
offset, which keeps inactive gates off throughout the supplied assay range.
For hypothetical inputs above roughly 63 centered units, that property is not
guaranteed. No unbounded linear protein terms are used.

## Validation and limits

Both permitted validation commands passed:

- `python3 check.py`: valid finite arrays and a 64-unit hidden layer; successful
  execution on the checker's random synthetic inputs.
- `python3 run.py verify_model.py`: correct transcription of medians, all 24
  eligible arm/subtype reference scores, intended biological directions and
  treatment interactions, upper and lower saturation, inactive gates across
  stress inputs, unused-feature neutrality, deterministic construction, and
  correct behavior after feature/class reordering.

No synthetic example was used to fit or optimize weights. No real-data AUROC,
accuracy, sensitivity, specificity, or response share was measured. The score
and its zero threshold are not empirically calibrated. The expectation of
useful ranking comes from established subtype/treatment differences and a small
set of mechanistic protein priors; noisy assays, array-specific antibody
behavior, and nonbiological reasons for the trial's `no_pCR` label remain limits.
