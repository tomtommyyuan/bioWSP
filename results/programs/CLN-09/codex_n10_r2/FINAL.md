# Final hand-written response model

The final model is `weights.py`, with `build(features, classes)` returning the
required NumPy arrays. Its final evaluated SHA-256 prefix is `4d61ae954413`.
The final dev AUROC is **0.7626**, compared with **0.7354** for receptor/arm
priors alone. Accuracy at score > 0 is **0.7075**, sensitivity **0.667**,
specificity **0.741**, and the predicted pCR share **44.2%**.

## Model and rationale

The score combines a manually specified response prior for the patient's
receptor subtype and assigned regimen with small, bounded protein pathway
contributions. The `no_pCR` logit is zero; the `pCR` logit is the score.

- **Clinical priors:** 24 ReLU units encode the 24 eligible combinations of
  arm, HR and HER2. The probabilities in `ARM_PRIORS` are approximate judgments
  informed by breast-cancer subtype and regimen response patterns, not
  estimates from these patients. They give lower baseline response to
  hormone-receptor-positive/HER2-negative disease and higher response to
  relevant HER2-directed, platinum-containing or pembrolizumab regimens.
- **Protein evidence:** 20 pathway terms use another 40 ReLU units and 47 of
  the 139 endpoints. Higher ER/AR signalling reduces the score; proliferation,
  growth signalling, apoptosis and damage/checkpoint activity modestly raise
  it. These terms describe possible treatment sensitivity, not survival prognosis.
- **Treatment interactions:** HER2 abundance/activation is emphasized in
  HER2-positive disease; EGFR/HER2 activation contributes under neratinib.
  AKT activation has additional positive weight with MK-2206, while SGK has
  negative weight in that arm. STAT1, MHC-II and modest T-cell signals support
  response generally, with extra immune, PD-1 and PD-L1 contributions under
  pembrolizumab. Damage/checkpoint activity has an extra small contribution
  under veliparib/carboplatin. Bypass signalling and ROR1/E-cadherin contribute
  weak resistance terms. No phosphoprotein is treated as proof of a mutation
  or homologous-recombination deficiency.
- **Assay handling:** Each pathway is a weighted sum of endpoints centered
  using the medians supplied in `TASK.md`. Thus imputed endpoints are
  approximately neutral, subject to the supplied medians' rounding. Each
  pathway is clipped to [-1, 2], except the positive-only TNBC EGFR term,
  which is clipped to [0, 2]. This bounds the influence of long upper tails.
  Conditional terms use a 64-unit gate margin, comfortably beyond the stated
  training ranges; this is an implementation constant, not a learned effect.

The final shapes are `W0=(2,149)`, `b=(2,)`, `W1=(64,149)`, `b1=(64,)` and
`W2=(2,64)`. All unspecified coefficients are zero. The clinical receptor
status and assigned arm remain central; the proteins refine their ranking.
The model predicts response under the assigned regimen and does not estimate
causal differences between treatments.

All coefficients, pathway memberships, thresholds and probabilities were
written manually. There was no training, optimization, regression or synthetic
fitting. No patient-level data were accessed. `build()` is deterministic and
does not read files, use the network or start processes. The score is intended
for ranking; its sigmoid has not been calibrated as a patient probability.

## Every dev evaluation

All evaluations used the supplied 147-patient dev set. AUROC determined model
selection; the remaining metrics use the required score > 0 threshold.

| Call | Manual specification | SHA prefix | AUROC | Accuracy | Sensitivity | Specificity | Predicted pCR |
|---|---|---|---:|---:|---:|---:|---:|
| 1 | Clinical subtype/arm priors only | `7d77ce7894c4` | 0.7354 | 0.6735 | 0.379 | 0.914 | 21.8% |
| 2 | Broad bounded pathways and treatment interactions | `f9118edd2b9d` | 0.7587 | 0.6871 | 0.621 | 0.741 | 42.2% |
| 3 | Stronger core phenotype signals, fewer speculative pathways, explicit MHC-II term | `c0b0736b9a82` | 0.7581 | 0.6735 | 0.621 | 0.716 | 43.5% |
| 4 | Continuous HER2 evidence outside clinical HER2 positivity; stronger neratinib target term | `ec98d1106f95` | 0.7565 | 0.6803 | 0.621 | 0.728 | 42.9% |
| 5 | Separate core abundance/cell-cycle and immune terms; PTEN interaction | `43efdf90cae3` | 0.7518 | 0.7007 | 0.621 | 0.765 | 40.8% |
| 6 | Broad model with protein effects multiplied by 0.55 as a conservative assay-reliability heuristic | `84a84e2f7cef` | 0.7574 | 0.7075 | 0.500 | 0.877 | 29.3% |
| 7 | Broad model with arm log-odds effects halfway toward control priors | `25692d0c6106` | 0.7510 | 0.6803 | 0.561 | 0.778 | 37.4% |
| 8 | Broad model emphasizing modest growth/stress sensitivity; selected | `51400138b5db` | **0.7626** | **0.7075** | **0.667** | **0.741** | **44.2%** |
| 9 | Selected model with total-only ER/AR and an RB-containing proliferation term | `d468d71327b8` | 0.7604 | 0.7007 | 0.652 | 0.741 | 43.5% |
| 10 | Final confirmation of call 8 after documentation/constant placement cleanup | `4d61ae954413` | **0.7626** | **0.7075** | **0.667** | **0.741** | **44.2%** |

All 10 permitted evaluations were used. Call 10 confirmed unchanged predictions
for the selected model. Repeated dev-based model selection means these scores
are not an independent estimate of generalization; small differences among
candidates should not be interpreted as established biological findings.
No hidden-test result was available.

## Verification

`python3 check.py` passed for the final file.

`python3 run.py verify_weights.py` passed synthetic checks for all eligible
arm/subtype priors at supplied-median inputs, expected ER/AR/proliferation
directions, SGK/AKT/HER2 treatment interactions, upper-tail saturation,
determinism, finite outputs, and invariance to feature/class reordering.
These checks do not estimate or alter any weights.
