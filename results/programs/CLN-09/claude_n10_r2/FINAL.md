# Hand-set model of pCR in I-SPY2 (RPPA + receptor status + arm)

## What the model does
`score = logit(pCR)`, built from a hidden ReLU layer (H = 50). `W0` is all zeros; nothing was fitted.

1. **Table by arm × receptor subtype (24 hidden units).** Each unit is
   `relu(arm_k + [HR or 1−HR] + [HER2 or 1−HER2] − 2)`. It is 1 for exactly one (arm, HR, HER2) cell, and its output
   weight is the logit of a rough pCR rate for that cell, taken from what I know of I-SPY2's published results. For
   example: paclitaxel control HR+HER2− 15%, TNBC 26%, HR−HER2+ 33%; VC TNBC 51%; pembrolizumab TNBC 60% and
   HR+HER2− 30%; neratinib HR−HER2+ 56%; pertuzumab+trastuzumab HR−HER2+ 68% and HR+HER2+ 40%; T-DM1/pertuzumab
   64% and 45%. Rates are lower for HR+ than HR− and for HER2-negative patients in the HER2-targeted arms.
2. **Protein composites with gates and clamps (26 units, in pairs).** Each composite is a weighted mean of related
   endpoints. It is centred on a rough mean for the subgroup and clamped (two ReLUs), so the long upper tails of the
   linear-scale RPPA data can't dominate. A gate (`BIG·(gate−1)` in the pre-activation) turns it on only for the
   arm or subtype where it applies:
   - Proliferation (Ki67, cyclins A2/B1, pPLK1, pAurora, pH3 S10): + (0.45 per unit in HR+, 0.30 in HR−).
   - Estrogen receptor α total, in HR+: − (−0.45). Luminal tumours with strong ER signalling respond less to chemotherapy.
   - HER2/EGFR activation (HER2 total, pHER2 Y1248/Y877, pEGFR Y1173/Y1068, pHER3), in HER2+: + (0.40). There is an
     extra +0.20 in the neratinib, pertuzumab and T-DM1/pertuzumab arms, where HER2–EGFR co-activation has been
     reported to predict response.
   - Immune (CD3ε/ζ, HLA class II, PD-1, PD-L1 clones, pZAP70/SYK, pSTAT1): + (0.30 in every arm, plus 0.40 more in
     the pembrolizumab arm).
   - Small terms based on the drug's mechanism: DNA-damage-response markers for veliparib/carboplatin (+0.2),
     AKT/mTOR activation for MK-2206 (+0.1), TIE2/VEGFR2 for AMG-386 (+0.1), androgen receptor in HR− tumours
     (−0.3, the luminal-androgen-receptor subtype responds poorly).
   - The constant each clamp adds is subtracted back in the cell table, so the cell rates hold for a patient with
     average protein levels.

## Why I expect it to work
Most of what is predictable here is the arm × subtype mix: the pCR rate ranges from about 10% to 70% across cells.
Within a cell, tumours that proliferate fast, are ER-low, have strongly active HER2 (in HER2+ patients) or are
immune-rich are the most consistently reported predictors of pCR after taxane/anthracycline treatment. The model
only adds each of these where it should apply, at moderate effect sizes.

## Dev results (147 patients, 66 pCR)
| version | AUROC | accuracy | sensitivity | specificity | predicted pCR |
|---|---|---|---|---|---|
| **final (protein weights × 1.0)** | **0.777** | 0.640 | 0.318 | 0.901 | 19.7% |
| table only (protein weights × 0) | 0.736 | 0.633 | 0.258 | 0.938 | 15.0% |
| protein weights × 1.5 | 0.763 | 0.653 | 0.364 | 0.889 | 22.4% |

The final model is the first version I wrote, before looking at any dev score. The two other runs were checks that
the protein part helps; I changed nothing based on them. I used 3 of the 10 dev evaluations. The dev set has a
higher pCR rate (45%) than training (32%). Because the scores are set to training-level rates, few patients cross
score > 0, which explains the low sensitivity. This doesn't affect AUROC.
