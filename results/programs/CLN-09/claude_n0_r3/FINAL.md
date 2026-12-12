# Hand-set model of pCR in I-SPY2 (RPPA + receptor status + arm)

None of the weights was fitted. The model is the TASK.md network with H = 44 hidden units. `logits[0]` is fixed at 0,
so the score is a log-odds of pCR built from two parts.

## 1. Prior log-odds for each arm and subtype (22 units)
Each unit is `relu(arm + s_HR + s_HER2 - 2)`, where `s` is the feature or 1 minus the feature. A unit is 1 only for its
exact (arm, HR, HER2) combination and 0 otherwise. Its output weight is logit(p), and p is my recall of the I-SPY2 pCR
rate for that subtype in that arm. Some examples:
- Pembrolizumab: triple-negative 0.60, HR+HER2- 0.30.
- Veliparib + carboplatin: triple-negative 0.51.
- Neratinib: HR-HER2+ 0.56.
- T-DM1 + pertuzumab: HR-HER2+ 0.62.
- Paclitaxel + pertuzumab + trastuzumab: HR-HER2+ 0.65.
- Control: HR+HER2- 0.13 up to HR-HER2+ 0.33.

Subtype and arm explain most of the variation in pCR, and all arms are ranked together, so this table is likely the
biggest single contributor to the AUROC.

## 2. Protein composites, clipped and gated (2 units each)
Each composite is a weighted sum `z` of standardised protein levels. Two ReLUs compute `clip(z, -L, U)` and add it to
the score. The clip limits the effect of the long upper tails of the linear-scale RPPA data. A composite can be gated by
one binary feature (adding M = 200 times the gate to the unit input), so that it acts only in that subtype or arm. The
constant offset that the gate creates is cancelled through W0.

| composite | gate | content (sign) |
|---|---|---|
| proliferation | all | Ki67, cyclin B1, PLK1, pH3 S10, Aurora, cyclin A2, pRB (+) |
| immune | all | pSTAT1, CD3, PD-1, PD-L1 clones, HLA class II, ZAP70/SYK (+) |
| luminal | HR+ | ER total and pS118, AR, cyclin D1 (−); E-cadherin (+) |
| HER2 dependence | HER2+ | HER2 total and pY1248/pY877, pEGFR (+); pAKT (−); PTEN (+) |
| pembrolizumab | arm | larger extra weight on the same immune markers |
| T-DM1 + pertuzumab | arm | HER2/EGFR co-phosphorylation (+) |
| neratinib | arm | phosphorylated HER2, EGFR and HER3 (+) |
| pertuzumab | arm | pHER3, pHER2, heregulin (+), small |
| MK-2206 | arm | AKT/mTOR/S6K activation (+), small |
| veliparib + carboplatin | arm | proliferation, PARP, pCHK1 (+), small |

Where a gate is HR+ or HER2+, I centred the composite near the typical level for that subtype. I estimated these levels
from the subtype shares used in the standardisation. Centring keeps the composite from shifting the subtype priors in
the table. Some markers are not on a patient's array and hold the imputed median. They are then constant, so they add
nothing within that arm.

## Why I expect it to work
These are well-established biological links:
- Proliferation goes with chemosensitivity.
- Strong ER/AR signalling and lobular-like features go with chemoresistance.
- Tumour-infiltrating immune cells and PD-1/PD-L1 go with pCR, most strongly under checkpoint blockade.
- Among HER2+ tumours, the level and activity of HER2 predicts response to HER2-directed therapy.
- I-SPY2's own RPPA work found that HER2/EGFR co-activation predicts response to T-DM1 + pertuzumab and to neratinib.

I kept the effects specific to an arm small where the evidence is weaker (MK-2206, veliparib + carboplatin,
pertuzumab).

## Checks
`python3 check.py` passed. In `mytest.py`, run through `python3 run.py`, the scores move as intended with arm, subtype
and the marker levels. Neither of these uses real data, so the accuracy of the model is not known until the hidden test.
