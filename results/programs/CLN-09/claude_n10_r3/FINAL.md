# Hand-set model of pCR in I-SPY2 (RPPA + receptor status + arm)

No weight was fitted. Every number is a constant written in `weights.py`, set from published I-SPY2 results and from
breast cancer biology. The model has one hidden layer with H = 63 units. The score is the log-odds of pCR, and only
`logits[1]` (pCR) is non-zero.

## What it does
1. **Starting log-odds for each subtype × arm cell (32 hidden units).** Each unit is an exact 0/1 indicator of one
   (HR, HER2, arm) combination, for example `relu(HR - HER2 + arm - 1)` for HR+HER2-. Its output weight is the logit of
   the pCR rate I recall from the I-SPY2 report for that arm and subtype. Examples: paclitaxel control in TNBC 0.24 and
   in HR+HER2- 0.14; pembrolizumab in TNBC 0.60 and in HR+HER2- 0.30; veliparib + carboplatin in TNBC 0.51; neratinib in
   HR-HER2+ 0.56; MK-2206 in TNBC 0.40 and in HR-HER2+ 0.48; THP in HR-HER2+ 0.70 and in HR+HER2+ 0.45; T-DM1 +
   pertuzumab 0.64 and 0.45. Cells for arms that were not open to a subtype get placeholder values and are never used.
   This part carries most of the ranking: HR-negative tumours, HER2-targeted arms and the arms that graduated in a
   subtype score higher.
2. **Protein terms for every patient (19 features, each capped at +3 s.d.).** The cap is built as
   `w·x − w·relu(x − 3)`, so that one spot in the long upper tail cannot dominate the score. The terms are:
   - proliferation and mitosis (Ki67, cyclins B1/A2, pPLK1, pH3 S10, pAurora): positive, because chemotherapy works on
     dividing cells;
   - luminal biology (ERα total and pS118, AR, cyclin D1): negative;
   - immune activation (pSTAT1, HLA-DR, CD3, PD-1, PD-L1): positive, because immune infiltration predicts pCR;
   - apoptosis readiness (cleaved caspase-7, cleaved PARP): weakly positive.
3. **Protein terms for one context only (pairs of gated hidden units).** The pair `relu(L·x + D + C·(gate−1)) −
   D·gate` equals exactly `L·x` inside the context and 0 outside it. The contexts are:
   - pembrolizumab arm: a stronger immune and PD-1/PD-L1 term;
   - any HER2+ patient: HER2 total, pY1248 and pY877, pHER3 and pSHC (dependence on HER2 signalling);
   - T-DM1 + pertuzumab: phosphorylated EGFR, since HER2–EGFR co-activation is the response marker reported for this
     arm;
   - neratinib: pHER2, pEGFR and pHER3;
   - MK-2206: pAKT up and PTEN down;
   - veliparib + carboplatin: DNA damage and replication stress markers (γH2AX, pCHK1, pCHK2, pH3).

I checked the construction on inputs I built myself (`mytest.py`, run with `run.py`). It reproduces the prior table
exactly, the gated terms act only in their context, and the cap works.

## Dev results (`eval_dev.py`, 2 of the 10 runs used)
| run | model | AUROC | accuracy | sensitivity | specificity | predicted pCR |
|---|---|---|---|---|---|---|
| 1 | full model (final) | **0.7731** | 0.680 | 0.409 | 0.901 | 23.8% |
| 2 | ablation: subtype × arm priors only | 0.7369 | 0.633 | 0.258 | 0.938 | 15.0% |

The protein terms add about 0.04 AUROC on dev. I made no changes to the weights based on these results, to avoid
fitting to 147 patients. The final `weights.py` only adds a `USE_PROTEINS = True` switch, used for the ablation, so its
file hash differs from run 1. The weights are the same as in run 1: `check.py` reports the same structure, non-zero
counts and synthetic logits.

Sensitivity is low at the 0 threshold because the dev set has a higher pCR rate (45%) than the training set (32%) the
priors resemble. AUROC does not depend on the threshold.
