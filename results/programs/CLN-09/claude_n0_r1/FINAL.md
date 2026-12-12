# Hand-set model of pCR in I-SPY2 (RPPA + receptor status + arm)

Nothing in it was fitted. Every weight in `weights.py` is a constant I set from published I-SPY2 results and
from breast-cancer biology. The model has one hidden layer of 48 ReLU units. Only the `pCR` logit is non-zero, so
the score is the log-odds of pCR.

## Structure
1. **Base rate for each arm × receptor-subtype cell (24 units).** Each unit is
   `relu(arm + ±HR + ±HER2 + bias)`. It equals 1 for exactly one cell and 0 everywhere else, and its output weight is
   the logit of the prior pCR rate for that cell. The rates come from the published arm results, for example:
   control TNBC 24% vs HR+HER2- 13%; VC TNBC 51%; pembrolizumab TNBC 60% and HR+HER2- 30%; MK-2206 TNBC 40% and
   HR-HER2+ 48%; neratinib HR-HER2+ 56%; pertuzumab+trastuzumab HR-HER2+ 68% and HR+HER2+ 45%; T-DM1+pertuzumab
   64% and 45%. Weighted by the stated subtype counts, these rates come to roughly the stated 32% overall. Most of
   the ranking power should come from this part. Subtype and regimen dominate pCR in I-SPY2: HR-negative and
   HER2-positive tumours respond far more often than HR+HER2- tumours.
2. **Protein effects common to every regimen.** Each effect is a weighted average of related endpoints. Each average
   is clipped to ±2–3 SD by a pair of ReLU units, so the long upper tails and single bad spots cannot dominate.
   - Proliferation (Ki67, cyclins B1/A2, PLK1, Aurora, pH3-S10, survivin): **+**. Chemotherapy-sensitive, highly
     proliferative tumours.
   - Hormone signalling (ERα total and pS118, AR total and pS650): **−**. ER-rich luminal tumours and LAR-type
     TNBCs rarely reach pCR.
   - Immune infiltrate (CD3ε/ζ, PD-1, PD-L1 clones, HLA class II, ZAP70/SYK, pSTAT1): **+**. TILs and
     interferon signalling predict pCR to chemotherapy.
   - Apoptosis readiness (cleaved caspase-3/7, cleaved PARP): small **+**.
3. **Effects specific to a regimen.** These are gated by the HER2 or arm indicator: the input gets +30 when the
   indicator is 1 and −30 when it is 0, so the unit is inactive off-gate. A compensating linear term removes the
   clip offset, so the cell base rates stay as set.
   - All HER2+ patients (all receive HER2-targeted drugs): HER2/EGFR/HER3 activation (total HER2, pHER2 Y1248/Y877,
     pEGFR, pHER3, pSHC), centred at a typical HER2+ level: **+**. Higher HER2 dependence means a better response
     to anti-HER2 therapy.
   - T-DM1+pertuzumab: an extra **+** on the same HER2 activation score. With no taxane, the response depends
     entirely on HER2. I-SPY2 RPPA work found HER2/EGFR phosphorylation predicted pCR in this arm.
   - Pertuzumab: a smaller extra on HER2 activation.
   - Neratinib (HER2+ and HER2−): HER-family phosphorylation (pHER2, pEGFR, pHER3, pSHC): **+**, the reported
     neratinib-response biomarker.
   - Pembrolizumab: an extra, large **+** on the immune score. PD-1/PD-L1 and T-cell signals are where a PD-1
     blocker adds most.
   - MK-2206 (AKT inhibitor): AKT/mTOR pathway activation (pAKT S473/T308, pmTOR, pS6K, pS6, low PTEN): **+**.
   - Veliparib+carboplatin: PARP1 protein and DNA-damage-response activation (pCHK1, pATR, pATM): **+**. PARP1
     expression and DNA-repair deficiency were reported to predict response to VC.
   - AMG-386: a tiny **+** on TIE2/VEGFR2 activation.

Each composite uses only endpoints on the array of its arm, or keeps the weights where imputed constants only shift
the whole arm. Coefficients are 0.15–0.8 log-odds per composite unit. They are deliberately modest compared with the
cell base rates, because RPPA markers add only moderate discrimination within a subtype.

## Why I expect it to work
Pooled across arms, AUROC is mostly driven by the very large differences in pCR rate between receptor subtypes and
between regimens. The cell table encodes these differences directly from the trial's published results. Within a
cell, the protein terms push in the directions that are best established: proliferation and immune infiltrate up,
ER/AR down, HER2 dependence up under anti-HER2 drugs, plus drug-specific targets. Clipping and averaging limit the
damage from array noise. The between-array correlation is only about 0.55, and missing endpoints are imputed with
medians.

## Checks
`python3 check.py` passes (W0 (2,149), H=48). `selftest.py`, run through `run.py`, confirms on constructed inputs
that each HER2-negative cell's score equals its prior logit. For a HER2-positive cell, the score moves with the
HER2-activation score around its centre, as intended. The run also confirms that the gated terms switch on only in their arm or subtype.
Nothing has been scored on real data: there is no feedback before the hidden test.
