# Hand-written pCR model (I-SPY2, RPPA + receptor status + arm)

All weights are set by hand in `weights.py`; nothing was fitted. Score = log-odds of pCR (the no_pCR row is zero).
The hidden layer has 38 ReLU units, used for two things: interactions between indicators, and clipping.

## Parts
1. **Prior for each arm and subtype (24 units).** Each unit fires only for one (arm, HR, HER2) cell, using
   `relu(arm ± HR ± HER2 − k)`. Its output weight is the logit of the pCR rate I expect for that cell, based on
   published I-SPY2 results. For example: control paclitaxel ± trastuzumab gives 13–30%; veliparib + carboplatin
   in TNBC 50%; pembrolizumab 60% in TNBC and 30% in HR+HER2−; neratinib in HR−HER2+ 55%; THP 68% and 42% by HR;
   T-DM1 + pertuzumab 64% and 45%. HR− and HER2-targeted cells rank highest, and HR+HER2− cells rank lowest.
2. **Protein modules.** Each module is a weighted mean of related endpoints, clipped to [−2, 2] with two ReLU
   units so that the long upper tails of the linear-scale RPPA values can't dominate.
   - Proliferation (+0.55): Ki67, cyclins B1 and A2, pPLK1, pH3 S10, pAurora, survivin, pCHK1. Chemotherapy works
     best in tumours that are dividing fast.
   - Luminal (−0.45): total and pS118 ERα, total and pS650 AR, cyclin D1, IGFBP5, IGF1R. Strong ER/AR signalling
     goes with resistance to chemotherapy, even within the HR+ group.
   - Immune (+0.45 in every arm, plus 0.5 more in the pembrolizumab arm through a gated unit): CD3ε/ζ,
     pZAP70/SYK, HLA class II, PD-L1 (5 clones), PD-1, pSTAT1. TILs and interferon signalling predict pCR, most of
     all with a checkpoint inhibitor. pSTAT1 is on all three arrays, so it carries the signal in arms run on
     arrays 1 and 2.
   - HER2 pathway activation (+0.5, only when HER2 = 1, centred at 1.0, clipped): total and phosphorylated HER2
     (Y1248, Y877), pEGFR, pHER3, pSHC. In HER2+ tumours, which all got HER2-targeted drugs, stronger HER2/EGFR
     signalling predicts response (the published I-SPY2 RPPA results for neratinib and T-DM1/P).

## Dev results (147 patients, 66 pCR)
| model | AUROC | accuracy | sensitivity | specificity | predicted pCR |
|---|---|---|---|---|---|
| final model (`weights.py`) | **0.762** | 0.633 | 0.318 | 0.889 | 20.4% |
| ablation: priors only, protein terms off | 0.736 | 0.592 | 0.152 | 0.951 | 9.5% |

I used 2 of the 10 dev evaluations. The final file is numerically the same as the first one I evaluated: the
code now has a `PROT` scale switch, and it is set to 1. I didn't tune any weights on dev. The protein modules
added about 0.026 AUROC over the priors alone. Sensitivity is low at the cutoff score > 0 because the priors are
set to the trial's overall pCR rates (32% in training), and dev has more pCRs (45%). That shift doesn't affect
AUROC, which only depends on ranking.
