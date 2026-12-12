# Hand-set pCR model for I-SPY2 (RPPA + receptor status + arm)

`weights.py` builds a model with one hidden layer (H = 57). Every weight was set by hand, with no fitting. All of
the signal goes into `logits[1]`, so the score is the log-odds of pCR.

## What the model does
1. **Starting log-odds for each arm and receptor subtype (24 hidden units).** For each open (arm, subtype) cell,
   one unit `relu(arm + a*HR + b*HER2 + c)` equals 1 in that cell and 0 everywhere else. Its output weight is the
   log-odds of the pCR rate I recall from I-SPY2 reports. Examples: control HR+HER2- 14%, triple-negative (TN)
   26%, HR-HER2+ 30%; VC in TN 51%; pembrolizumab in TN 60% and in HR+HER2- 30%; neratinib in HR-HER2+ 56%;
   pertuzumab and T-DM1/P in HR-HER2+ about 63-65% and in HR+HER2+ 40-45%. Subtype and arm explain most of the
   variation in pCR, so this table carries most of the ranking.
2. **Protein signatures that adjust the score within a cell.** Each signature is a weighted mean of endpoints,
   each centred on its median from the table. A missing value is imputed as that median, so it adds 0, and arrays
   that lack an endpoint add no offset. Pairs of ReLUs clip each signature, because the values are linear
   intensities with long upper tails.
   - Proliferation (Ki67, cyclins B1 and A2, pH3 S10, pAurora, pPLK1, pRB): weight +0.35, all patients. Fast
     proliferation predicts response to chemotherapy.
   - Immune (CD3, PD-1, PD-L1 from five antibodies, HLA class II, pSTAT1, pZAP70/SYK): weight +0.30 for all
     patients, plus +0.40 in the pembrolizumab arm. Immune infiltration is the strongest response marker in
     I-SPY2, above all for checkpoint blockade.
   - ER signalling (ERα total and pS118): weight -0.35, HR+ patients only. Strongly luminal tumours respond
     poorly.
   - HER2/EGFR activation (HER2 total and pY1248, EGFR pY1068 and pY1173, pHER3, pSHC): in HER2+ patients it
     enters as a concave, rising function, since HER2-addicted tumours respond to HER2 blockade. It gets an extra
     weight in the neratinib, pertuzumab and T-DM1/P arms, where the I-SPY2 RPPA studies reported pHER2 and pEGFR
     as predictors.
   - DNA-damage response (PARP, pCHK1, pCHK2, pATR, pATM, cleaved PARP): +0.20, VC arm only (veliparib with
     carboplatin).
   - AKT/mTOR activation (pAKT S473 and T308, pmTOR, pS6K, pS6, minus PTEN): +0.20, MK-2206 arm only (an AKT
     inhibitor).
3. **Small linear terms:** androgen receptor -0.10 (luminal-AR biology), cyclin D1 -0.10 (luminal), p53 total
   +0.05.

## Why I expect it to work
Receptor subtype and arm are the best-established predictors of pCR, and the cell table encodes them directly.
The protein terms add biology that is consistent within each subtype: proliferation, immune activity and, in
HER2+ tumours, HER2 pathway activation all raise pCR; luminal/ER drive lowers it. The effects are modest and
clipped, so a single outlying spot or a mismatch between arrays cannot overturn the subtype and arm baseline.

## Limits
- The cell rates come from memory of published results, not from these data.
- The arm-specific protein effects are weak priors.
- The immune endpoints exist only on array 3. Their median imputation makes them silent for patients on
  arrays 1 and 2.
- There was no data to validate on. The only checks are `check.py` and `test_cells.py`, which confirm the cell
  log-odds and the size and gating of each signature.
