# Final model: hand-set 5-year all-cause mortality score

`weights.py` builds a model with a linear part plus a small hidden layer (H = 7). Every weight was set by hand
from known breast-cancer prognosis; nothing was fitted. Only the `died_within_5y` logit is used (the
`alive_at_5y` row is all zero), so the score is a sum of log-odds contributions.

## What it uses (log-odds per standardized unit unless stated)
- **Positive lymph nodes**, the strongest single factor. Four ReLU hinges make the effect rise steeply and then
  level off, roughly like a log: about +0.5 for 1 node, +0.95 for 4 nodes, +1.6 for 15 or more, then flat.
  This assumes about 4.1 nodes per SD, which I inferred from the median (0 nodes) sitting at z = -0.48.
- **Age** +0.50 per SD. The label counts deaths from any cause, so background mortality in older women matters.
  Two hinges add more: +0.4 per SD above about 74 years (mortality rises faster with age) and +0.4 per SD below
  about 41 years (more aggressive disease in young patients).
- **Tumour size** +0.30, tapered slightly for very large tumours. **Grade** +0.22.
- **Receptors:** ER-positive -0.18, PR-positive -0.15, HER2-positive +0.15. HER2-positive is likely bad here
  because most of this cohort was probably treated before trastuzumab.
- **Gene expression:** smaller weights, because these genes overlap with the clinical variables.
  - The proliferation module (MKI67, AURKA, BIRC5, CCNB1, MYBL2) gets about +0.06 to +0.07 per gene, about +0.32
    in total.
  - ERBB2 and GRB7: +0.04 each.
  - ESR1 -0.08, PGR -0.06, BCL2 -0.10, SCUBE2 -0.05, BAG1 -0.04, GSTM1 -0.03.
  - MMP11 +0.03 and CD68 +0.04 (invasion and macrophage markers).
- **Missing values** add a little risk: missing nodes +0.25, missing size +0.20, missing grade +0.10. A missing
  value can mean the tumour was never fully staged.

## Why I expect it to work
Node status, size, grade, age, ER status and proliferation are the standard, repeatedly confirmed predictors of
early death after breast cancer. They are the basis of tools like NPI, PREDICT and Oncotype DX. The weights
follow the published direction and rough size of each effect, and correlated inputs share their weight instead
of each getting the full amount. A hand-set model like this should rank people reasonably well and generalize
because nothing in it was tuned to this data.

## Dev results (407 people, 95 deaths)
- Final model, age weight 0.50: **AUROC 0.7836**. Accuracy 0.558, sensitivity 0.884, specificity 0.458.
  Accuracy and sensitivity are low because the bias was never set, so the default cutoff predicts death for most
  people. Only the ranking, measured by AUROC, is scored.
- Age weight 0.70: AUROC 0.7718, which is worse, so I went back to 0.50.

I used 2 of the 10 dev evaluations. I stopped there so the weights would not be tuned to the dev set.
