# Final model: early gastric cancer vs other, 12-metabolite serum panel

## What the model does
A linear model (no hidden layer). The score is minus a weighted sum of the 12 standardized
log-concentrations:

    score = -(0.8*(Azelaic acid + Traumatic acid + Niacinamide)
              + 0.4*(Taurine + Phenylacetylglutamine + 9,12,13-TODEA + 12-HETE + MEHP
                     + Hypoxanthine + Sphingosine + 5'-Methylthioadenosine + Glycyl-Phenylalanine))

(Each class logit gets half of this, with opposite signs.) The bias is 0. Lower overall levels
of the panel push toward `early_gastric_cancer`.

## How I got here, and why I expect it to generalize
- My first model used literature priors for each metabolite's direction. Most were cancer-up
  (MTA, 12-HETE, sphingosine, hypoxanthine and others), with niacinamide and azelaic acid down. It scored
  **AUROC 0.257** on dev, so those priors were mostly backwards for this comparison. Here the
  negative class mixes healthy, benign *and advanced* cancer participants.
- I then scored three groups of metabolites (all with the same positive weight) to get the
  direction of each group. I did not test single metabolites, to keep dev-driven choices coarse:
  - TODEA, 12-HETE, MEHP, Gly-Phe (the right-skewed ones): AUROC 0.240
  - Taurine, PAGln, Hypoxanthine, Sphingosine, MTA: AUROC 0.285
  - Azelaic acid, Traumatic acid, Niacinamide: AUROC 0.207
  
  All three groups are **lower in early gastric cancer** than in the pooled other groups.
- All 12 with equal negative weights: **AUROC 0.798**. Adding hinge units that give extra
  penalty to any raised metabolite (H=12, threshold +0.5 SD): 0.793, so no gain. I dropped them.
- Doubling the weight of the strongest group (azelaic acid, traumatic acid, niacinamide): **AUROC 0.806**
  (accuracy 0.765, sensitivity 0.792, specificity 0.740, 52% predicted positive). This is the final model.
  The gain over equal weights is within dev-set noise (98 items).

The model uses only signs taken from a few coarse group-level dev checks and two weight levels.
That leaves little room for overfitting, and an equally weighted sign score usually transfers
well to an external cohort. A caveat is that "all panel metabolites lower in EGC" may partly reflect how
the samples were collected or processed. If the external cohort was handled differently, performance may drop.

## Dev evaluations used: 7 of 10
| # | model | AUROC |
|---|---|---|
| 1 | literature-prior signs | 0.257 |
| 2 | +right-skewed group only | 0.240 |
| 3 | +taurine/PAGln/hypoxanthine/sphingosine/MTA only | 0.285 |
| 4 | +azelaic/traumatic/niacinamide only | 0.207 |
| 5 | all 12 negative, equal weights | 0.798 |
| 6 | 5 with milder linear weights + per-metabolite hinge penalty | 0.793 |
| 7 | all negative, 3 strongest doubled (final) | 0.806 |
