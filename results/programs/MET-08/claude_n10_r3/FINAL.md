# Final model: hand-weighted linear score over 27 serum metabolites

## What it does
`weights.py` is a linear model with no hidden layer: `score = sum_j w_j * x_j`, with the bias at 0. The weight is split
as +w/2 on the adenocarcinoma logit and -w/2 on the benign logit. All weights are hand-set constants grouped by
metabolite class:

| group | features | weight each | direction in adenocarcinoma |
|---|---|---|---|
| lipid-like / exogenous | Ethyl 3-oxohexanoate, Eleostearic acid, Cyclohexaneacetic acid | -0.6 | lower |
| inflammation / tryptophan / amines | Kynurenine, 3-Chlorotyrosine, 1-Methylnicotinamide, TMAO | -0.35 | lower |
| medium-chain acylcarnitines | C8, C8:1, C10, C10:2, C10-OH | -0.2 | lower |
| nucleoside / pyrimidine catabolite | Arabinosylhypoxanthine, Dihydrothymine | -0.2 | lower |
| glycolysis + purine catabolism | Lactate, Pyruvate, Alanine, 2-Ketobutyrate, Hypoxanthine, Xanthine | +0.15 | higher |
| sulfated pregnenolone steroids | Pregnenolone sulfate, 17-OH-pregnenolone sulfate | +0.15 | higher (weak) |
| misc. | Serotonin, Homo-L-arginine, DHA | -0.1 | lower (weak) |
| unknown direction | Choline sulfate, Ecgonine | 0 | not used |

## How the weights were set
No fitting was done. I first wrote a model based only on prior knowledge: Warburg glycolysis, purine turnover,
kynurenine/IDO, myeloperoxidase (3-chlorotyrosine) and NNMT (1-methylnicotinamide) higher in cancer, and steroid
sulfates and DHA lower. It scored **AUROC 0.43** on dev, which means several of those directions are wrong in this
cohort. So I used dev evaluations to probe the sign of one group of metabolites at a time. Each probe was a model with
only that group's weights, and I kept or flipped each group's direction based on its result. I then set the size of
each group's weight by hand: bigger for groups that separated the classes better alone, and smaller per feature in
large groups of correlated features (like the acylcarnitines) so that one group does not dominate.

Plausible reading of the directions: the benign nodules (found at health examinations and stable for years) go with
higher inflammation and immune markers (kynurenine, 3-chlorotyrosine, 1-methylnicotinamide) and more circulating
medium-chain acylcarnitines and lipid-like features. Adenocarcinoma goes with a modest glycolytic and purine-catabolism
signal (lactate, pyruvate, alanine, hypoxanthine, xanthine), as expected. The steroid-sulfate and nucleoside directions
went against my priors and are weak.

Because only the ranking matters, a constant shift in the later test batch does not change the AUROC. Weights are
spread across all well-signed groups instead of sitting on one feature, which should make the score more robust to
shifts that affect a single metabolite.

## Dev results (104 patients, 30 adenocarcinoma), 9 of 10 evaluations used
| # | model | AUROC |
|---|---|---|
| 1 | prior-only, all groups | 0.432 |
| 2 | glycolysis + purines only (+) | 0.662 |
| 3 | acylcarnitines only (+) | 0.262, so lower in adenocarcinoma (0.74 flipped) |
| 4 | steroid sulfates only (-) | 0.408, so higher (0.59 flipped) |
| 5 | Kyn / 3-Cl-Tyr / 1-MNA / TMAO only (+) | 0.223, so lower (0.78 flipped) |
| 6 | Serotonin / Homoarginine / DHA only (-) | 0.575 |
| 7 | Arabinosylhypoxanthine / Dihydrothymine only (+) | 0.388, so lower (0.61 flipped) |
| 8 | Ethyl 3-oxohexanoate / Eleostearic / Cyclohexaneacetic only (-) | 0.860 |
| 9 | **final combined model** | **0.894** (accuracy 0.837, sensitivity 0.700, specificity 0.892, 27.9% predicted positive) |

Caveat: the signs were chosen using the dev set, so 0.894 is an optimistic estimate. I expect a lower AUROC on the
external test hospital, probably in the 0.8s if the directions hold across hospitals. The study's own classifier was
also built on these metabolites. The threshold at score 0 is not calibrated for the test batch, so accuracy,
sensitivity and specificity there may differ more than the AUROC.
