# Hand-written blood methylation age clock

## What the model does
A linear model (`W0 @ x + b`, no hidden layer) built from 27 of the 63 CpGs. These are the sites that
the literature reports as age-associated in blood:

- **Gain methylation with age:** ELOVL2 (cg16867657, cg24724428, cg21572722), FHL2 (cg06639320,
  cg22454769), KLF14 (3 sites), TRIM59, FAM123C, OTUD7A, PDE4C, NHLRC1, ZYG11A, SLC12A5, SST (2 sites),
  GREM1, HOXC4, CNTNAP2 cg21322436.
- **Lose methylation with age:** EDARADD, C1orf132 (cg10501210), CCDC102B, ASPA, ITGA2B, ZNF423,
  CNTNAP2 cg25949550.

The smoking sites (AHRR, F2RL3, GPR15, 2q37, GFI1, MYO1G, 6p21 and others) get weight 0.

How the weights are built (all rules in `weights.py`, nothing fitted):
1. Each site gets a prior direction and |r| with age, from 0.35 to 0.90.
2. Each site is standardised from the TASK.md table: centre = midpoint of the 1–99% range. The SD is the
   range divided by a span that depends on r. A purely age-driven site spans about 3.5 SD, because ages
   are broadly and flatly spread. Pure noise spans 4.65 SD (normal). The two are mixed by r².
3. Sites of one gene are averaged into one group, so their shared errors are not counted twice.
4. Groups are combined with one-factor weights r/(1−r²). The sum is converted to years with the
   posterior-mean slope cov(S, age)/var(S). That slope comes from a one-factor model with 0.15 residual
   correlation between groups, then mean 44.6 and SD 21.3 are applied.
5. Two global calibration constants were chosen with the dev set: an intercept shift of +6.75 years and a
   slope multiplier of 0.93. Midpoint centring left predictions too low by about 8 years, and the
   predictions were a little too spread. **This is the only place the dev data shaped the model.** I chose
   the values by reasoning from the scores of a few variants, not with an optimiser, but they are still
   tuned on dev, so the dev score is somewhat optimistic.

## Why I expect it to work
ELOVL2, FHL2, KLF14, TRIM59, EDARADD, ASPA, PDE4C and C1orf132 are among the most replicated blood age
markers, and averaging many of them cancels much of their individual noise. Markers in both directions
also partly cancel a global methylation shift between array batches. That matters because the test
samples were run a year later than the training and dev samples.

The main risk is that batch shift. If it moves these sites unevenly, the intercept could be off by a
few years on the test set. The ranking (Spearman about 0.98) should carry over.

## Dev results (124 persons)
| step | MAE | RMSE | R² | Pearson |
|---|---|---|---|---|
| 1. first prior model (normal-span SD, no calibration) | 8.92 | 10.42 | 0.739 | 0.975 |
| 2. diagnostic: same model, +5 y offset | 5.73 | 7.42 | 0.868 | 0.975 |
| 3. r-dependent span SD + offset 6.75 | 3.78 | 4.91 | 0.942 | 0.975 |
| 4. + slope ×0.93 (**final**) | **3.70** | **4.60** | **0.949** | 0.975 |
| 5. tried: ReLU stretch above 65 y (rejected) | 3.82 | 4.80 | 0.945 | 0.974 |
| 6. final file re-scored | 3.70 | 4.60 | 0.949 | 0.975 (Spearman 0.978) |

`probe.py` is a helper I used to inspect the weights; the model does not use it.
