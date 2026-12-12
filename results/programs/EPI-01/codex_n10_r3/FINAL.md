# Hand-written blood methylation age model

The final model is in `weights.py`. It uses 12 of the 63 CpGs and an 11-unit
ReLU layer. Every coefficient is specified by hand or calculated algebraically
from hand-written constants. `build(features, classes)` uses only numpy, is
deterministic, and performs no file access, network access, process execution,
training, regression, or optimization.

## Prediction

First construct a weighted average, `A`, of the following individual age
estimates. The shares sum to one; beta denotes the corresponding input value.

| CpG | Locus | Share | Individual age estimate, years |
|---|---|---:|---|
| cg16867657 | ELOVL2 | 0.2550 | Piecewise-linear approximation to `150 beta^2 - 10` |
| cg24724428 | ELOVL2 | 0.0425 | `210 beta - 4` |
| cg21572722 | ELOVL2 | 0.0425 | `310 beta - 84` |
| cg06639320 | FHL2 | 0.0850 | `200 beta - 45` |
| cg22454769 | FHL2 | 0.0850 | `150 beta - 24` |
| cg07553761 | TRIM59 | 0.1275 | `230 beta - 17` |
| cg17861230 | PDE4C | 0.0425 | `240 beta - 19` |
| cg14361627 | KLF14 | 0.0850 | `290 beta - 14` |
| cg10501210 | C1orf132 / MIR29B2C region | 0.0850 | `130 - 120 beta` |
| cg02228185 | ASPA | 0.0500 | `208 - 210 beta` |
| cg25809905 | ITGA2B | 0.0500 | `218 - 260 beta` |
| cg09809672 | EDARADD | 0.0500 | `160 - 200 beta` |

The final prediction is `44.6 + 1.20 * (A - 44.6)` years. The center, 44.6,
is the training age mean supplied in TASK.md. The hand-set 20% expansion
compensates for age-range compression when averaging noisy individual clocks.

The ELOVL2 interpolation knots are 0, .35, .40, .45, .50, .55, .60, .65,
.70, .75, .80, .85, and 1. Its initial segment enters W0, and changes in
segment slope enter W2 through ReLU hinges. Within its supplied .39--.80
beta range, interpolation changes the final prediction by at most about
0.029 years relative to the quadratic. No final age clipping is applied.
All other input features have zero influence.

## Rationale

ELOVL2, FHL2, TRIM59, KLF14, and PDE4C are established age-associated
hypermethylating loci. ELOVL2 receives the largest total share. Its convex
inverse curve allows methylation gains to slow with increasing age.
C1orf132, ASPA, ITGA2B, and EDARADD contribute complementary age-associated
hypomethylation. Combining loci can reduce individual-probe noise.

The linear clocks use round slopes and intercepts that map the supplied
site-specific beta ranges to approximately 15--90 years. These are heuristic
coefficients, not coefficients copied from a published clock. Features mainly
associated with smoking, such as AHRR, GFI1, and F2RL3, are excluded.

## Dev evaluations

All ten permitted evaluations were used, each on 124 persons. Aggregate dev
feedback was used to compare manually specified candidates; no sample-level
measurements, targets, residuals, or fitted coefficients were available.
Candidate 10 had the lowest observed MAE and is the final model.

| Call | Candidate | MAE, years | RMSE, years | R^2 | Spearman | Pearson |
|---|---|---:|---:|---:|---:|---:|
| 1 | ELOVL2 alone: `180 beta - 55` | 6.319 | 7.369 | 0.8693 | 0.9571 | 0.9535 |
| 2 | ELOVL2 alone: curved mapping | 5.144 | 6.961 | 0.8834 | 0.9571 | 0.9552 |
| 3 | Seven CpGs; primary ELOVL2 share .50 | 4.624 | 5.776 | 0.9197 | 0.9681 | 0.9663 |
| 4 | Nine CpGs; add KLF14 and C1orf132 | 4.453 | 5.511 | 0.9269 | 0.9718 | 0.9717 |
| 5 | Candidate 4 with narrower secondary age scales | 4.666 | 5.904 | 0.9161 | 0.9721 | 0.9715 |
| 6 | Candidate 4 with equal linear/curved primary mapping | 4.736 | 5.621 | 0.9240 | 0.9721 | 0.9714 |
| 7 | Nine CpGs; larger KLF14 and C1orf132 shares | 4.338 | 5.361 | 0.9308 | 0.9739 | 0.9752 |
| 8 | Twelve CpGs; add ASPA, ITGA2B, EDARADD | 4.725 | 5.693 | 0.9220 | 0.9775 | 0.9787 |
| 9 | Candidate 8 with 10% age-range expansion | 3.913 | 4.746 | 0.9458 | 0.9775 | 0.9787 |
| **10** | **Candidate 8 with 20% age-range expansion; final** | **3.373** | **4.235** | **0.9568** | **0.9775** | **0.9787** |

`dev_notes.md` records additional details needed to reconstruct the alternatives.
The final `python3 check.py` passed: W0 shape (1, 63), 12 nonzero entries,
and a hidden layer of size 11. Both the check and dev evaluation reported
weights.py SHA-256 prefix `87017c106ae2`.

These are dev results from the earlier array year. Performance on the hidden
test set from the later array year has not been measured, and dev-based model
selection can make the reported dev score optimistic.
