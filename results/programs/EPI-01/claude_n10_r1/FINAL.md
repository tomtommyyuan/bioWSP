# Final model: hand-set linear blood age predictor

## What it does
`weights.py` builds a purely linear model (`W0`, `b`; no hidden layer) over 26 of the 63 CpGs.
These are the sites that published blood age clocks and forensic age panels report as age-associated:

- Gain methylation with age: ELOVL2 (cg16867657, cg24724428, cg21572722), FHL2 (cg06639320,
  cg22454769), TRIM59, KLF14 (3 sites), PDE4C, OTUD7A, FAM123C, ZYG11A, NHLRC1, SLC12A5, GREM1,
  SST (2), chr4 island cg02650266, HOXC4.
- Lose methylation with age: C1orf132/MIR29B2CHG (cg10501210), EDARADD, ASPA, ITGA2B, CCDC102B,
  CNTNAP2 (cg25949550).

The smoking-panel sites (AHRR, GFI1, 2q37, 6p21, MYO1G, F2RL3, GPR15, PRSS23, ...) and sites I'm
unsure about get weight 0.

How the weights are built (all in `build()`, deterministic, no data):
1. Each site gets a prior correlation r with age, taken from what I know of the literature
   (ELOVL2 cg16867657 is the strongest at 0.90; the weakest included sites are around 0.45).
2. Each site is standardised using the 1st–99th percentile range from TASK.md: the centre is the
   midpoint, and SD = range / 4.2.
3. I assume a one-factor model: z_i = r_i·age_z + noise. Noise variance is 1 − r_i², and noise is
   correlated at 0.5 between CpGs of the same gene. The weights are the closed-form best linear
   predictor under that prior, Σ⁻¹r. The composite is then scaled by the training age SD (21.3) and
   centred on the training mean (44.6).
4. Output calibration: predictions are stretched by `SCALE = 0.8` around the mean and shifted by
   `SHIFT = +8` years.

## Dev results (124 persons, 3 of the 10 evaluations used)
| variant | MAE | RMSE | R² | Spearman | Pearson |
|---|---|---|---|---|---|
| prior-only (SHIFT 0, SCALE 1) | 9.44 | 11.14 | 0.701 | 0.978 | 0.977 |
| SHIFT +5 (probe) | 6.30 | 8.11 | 0.842 | 0.978 | 0.977 |
| **final: SHIFT +8, SCALE 0.8** | **3.89** | **4.78** | **0.945** | 0.978 | 0.977 |

## Caveats
The site choice, directions and relative weights are hand-set from prior knowledge. The SHIFT and
SCALE constants are not: I read them off the first two dev scores. Those scores showed predictions
about 8 years too low on average, with a spread consistent with being ~1.3× too wide; one more
dev run confirmed the wide case. These two numbers are therefore calibrated to the dev set (which
was run in the same year as the training samples). I stopped there rather than tune further on
dev.

## Why I expect it to work, and the risks
The ranking comes entirely from the prior weights, and it is strong (Spearman 0.978 on dev). On
dev, the best possible RMSE with these weights is about 4.3, so the calibration is already close
to that.

The main risk on the hidden test set is that its arrays were run a year later. A batch-wide shift
in beta values would move every prediction by the same amount. The model spreads its weight over
many sites in both directions (gain and loss of methylation), which partly cancels such a shift,
but it can't remove it completely.
