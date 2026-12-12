# Hand-written CCS model for tryptic peptide ions (timsTOF, N2)

## What the model does
`weights.py` builds `prediction = W0 @ x + b + W2 @ relu(W1 @ x + b1)` with H = 39 hidden units. None of the
weights were trained.

1. **Mass and charge curve (hidden layer).** For each charge z, the CCS is a smooth function of the neutral mass M:
   - 2+: `f2(M) = 0.94 * 400 * (M/1300)^0.51`. Doubly charged ions are compact. The exponent is below the 2/3 of a
     uniform sphere because the N2 collision radius adds a constant to the ion radius, so the CCS grows more slowly
     than the volume does.
   - 3+ and 4+: `f2(M) * r_z(M) * s_z` (before the 0.94 factor), with `r_z = a + 0.03 (M-1000)/1000`
     (a = 1.00 for 3+ and 1.02 for 4+), s3 = 1.05 and s4 = 1.08. Coulomb repulsion stretches the more highly charged
     ions, and more so as they get heavier and longer. A small, light 3+ ion stays near the 2+ curve.

   Each curve is turned into a piecewise-linear function with 13 ReLU hinges between 600 and 7000 Da. The hinges are
   gated by the charge indicator: `relu(mass + 20000*charge_is_z - 20000 - knot)` is zero unless the ion has charge z.
   Each curve's value at 600 Da goes into W0 as an intercept on `charge_is_z`.
2. **Composition (linear part).** At a fixed mass, bulky aliphatic residues (L, I, V) have a low density and raise
   the CCS, while dense polar or charged residues (D, E, N, Q, S, R, H) lower it. This follows the idea of intrinsic
   residue size parameters (Valentine & Clemmer). The terms are about ±1 to 3 Å² per residue, and they are centred on
   the average residue frequencies of human proteins so that a peptide of average composition adds nothing.

## Why I expect it to work
Mass and charge explain most of the variation in peptide CCS. The model reproduces the known pattern: one trend per
charge state, rising with mass in a concave way, with the higher charges above the lower ones at equal mass. Its
predicted ranges agree with the stated target statistics: 2+ ions run from about 280 to 800 Å², and heavy 4+ ions
reach about 1050 Å² near 5500 Da. The remaining error comes mostly from conformers within one charge state (compact
versus extended 3+ ions, for example), which 31 composition counts can only partly capture.

## Dev results (eval_dev.py, 22,230 ions)
The starting values came from what I know of the physics. I then used the dev scores to make a few manual
adjustments of whole curve parameters; nothing was fitted:

| # | change | MAE | RMSE | R² | Spearman | Pearson |
|---|---|---|---|---|---|---|
| 1 | first guess (2+ 400 Å² at 1300 Da, exponent 0.58, r slopes 0.05/0.045) | 31.27 | 40.75 | 0.867 | 0.963 | 0.939 |
| 2 | 2+ scale 0.94 | 23.12 | 35.48 | 0.899 | 0.980 | 0.952 |
| 3 | 3+/4+ scale 1.05/1.08 | 23.25 | 38.44 | 0.882 | 0.987 | 0.963 |
| 4 | exponent 0.54 | 20.47 | 33.00 | 0.913 | 0.987 | 0.964 |
| 5 | extension slopes 0.03/0.03 | 19.48 | 29.67 | 0.930 | 0.987 | 0.966 |
| 6 | composition terms ×2 (reverted) | 20.05 | 29.87 | 0.929 | 0.986 | 0.966 |
| 7 | **exponent 0.51 (final)** | **19.39** | **29.62** | **0.930** | **0.987** | **0.967** |
| 8 | 3+ scale 1.08 (reverted) | 19.99 | 31.57 | 0.920 | 0.988 | 0.961 |
| 9 | 3+ scale 1.02 (reverted) | 19.97 | 30.15 | 0.927 | 0.985 | 0.971 |

The final `weights.py` is the configuration from row 7. `check.py` confirms the file is the same one scored there
(sha256 741557a0d961). The final dev MAE is 19.4 Å², against 85 Å² for always predicting the median. I used 9 of
the 10 dev evaluations. `probe.py` is a helper that prints the per-charge curves on synthetic inputs.
