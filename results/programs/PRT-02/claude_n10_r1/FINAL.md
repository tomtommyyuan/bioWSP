# Hand-written CCS model for tryptic peptide ions (timsTOF, N2)

## What the model does
`prediction = W0 @ x + W2 @ relu(W1 @ x + b1)`, H = 24 hidden units, no training.

1. **Charge-specific mass–size curves (hidden layer).** For each charge z = 2, 3, 4 the CCS is a power law
   in the neutral mass, `CCS_z(M) = SCALE_z * A_z * (M/M0_z)^B_z`. Each curve is built as an exact piecewise-linear
   interpolant with knots at 500, 900, 1300, 1700, 2200, 2800, 3500, 4500 and 6000 Da: 8 ReLU hinges per charge, on
   `mass`. A hinge is gated to its own charge by adding `1e5 * charge_is_z` to its input and subtracting `1e5` in the
   bias, so it stays at zero for ions of the other charges. The value at the first knot goes into `W0` on `charge_is_z`.
   The final curves:
   - z=2: 360 Å² at 1200 Da, exponent 0.58 (≈283 Å² at 800 Da, 483 at 2000, 612 at 3000)
   - z=3: 535 Å² at 2000 Da, exponent 0.45 (≈424 at 1200, 642 at 3000, 730 at 4000)
   - z=4: 752 Å² at 2800 Da, exponent 0.47 (≈641 at 2000, 776 at 3000, 888 at 4000)

   Why: a globular ion's area grows as about M^(2/3). The N2 probe radius, which adds to the ion radius, and the
   nonzero intercept pull the effective exponent down to about 0.55–0.6. Higher charge states are more extended,
   mostly at low mass, where Coulomb repulsion per unit size is largest. So their curves lie above the 2+ curve and
   are flatter in mass.
2. **Composition correction (linear part).** Each residue count gets `22 Å² × (ISP_aa − mean ISP)`. ISP is an
   approximate intrinsic size parameter in the style of Clemmer: Leu/Ile ≈ 1.10, Val 1.06, Phe 1.02; Asp 0.89,
   CAM-Cys 0.90, Glu/Asn 0.92, Ser 0.94. The mean is a typical tryptic composition, so the correction averages to
   about zero. Aliphatic, hydrophobic residues give more CCS per unit mass; dense polar, acidic or sulphur-containing
   residues give less. The effect is small, a few Å² per residue.

## How the constants were set
The starting curves came from what I remember of typical timsTOF 1/K0 values converted with Mason–Schamp
(CCS ≈ 200·z·(1/K0) in N2 at 305 K). I then made hand adjustments based on the overall dev scores. I used all
10 dev evaluations:

| # | change | dev MAE | RMSE | R² | Spearman | Pearson |
|---|---|---|---|---|---|---|
| 1 | initial guess | 22.37 | 32.97 | 0.913 | 0.973 | 0.963 |
| 2 | z2 scale 0.97 | 25.84 | 34.57 | 0.904 | 0.981 | 0.969 |
| 3 | z2 1.0, z3/z4 scale 1.06 | 18.85 | 27.32 | 0.940 | 0.985 | 0.973 |
| 4 | z3/z4 scale 1.12 | 21.56 | 34.94 | 0.902 | 0.989 | 0.975 |
| 5 | z3 1.12, z4 1.0 | 24.14 | 38.40 | 0.882 | 0.986 | 0.950 |
| 6 | z3 1.045, z4 1.09 | 18.26 | 26.07 | 0.946 | 0.984 | 0.976 |
| 7 | z3 exponent 0.70 (pivot 2000 Da) | 20.18 | 30.32 | 0.926 | 0.979 | 0.969 |
| 8 | z3 exponent 0.56 | 16.99 | 23.65 | 0.955 | 0.986 | 0.979 |
| 9 | z3 exp 0.50, z4 exp 0.52 | 15.66 | 21.45 | 0.963 | 0.988 | 0.983 |
| 10 | z3 exp 0.45, z4 exp 0.47 (**final**) | **14.87** | **20.63** | **0.966** | **0.989** | **0.984** |

The final `weights.py` is exactly the version scored in evaluation 10 (sha256 dc69712145a4); `check.py` passes. For
comparison, predicting the median gives an MAE of about 85 Å².

## Why I expect it to carry over to the test set, and its caveats
- The model has very few free choices: three power laws plus one fixed composition table. It cannot memorise
  peptides or proteins, so a protein-grouped test set should score close to dev (≈15 Å² MAE). Ten aggregate dev
  scores were used to tune about 6 numbers by hand, so dev is slightly optimistic.
- The 3+/4+ exponents improved at every step and never reached a turning point. The best values may be lower still,
  but I had no evaluations left to check.
- I never tested the 2+ curve's shape or the composition scale (22 Å²/ISP unit) on dev. Both are prior guesses.
