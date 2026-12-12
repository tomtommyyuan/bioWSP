# Hand-written CCS model for tryptic peptide ions (timsTOF, N2)

Final `weights.py` sha256 prefix `395a4b2b3e89` — identical to the file scored in dev evaluation 8:
**MAE 16.99 Å², RMSE 24.21, R² 0.9531, Spearman 0.9883, Pearson 0.9801** (22,230 dev ions).
(Median-constant baseline on the training ions: MAE 85 Å².)

## What the model does
`prediction = W0 @ x + W2 @ relu(W1 @ x + b1)`, H = 30, no fitting anywhere.

1. **One size curve per charge state**, a power law in neutral mass:
   CCS_z(M) = A_z · (M / M_ref)^p_z

   | z | A_z (Å²) at M_ref | M_ref (Da) | p_z |
   |---|---|---|---|
   | 2 | 404 | 1500 | 0.48 |
   | 3 | 500 | 1800 | 0.55 |
   | 4 | 732 | 2800 | 0.55 |

   Each power law is turned into a piecewise-linear curve with knots between 800 and 6500 Da.
   10 hidden ReLUs per charge do this, each switched on only for its charge:
   `relu(mass − knot + 20000·charge_is_z − 20000)` is zero for every other charge, because no peptide weighs 20 kDa.
   The per-charge intercepts are on the `charge_is_z` inputs in `W0`.
   Physics: the cross section grows less than linearly with mass, because a folded ion's area scales like volume^(2/3).
   At the same mass a higher charge gives a bigger ion, because Coulomb repulsion stretches it out. Large 2+ ions
   stay compact, so their exponent is below 2/3.
2. **Composition correction** (in `W0`, the same for every charge). This follows Clemmer-style intrinsic size
   parameters: at fixed mass, aliphatic residues (I, L, V, then F, M) make an ion bigger, and polar or charged
   residues (D, N, S, H, K, R, E, G, T) make it smaller. Each residue's deviation is centred on a typical
   tryptic-peptide composition so it doesn't shift the overall level. It is scaled by 28 Å² per residue per unit
   of deviation, about CCS divided by length. In practice this is about ±1–3 Å² per residue.

## How the numbers were chosen
The starting values came from what I remember of the literature: tryptic 2+ ions near 300–350 Å² at about 1 kDa, and
the 3+ and 4+ bands in the Meier et al. CCS-versus-m/z plots. The 10 dev evaluations then adjusted a few of these
knobs by hand. This is not fitting, but the dev set did guide the choices:

| # | change | MAE | Spearman |
|---|---|---|---|
| 1 | literature guess (2+: 340@1000 Da, p 0.55; 3+: 445@1500, p 0.66; 4+: 680@2500, p 0.66) | 22.85 | 0.974 |
| 2 | 2+ level +4 % | 32.75 | 0.960 |
| 3 | 2+ level −5 % (323@1000) | 20.29 | 0.984 |
| 4 | 3+ level −5 % | 21.68 | 0.975 |
| 5 | 3+ level +5 % | 22.22 | 0.987 |
| 6 | 3+ flatter: 500@1800, p 0.55 | 18.09 | 0.987 |
| 7 | 4+ flatter: 732@2800, p 0.55 | 17.83 | 0.987 |
| 8 | 2+ flatter: 404@1500, p 0.48 | **16.99** | 0.988 |
| 9 | 2+ p 0.42 | 18.15 | 0.989 |
| 10 | composition scale 45 instead of 28 | 17.19 | 0.988 |

Final = configuration 8. Evaluations 9 and 10 were worse and reverted.

## Why I expect it to hold on the test set
The model has only about 10 meaningful numbers, all of them physical: a level and an exponent per charge, plus
one composition scale with residue values from the literature. Only a handful were checked against the dev set, which
has 22k ions from 2,000 protein groups. So there is little room to overfit to particular proteins, and test MAE
should be close to dev, about 17 Å² (≈3.5 % of a typical CCS).

## Known limitations
- Some 3+ (and 4+) ions take a compact form and others an extended one. Composition alone can't tell them apart,
  and that drives most of the remaining RMSE.
- The model ignores sequence order (where the basic residues and prolines sit), which learned models exploit.
- Below about 800 Da and above about 5 kDa the curves are extrapolations. Few real ions are there.
