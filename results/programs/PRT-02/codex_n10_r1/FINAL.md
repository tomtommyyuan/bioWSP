# Hand-written peptide CCS model

The final model is in `weights.py`. It uses NumPy and returns a linear term
plus 23 ReLU units. Every coefficient is an explicit hand-chosen constant or
an algebraic conversion of the formulas below into network weights. There is
no training, regression, optimizer, data access, network access, or process
creation in `build()`.

For neutral mass `m` in Da, the base cross section approximates

`7.5 * 1500**0.55 * (m / 1500)**p`,

where `p = 0.525` for charge 2 and `p = 0.575` for charges 3 and 4. The model
linearly interpolates this formula at mass knots 500, 750, 1000, 1250, 1500,
1800, 2200, 2700, 3300, 4100, 5000, and 6500 Da. It extrapolates with the
nearest segment outside those knots. ReLU slope changes implement the
interpolation; charge indicators select the appropriate curve.

The charge correction, in square angstroms, is:

- Charge 2: `-10`.
- Charge 3: `10 + max(130 - 0.04*m, 0)`.
- Charge 4: `20 + max(240 - 0.05*m, 0)`.

The final composition correction is

`-1.2*n_G + 1.5*n_P - 0.7*n_acidic - 0.5*n_aromatic - 0.12*kd_sum`.

Sublinear mass scaling reflects geometric growth and the finite collision
shell of nitrogen. Extra charges favor extension through electrostatic
repulsion, especially at low mass. The higher mass exponent for charges 3
and 4 allows their larger ions to retain more extended conformations. Small
composition corrections represent flexibility, backbone constraints, and
intramolecular contacts. These are approximate physical hypotheses, not
independently measured residue contributions.

## Dev evaluations

All ten permitted evaluations were used, each on 22,230 dev ions. Scores
were used to compare manually specified hypotheses; no numerical fitting
was performed. The final model is evaluation 10, selected by lowest MAE.

| Evaluation | Hand-written variant | MAE (A²) | RMSE (A²) | R² | Spearman | Pearson |
|---|---|---:|---:|---:|---:|---:|
| 1 | Mass exponent 0.55; fixed charge additions 45/90 | 20.47 | 29.94 | 0.9282 | 0.9816 | 0.9655 |
| 2 | Mass-dependent charge additions | 18.48 | 28.23 | 0.9362 | 0.9859 | 0.9722 |
| 3 | Evaluation 2 minus 10 A² globally | 19.08 | 30.19 | 0.9270 | 0.9859 | 0.9722 |
| 4 | Evaluation 2 with exponent 0.60, anchored at 1500 Da | 19.25 | 26.86 | 0.9422 | 0.9851 | 0.9714 |
| 5 | Evaluation 2 with charge additions floored at 45/90 | 18.80 | 27.19 | 0.9408 | 0.9859 | 0.9714 |
| 6 | Evaluation 2 plus charge offsets -10/+10/+20 | 17.49 | 25.33 | 0.9486 | 0.9869 | 0.9745 |
| 7 | Evaluation 2 plus charge offsets -20/+20/+40 | 20.96 | 26.89 | 0.9421 | 0.9862 | 0.9740 |
| 8 | Evaluation 6 plus backbone-length and R/H corrections | 18.25 | 25.98 | 0.9460 | 0.9864 | 0.9740 |
| 9 | Evaluation 6 with exponent 0.575, anchored at 1500 Da | 18.30 | 25.10 | 0.9496 | 0.9869 | 0.9747 |
| **10** | **Evaluation 6 with charge-specific exponents 0.525/0.575** | **16.74** | **24.06** | **0.9537** | **0.9869** | **0.9766** |

Evaluation 2 uses `max(130 - 0.04*m, 0)` for charge 3 and
`max(240 - 0.05*m, 0)` for charge 4. Evaluation 5 replaces those with
`45 + max(85 - 0.04*m, 0)` and `90 + max(150 - 0.05*m, 0)`.
Evaluation 8 adds `3*(length - mass/111) - 2*n_R - n_H`.
All variants retain the stated composition correction.

## Validation and limits

`python3 check.py` validates the final array shapes and finite outputs.
`python3 run.py verify_model.py` checks determinism, agreement with the
explicit piecewise formula, increasing predictions with mass, and charge
ordering on synthetic inputs, including interpolation knots and extrapolation.
No synthetic inputs were used for fitting.

The dev score is not a hidden-test score. Sequence order, conformer mixtures,
and specific charge locations are unavailable in the input descriptors, so
this composition model cannot distinguish all ions with different structures.
