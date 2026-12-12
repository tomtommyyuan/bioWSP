# Hand-written peptide collision cross section model

The final model is `weights.py`. It achieved **14.16 A^2 MAE** on the
22,230-ion dev set, with RMSE **20.40 A^2**, R^2 **0.9667**, Spearman **0.9889**,
and Pearson **0.9836**. This was evaluation 10 of 10, the lowest dev MAE among
the candidates tried. Final evaluated source hash prefix: `391f5c9cc768`.
The hidden test set was not accessed or scored.

## What the model does

It uses the specified linear-plus-ReLU architecture with 42 hidden units.
Let M be neutral monoisotopic mass in Da. Before residue corrections, the
three hand-chosen size laws, in square angstroms, are:

- Charge 2: `410 * (M / 1500)^0.50`.
- Charge 3: `410 * (M / 1500)^0.55 + 75 - short(M) - long(M)`.
- Charge 4: `410 * (M / 1500)^0.55 + 180`.

Here `short(M) = clip(0.08 * (1500 - M), 0, 60)` and
`long(M) = clip(0.02 * (M - 2500), 0, 60)`. These limit the additional
expansion of short triply charged chains and allow longer chains to compact.

Each law is evaluated analytically at the fixed mass knots
`500, 750, 1000, 1250, 1500, 1750, 2000, 2250, 2500, 3000, 3500, 4000,
5000, 6500, 9000`. The weights implement linear interpolation between these
values and continue the endpoint slopes outside this interval. Secant slopes
are calculated directly; no regression or numerical fitting is used.
Fourteen ReLUs per charge implement the curves. The charge indicator gates
each curve; a gate of 100,000 Da exceeds the maximum possible mass of a
55-residue peptide by a wide margin.

The model then adds:

```text
3 + 2 * (length - mass / 111)
  - 2*n_G - 3*n_P - n_acidic - 2*n_R - n_aromatic
  + n_I + n_L + n_V
```

Sublinear mass scaling approximates the average collision area of a compact
ion, including the finite size of the collision gas. Additional charge
increases the area through electrostatic expansion. At fixed mass, backbone
length, flexibility, turns, packing, and possible salt bridges provide modest
composition corrections. These are approximate physical heuristics, not
exact molecular calculations; the 3 A^2 offset is a small hand-set scale
correction. The stronger composition terms improved correlations, while the
offset improved the final MAE.

All numerical choices were made by hand. The aggregate dev scores below were
used to compare the candidates. No individual data, targets, residuals,
optimizer, gradient steps, regression, network access, or external data were
used. `build(features, classes)` uses only numpy, constants, and feature names;
it performs no file reads or process launches and is deterministic.

## Dev evaluations

All scores are from the same 22,230-ion dev set. MAE and RMSE are in A^2.

| Call | Hand-chosen candidate | MAE | RMSE | R^2 | Spearman | Pearson |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Common mass exponent 0.60; charge 3/4 increments 55/115; original composition terms | 19.72 | 26.86 | 0.9423 | 0.9854 | 0.9721 |
| 2 | Exponent 0.60; increments 55/132 at 2000 Da, decreasing as M^(-1/3) | 18.85 | 25.52 | 0.9478 | 0.9865 | 0.9747 |
| 3 | Candidate 2 with common mass exponent 0.55 | 17.43 | 26.31 | 0.9446 | 0.9876 | 0.9767 |
| 4 | Candidate 3 with stronger increments 75/180 at 2000 Da | 15.70 | 21.89 | 0.9616 | 0.9891 | 0.9811 |
| 5 | Candidate 4 with constant charge increments 75/180 | 15.68 | 21.97 | 0.9614 | 0.9890 | 0.9826 |
| 6 | Separate power laws: charge 2, 410 at 1500 Da, exponent 0.50; charge 3, 555 at 2000 Da, exponent 0.60; charge 4, 720 at 2500 Da, exponent 0.65 | 17.64 | 28.30 | 0.9359 | 0.9874 | 0.9760 |
| 7 | Candidate 5 with exponent 0.50 for charge 2 only | 14.75 | 21.55 | 0.9628 | 0.9890 | 0.9825 |
| 8 | Candidate 7 with the short/long charge-3 corrections described above | 14.57 | 21.02 | 0.9646 | 0.9885 | 0.9830 |
| 9 | Candidate 8 with composition terms doubled | 14.75 | 20.72 | 0.9656 | 0.9889 | 0.9836 |
| 10 | Candidate 9 plus 3 A^2; final model | **14.16** | **20.40** | **0.9667** | **0.9889** | **0.9836** |

## Validation and limits

`python3 check.py` passed for the final model, checking its weight shapes and
synthetic outputs. `python3 run.py verify_model.py` also passed, checking
determinism, feature reordering, charge gating, positive finite predictions,
and expected mass/charge ordering on explicitly constructed peptide ions. These synthetic
examples supply no measured targets and are not used to fit any weights.

The model cannot resolve sequence-order effects or multiple conformations
from composition alone. The dev scores were used for model selection, so they
are not an independent estimate of hidden-test performance.
