# Final model

`weights.py` contains a deterministic, hand-written linear model using NumPy.
`build(features, classes)` looks up inputs and output classes by name and returns
`W0` and `b`. It reads no files, starts no processes, and uses no network or
randomness. No optimizer, regression, gradient steps, or training examples were
used. All candidate coefficients were chosen manually; the final candidate was
selected by the allowed dev evaluations.

The non-boundary logit is zero. The strong-boundary logit, and hence the ranking
score, is:

```text
  2.5    * ctcf_peak_density_25kb
+ 0.0040 * ctcf_signal_sum_25kb
- 0.0016 * ctcf_signal_sum_100kb
+ 2.5    * rad21_peak_density_25kb
+ 0.0080 * rad21_signal_sum_25kb
- 0.0032 * rad21_signal_sum_100kb
```

All other coefficients and both intercepts are zero. There is no hidden layer.

## Biological rationale

CTCF can arrest cohesin extrusion, while RAD21 occupancy provides evidence for
cohesin at a potential barrier. Strong, localized occupancy of both proteins is
therefore useful evidence for a domain boundary. The model adds evidence from
both assays and gives peak counts a small supporting role.

For each protein, the signal term is proportional to
`signal_25kb - 0.4 * signal_100kb`. Using the nominal 50 kb and 200 kb window
widths, this is proportional to the local mean signal minus twice the mean
signal in the surrounding 150 kb annulus. This favors concentrated binding over
diffuse occupancy across a larger region. The containing window includes the
local window; that overlap is accounted for in this interpretation.

The signal reference scales are 250 for CTCF and 125 for RAD21, rounded manual
values reflecting their different supplied raw-unit ranges. The peak-density
reference is 0.04 peaks/kb, approximately two peaks per local window, with a
coefficient of 0.1 on each normalized local density. Raw sequence-motif counts
are left unused: a motif alone does not demonstrate occupancy, and these inputs
do not provide orientation. Wider-window peak densities are also unused.

## Dev evaluations

All 10 permitted evaluations completed successfully. Each used 29,497 bins,
including 80 boundaries. A constant ranking has an AUPRC of approximately
0.002712. Scores below are exactly as printed by the evaluator.

For compact definitions, let `Dc` and `Dr` be local peak densities divided by
0.04; `Sc` and `Sr` be local signal sums divided by 250 and 125, respectively;
and `Bc` and `Br` be the wider-window signal sums divided by those same signal
scales. Let `C = 0.1*Dc + Sc - 0.4*Bc` and
`R = 0.1*Dr + Sr - 0.4*Br`.

| Call | Manually specified score | AUPRC | AUROC | Predicted boundary |
|---|---|---:|---:|---:|
| 1 | `0.5*(Dc + Dr + Sc + Sr)` | 0.1166 | 0.9180 | 43.8% |
| 2 | `Dc + Dr + 0.05*(Sc + Sr)` | 0.0543 | 0.9046 | 43.8% |
| 3 | `0.1*(Dc + Dr) + Sc + Sr` | 0.1547 | 0.9238 | 43.8% |
| 4 | Call 3 minus `0.15*(Bc + Br)` | 0.2302 | 0.8911 | 30.5% |
| 5 | Call 3 minus `0.25*(Bc + Br)` | 0.2949 | 0.8575 | 22.9% |
| **6** | **`C + R` (final)** | **0.3368** | **0.7615** | **14.6%** |
| 7 | `C + R - 0.5*abs(C - R)`, using two ReLU units | 0.3314 | 0.7543 | 13.2% |
| 8 | Call 3 minus `0.5*(Bc + Br)` | 0.3150 | 0.7182 | 10.7% |
| 9 | `0.5*C + 1.5*R` | 0.3124 | 0.7588 | 14.7% |
| 10 | `1.5*C + 0.5*R` | 0.3335 | 0.7647 | 14.6% |

The final file restores call 6, whose evaluator SHA-256 prefix was
`2383cf0f7148`. The final model passes `python3 check.py`.

## Interpretation and limits

The task's objective is AUPRC, so model selection favored performance near the
top of the ranking despite lower AUROC. The zero intercept is arbitrary for
ranking: these logits are not calibrated probabilities, and the printed 14.6%
positive fraction is not an estimate of boundary prevalence or a recommended
classification threshold.

Dev comparisons use only 80 positives, and selecting among 10 candidates can
favor dev-specific behavior. Hidden-test performance has not been measured.
The input windows cannot locate a barrier precisely within a 5 kb bin, and
they omit motif orientation and other mechanisms of insulation. The expected
benefit is a biologically motivated ranking from independent occupancy assays.
