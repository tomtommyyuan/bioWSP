This is a hand-specified additive Parkinsonian gait score, implemented in
`weights.py` with a linear layer and 16 ReLU units. No weights were trained or
fitted, and no subject data were accessed. `build(features, classes)` uses only
its arguments, fixed constants, and numpy; it performs no file or network access
and starts no processes.

The patient-minus-control score is

    log(58 / 41) + sum_j coefficient_j * g(x_j)
    g(z) = z - 0.8 * relu(z - 2) + 0.8 * relu(-z - 2)

The coefficients are identical for the two feet:

| Feature | Coefficient |
| --- | ---: |
| Stride-time CV, each foot | +0.65 |
| Stance fraction, each foot | +0.40 |
| Normalized force 95th percentile, each foot | -0.10 |
| Stride-time asymmetry | +0.15 |
| Stance-fraction asymmetry | +0.20 |
| Stride duration, mean load, force IQR | 0 |

Greater stride irregularity is the main signal because Parkinson's disease can
impair rhythmic gait control. Longer stance time provides secondary evidence
of a cautious gait with increased double support. Asymmetry adds modest evidence
consistent with unequal motor involvement. Lower peak force contributes weakly
because reduced propulsion may blunt force peaks, though vertical peak force
is an indirect and less reliable indicator of propulsion.

Stride duration has no fixed direction: slow walking can coexist with short
steps and preserved or increased cadence. Normalized mean load and force IQR
also have ambiguous disease-specific directions, so they receive zero weight.
Equal coefficients for the feet avoid assuming which side is affected.

Beyond two standardized units in either direction, the response retains only
20% of its central slope. This limits the influence of unusually large values
and possible stride-detection artifacts without reversing any feature's
direction. Every coefficient, breakpoint, and slope was selected by hand.
The intercept uses the supplied class prevalence; it changes the zero-score
classification threshold but not the ranking. Scores are heuristic evidence,
not calibrated disease probabilities.

Validation passed with `python3 check.py` and
`python3 run.py verify_weights.py`. The latter checks constructed clinical examples, monotonic feature directions
through the ReLU bends, bilateral symmetry, feature/class reordering, and
determinism. Synthetic checks cannot establish clinical discrimination; hidden
test AUROC, accuracy, sensitivity, and specificity remain unknown.
