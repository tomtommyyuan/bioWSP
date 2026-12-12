The final model is in `weights.py`. It builds a deterministic additive score
with a linear branch and 16 ReLU units. All parameters are hand specified;
there is no training, fitting, randomness, file access, or network use in
`build()`.

Higher scores favor Parkinson's disease. In the central range of each
standardized input, the score coefficients are:

| Feature | Coefficient |
| --- | ---: |
| Stride-time CV, each foot | +0.75 |
| Stance fraction, each foot | +0.45 |
| Stride-time asymmetry | +0.25 |
| Stance-fraction asymmetry | +0.35 |
| Normalized force p95, each foot | -0.10 |
| Stride mean, normalized mean load, force IQR | 0 |

Parkinsonian gait often has less regular timing, longer ground contact and
double support, and greater asymmetry. These motivate the positive terms.
Lower peak loading can accompany slower, less dynamic walking, but p95 is an
indirect measure, so its contribution is small. The two feet receive equal
weights because disease may begin on either side. Mean stride time cannot
distinguish short shuffling steps from slow cadence without stride length.
Load distribution and force IQR also have uncertain directions, so they are
omitted.

Each input retains its listed coefficient between two hand-chosen knots;
beyond either knot, its slope is reduced to 20% of that coefficient. The
knots are (-1.5, 2.5) for CV, (-1.5, 2.0) for stance fraction, (-1.0, 2.0)
for stride asymmetry, (-1.25, 2.5) for stance asymmetry, and (-2.0, 2.5)
for peak force. These broad standardized ranges limit the influence of
outliers or missed contacts while preserving monotonicity and some ordering
in the tails.

The score intercept is +0.35, approximately the log odds of the stated
58:41 class balance. Class logits are half the score for Parkinson's and
minus half for control. The intercept does not affect AUROC. This is a
ranking heuristic, not a calibrated diagnostic probability; its signs and
relative strengths are physiological assumptions, not measured effects in
this cohort. Hidden-test discrimination is unknown.

Validation: `python3 check.py` passed, confirming valid array shapes and
values and successful inference on the checker's random synthetic inputs.
No real subjects were accessed or scored.
