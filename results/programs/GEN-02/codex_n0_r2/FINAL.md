The model predicts detected crossover-event density as the sum of a background
component and a component enriched near chromosome ends. All coefficients are
hand specified. There is no training, fitting, data access, or randomness.

Male crossovers are strongly enriched toward chromosome ends. The terminal
component therefore declines steeply with standardized distance to the nearest
end, while the background supplies a positive interior baseline. Shorter
chromosomes receive a modest additional density increase, reflecting the
constraint of crossover assurance. GC content contributes a moderate positive
effect; CpG enrichment and PRDM9 motif abundance contribute much smaller effects.
The maximum PRDM9 motif score has zero weight: one extreme match among thousands
of potential sites is weak evidence about activity across an entire 10 Mb window.
These are biological priors, not estimated associations in the hidden study.

Both components decrease modestly with lower non-gap and uniquely mappable
fractions. This represents possible loss of detected events per reference Mb;
it does not divide by estimated callable sequence or claim to recover a corrected
recombination rate. These reference features cannot measure the assay's actual
surveyable sequence or its interval-localization losses.

Each component is a piecewise-linear approximation to an exponential of a
weighted input sum. Fixed analytic ReLU coefficients implement both curves with
36 hidden units, a positive intercept, and zero direct linear weights. The curves
have constant left tails and linear right tails. Predictions stay positive, and
sequence and detectability effects can scale with the terminal enrichment.
At an all-zero standardized input, the prediction is 0.0064 events per sperm per
reference Mb. This scale is an explicit manual choice, not a calibration.

The expected ranking signal comes primarily from chromosome-end distance and GC
content, with conservative adjustments for chromosome size and reference
quality. The model uses no chromosome identities, inferred scaling statistics,
or recombination maps. It cannot resolve donor-specific PRDM9 usage, exact
centromeric suppression, or unmeasured assay sensitivity. Hidden-test accuracy
and correlations are unknown.

Validation passed with `python3 check.py` and
`python3 run.py verify_model.py`. The constructed-input checks confirmed
determinism, positive finite predictions, the intended directional effects,
and invariance to feature-list reordering. These checks provide no evidence of
predictive accuracy on real windows.
