The final model is `weights.py`. Its deterministic `build(features, classes)`
returns NumPy arrays for the requested architecture, with two hidden units.
It uses 11 CpGs and gives all remaining features zero weight.

The unbounded prediction is a weighted average of blood-age estimates:

| Component | Share | Rationale |
|---|---:|---|
| ELOVL2, three CpGs | 60% | Strong, well-established age-related hypermethylation; cg16867657 alone receives 52%. |
| FHL2, two CpGs | 15% | Independent locus with consistent age-related hypermethylation. |
| TRIM59, cg07553761 | 8% | Established positive age marker. |
| KLF14, two CpGs | 5% | Additional positive age markers, with a small budget for their variability. |
| ASPA / ITGA2B / PDE4C | 12% | A remembered three-site blood-age equation provides a separately calibrated prior. |

For each of the eight ELOVL2/FHL2/TRIM59/KLF14 probes, the supplied beta interval
`[low, high]` becomes the hand-specified estimate
`12 + 78 * (beta - low) / (high - low)` years. The 12- and 90-year anchors are
assumptions: the lower anchor allows endpoint noise, while the upper anchor
represents an old population tail. The supplied percentiles are marginal
methylation summaries, **not measured age–methylation pairs**, so this conversion
has unverified calibration. The training mean is not assigned to the midpoint
of each beta interval, since a percentile midpoint need not be a mean.

The three-site component is
`38 - 26.4 * beta_ASPA - 23.7 * beta_ITGA2B + 164.7 * beta_PDE4C`, using
cg02228185, cg25809905, and cg17861230, respectively. This equation is supplied
from prior knowledge, not estimated here. Its limited share reflects uncertainty
about transferring an existing blood-age calibration to these array values.

All component weights, anchors, and coefficients were written by hand. Nearby
probes share a fixed locus budget to limit redundant contributions. The model
omits the smoking markers because exposure-related methylation changes do not
provide a reliable chronological-age scale. Combining several age-related loci
should reduce dependence on any single probe's measurement noise.

For the resulting affine prediction `z`, the two ReLUs implement
`z + relu(15 - z) - relu(z - 94)`, bounding output to the stated age support.
Clipping cannot increase absolute error for a target within that support.

Both `python3 check.py` and `python3 run.py validate_model.py` passed.
The provided checker accepted 11 active CpGs and a hidden layer of size two.
The custom validation checks shape and finite-value contracts, repeatability, feature-order
invariance, exact clipping, smoking-marker invariance, and expected biological
directions on synthetic inputs. These checks provide no MAE estimate. No training
or test samples, optimization, regression, or scoring feedback were used.
Actual accuracy and robustness to the later array batch remain unknown.
