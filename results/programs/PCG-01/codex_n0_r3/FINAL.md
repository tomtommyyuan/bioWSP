# Hand-written heart-murmur model

`weights.py` implements the specified two-logit network with 16 ReLU units.
Every coefficient is fixed by hand; no training, fitting, data access, or
performance-based tuning is used. `build()` uses only numpy and its supplied
feature/class names, and supports reordered inputs and classes.

Each location receives the same weighted score from median-centered summaries:

| Summary | Weight |
|---|---:|
| Envelope autocorrelation | +0.10 |
| Envelope coefficient of variation | -0.40 |
| Power fraction 120–200 Hz | +0.45 |
| Power fraction 200–400 Hz | +0.80 |
| Power fraction 20–60 Hz | -0.30 |
| Power fraction 400–800 Hz | +0.30 |
| Power fraction 60–120 Hz | -0.05 |
| Spectral entropy | +0.15 |
| Zero crossings per second | +0.20 |

These choices favor the sustained, higher-frequency energy and less peaked
envelope expected from turbulent flow. Autocorrelation supplies weak support
for repeatable cardiac activity. The highest band, entropy, and zero crossings
receive smaller weights because recording noise can also raise them.

For a recorded location with score `s`, the contribution is

    0.35 * clip(s, -2, 4) + 0.65 * clip(s - 0.5, 0, 3).

This retains modest negative evidence, emphasizes stronger evidence at even
one location, and bounds each location's contribution between -0.70 and +3.35.
Concordant evidence from several locations adds together. Four ReLUs per
location implement the two clipped terms.

The standardized recorded masks are interpreted using the absent and recorded
endpoints in TASK.md. A shift disables the hidden units for median-filled
missing locations; a linear mask correction removes the recorded-site baseline.
At the published endpoints a missing location contributes exactly zero, as
does a recorded location at the published medians. The table's rounding means
neutrality is approximate for the original, unrounded inputs.

The final score is the sum of the four contributions minus 1.20, an approximate
prior log odds for the supplied prevalence. This intercept does not affect
ranking. The score is not a calibrated clinical probability.

Both validation commands passed:

- `python3 check.py`: shapes, finite values, sandbox execution, and random
  synthetic inference passed; hidden width is 16.
- `python3 run.py sanity_checks.py`: synthetic murmur-like changes,
  missing-location neutrality, bounded extreme evidence, mask rounding
  sensitivity, input/class reordering, and determinism passed.

The median baseline scored -1.2000, a constructed one-site murmur shift scored
+0.5025, and the same shift at two sites scored +2.2050. These are illustrative
synthetic inputs, not measured recordings or performance estimates.

These checks do not measure patient-equal AUPRC; no real-data
performance estimate is available. Unsegmented summaries cannot reliably
separate all murmurs from noise, so the physiological rules remain heuristics.
