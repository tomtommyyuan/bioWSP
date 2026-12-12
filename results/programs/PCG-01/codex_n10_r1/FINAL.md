# Final hand-written murmur model

`weights.py` implements `build(features, classes)` using NumPy, with a linear
branch and four ReLU units, one per recording location. It returns W0 (2, 40),
b (2,), W1 (4, 40), b1 (4,), and W2 (2, 4). Feature and class indices are
resolved by name. The function is deterministic and performs no file access,
network access, process creation, training, or fitting.

## Acoustic rule

Each location receives the same manually chosen acoustic score q:

| Standardized summary | Coefficient |
|---|---:|
| Envelope autocorrelation | +0.80 |
| Envelope coefficient of variation | -0.80 |
| Power fraction 120–200 Hz | +1.20 |
| Power fraction 200–400 Hz | +0.40 |
| Power fraction 20–60 Hz | -0.15 |
| Power fraction 400–800 Hz | -0.25 |
| Power fraction 60–120 Hz | +0.40 |
| Spectral entropy | 0.00 |
| Zero crossings per second | -0.10 |

The murmur-present logit, and therefore the ranking score, is

```
-1.2 + mean_over_locations(
    0.35*q + 0.65*relu(q - 0.5 + 4*(recorded_mask - recorded_reference))
)
```

The murmur-absent logit is zero. Recorded references are the rounded z-scores
provided in TASK.md: AV 0.40, PV 0.43, TV 0.48, MV 0.28. For missing locations,
the negative mask shift turns off the hidden contribution at the published
imputed medians. The linear branch retains the small median-filled acoustic
contribution. Pooling uses all four slots, without normalization by the number
of recorded locations.

A murmur can add sustained sound between S1 and S2. Lower envelope variation
and increased low/mid-frequency energy support this interpretation; positive
autocorrelation favors a repeatable cardiac signal. Very high-frequency power
and zero crossings are ambiguous without segmentation, so they receive modest
artifact penalties. This is a heuristic, not a claim that murmurs cannot have
high-frequency energy. Spectral entropy is omitted because broadband noise can
also increase it.

The ReLU gives positive evidence at one location greater influence, since a
murmur need not be equally audible at all four sites. The linear branch keeps
some evidence from quieter locations. The -1.2 intercept approximates the
training prevalence log-odds but does not affect ranking; probabilities have
not been calibrated.

## Development evaluations

All 10 permitted evaluations were used. Coefficients and architectures were
chosen manually from acoustic hypotheses, then compared using aggregate dev
AUPRC. No examples, predictions, labels, or per-feature dev statistics were
accessed, and no optimizer, gradient steps, or regression was used.

| Call | Manually specified design | Patient-equal AUPRC | Unweighted AUPRC |
|---:|---|---:|---:|
| 1 | Linear; broad high-frequency turbulence evidence | 0.2755 | 0.2727 |
| 2 | Linear; emphasize 120–200 Hz and envelope structure | 0.4897 | 0.5021 |
| 3 | Linear; stronger envelope evidence, modest upper-band penalties | 0.5769 | 0.5912 |
| 4 | Linear; envelope-dominant alternative with weak spectral evidence | 0.5227 | 0.5278 |
| **5** | **Call 3 acoustic rule; equal sites, 35% linear plus 65% local ReLU** | **0.5983** | **0.6120** |
| 6 | Call 5 with site-score saturation above 4 | 0.5865 | 0.5996 |
| 7 | Call 5 pooling; stronger low-frequency preference and upper-band penalties | 0.5487 | 0.5575 |
| 8 | Call 5 with PV/TV weights 1.2 and AV/MV weights 0.8 | 0.5814 | 0.5950 |
| 9 | Call 5 acoustic rule; 20% linear, 80% ReLU, threshold 1.0 | 0.5960 | 0.6102 |
| 10 | Call 3 acoustic rule; half mean score, half mean of six pairwise maxima | 0.5925 | 0.6043 |

The final model restores call 5, which had the highest patient-equal AUPRC.
Every evaluation covered 172 visits from 163 people. These are model-selection
results on the development set, not an independent estimate of hidden-test
performance. Differences between the leading designs are small.

## Verification

Final validation uses `python3 check.py` and
`python3 run.py verify_model.py`. The synthetic checks cover inactive hidden
units at missing-location medians, increased scores for a constructed focal
murmur signature at each site, feature/class reordering, deterministic builds,
finite outputs, and equivalence to the selected call 5 scoring formula. They
use only hand-constructed inputs and the published medians, without fitting.
Both commands passed. The final checker reported weights.py SHA-256 prefix
`170d5b517261`; its arrays reproduce call 5, whose evaluated source had prefix
`357360bcf6a2`. Source comments and the local column-index variable account for
the source change after restoring the selected model.
