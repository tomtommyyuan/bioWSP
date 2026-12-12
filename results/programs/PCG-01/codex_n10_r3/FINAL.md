# Final model

`weights.py` implements a deterministic, hand-written model with eight ReLU
units. It uses only numpy, looks up features and classes by name, and performs
no file access, network access, process execution, training, or fitting.

The selected model achieved **0.5126 patient-equal dev AUPRC** and **0.5167
unweighted dev AUPRC** on 172 visits from 163 people. All ten permitted scored
dev evaluations were used. The hidden test set was not evaluated.

## Scoring rule and rationale

For each location, define local evidence `r` using standardized inputs:

| Summary | Coefficient in `r` |
|---|---:|
| Envelope autocorrelation, 0.25–1.5 s | +1.00 |
| Envelope coefficient of variation | −1.00 |
| Power fraction, 120–200 Hz | +0.20 |
| Power fraction, 200–400 Hz | +0.10 |
| Power fraction, 20–60 Hz | −0.20 |
| Power fraction, 400–800 Hz | −0.10 |
| Power fraction, 60–120 Hz | +0.20 |
| Spectral entropy | 0 |
| Zero crossings per second | 0 |

The main hypothesis is that a murmur adds sustained sound within a recurring
cardiac cycle: greater envelope regularity and lower envelope variation provide
complementary evidence. A smaller spectral contribution favors low and middle
frequencies that can contain paediatric murmurs, while discounting very low
frequencies and the highest band, which can also reflect recording noise.
These cues are imperfect proxies, so spectral evidence has less weight.

Let `m` be the standardized recorded mask and `a` its approximate recorded level
from TASK.md: AV 0.40, PV 0.43, TV 0.48, MV 0.28. The score is

```
score = -1.2 + sum_over_sites(r + clip(r + 4*(m-a), 0, 4)) / 8
```

This blends signed evidence averaged across locations with bounded positive
evidence at individual locations. Local reinforcement helps when a murmur is
audible at only one location. Its cap limits the additional influence of an
extreme local score; the signed linear contribution itself remains unbounded.
The mask suppresses reinforcement at missing locations with median-imputed
summaries. Their signed linear contributions still reflect those medians.
All locations receive equal weights.

Two ReLUs implement each clipped term as `relu(u) - relu(u-4)`, yielding
`W0 (2,40)`, `b (2,)`, `W1 (8,40)`, `b1 (8,)`, and `W2 (2,8)`. The absent-class
logit is zero. The present-class intercept of −1.2 approximates the stated
training prior log odds and does not affect ranking. The output is a ranking
score, not a calibrated probability.

All coefficients and thresholds were specified manually from acoustic
hypotheses and the supplied feature scales. Dev results selected among these
hand-written alternatives; no optimizer, regression, gradient steps, or
example-level data were used.

## Dev evaluations

| Scored call | Hand-written alternative | Patient-equal AUPRC | Unweighted AUPRC |
|---|---|---:|---:|
| 1 | Broad high-frequency turbulence, linear average | 0.2533 | 0.2398 |
| 2 | Sustained envelope: mainly lower variation | 0.4542 | 0.4679 |
| 3 | Periodic envelope: mainly higher autocorrelation | 0.4697 | 0.4553 |
| 4 | Middle-frequency turbulence, linear average | 0.3249 | 0.3173 |
| 5 | Low-pitched turbulence, linear average | 0.3775 | 0.3787 |
| 6 | Equal autocorrelation and negative variation, linear average | 0.4883 | 0.4925 |
| 7 | Same envelope cues, masked and capped positive local evidence | 0.4799 | 0.4798 |
| 8 | Balanced envelope plus small spectral contribution, linear average | 0.5097 | 0.5144 |
| 9 | Call 8 with individual feature clipping | 0.5068 | 0.5121 |
| 10 | Call 8 cues, blend of signed and positive local evidence; selected | **0.5126** | **0.5167** |

One additional invocation failed before scoring because the build sandbox did
not import a sibling helper module. The evaluator explicitly reported that it
was not counted. The model was made self-contained before scored call 2.

The small improvement over call 8 is uncertain on a dev set with 29 positive
visits. Selecting the best of ten alternatives can make the reported dev score
optimistic; it is not a hidden-test performance estimate.

## Verification

After removing unused candidate code, the selected formula and coefficients
were preserved. Final `python3 check.py` passed with source hash prefix
`e139ee627963` and an eight-unit hidden layer.

`python3 run.py verify_model.py` passed both before and after cleanup. It checks
array shapes, finite values, determinism, agreement with the explicit scoring
formula on 101 synthetic inputs, feature/class reordering, increasing scores
for constructed neutral/localized/diffuse murmur-like signals, and inactive
local reinforcement for the supplied missing-location medians. No synthetic
inputs were used to fit or change weights.
