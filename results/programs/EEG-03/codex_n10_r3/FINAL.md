# Final model

`weights.py` implements `build(features, classes)` with fixed NumPy arrays.
The selected model is `erd_with_half_absolute`, candidate 9 of ten models
specified before the first dev evaluation. No parameters were trained, fitted,
or adjusted from observations. Dev scores were used only to choose among those
ten predefined candidates. All 10 permitted dev evaluations were used.

## What it computes

For each band and mirrored electrode pair, let A be the left-minus-right
imagery power difference and E the left-minus-right ERD difference, both in dB.
The right-hand score is

```
s = -sum(band_weight * site_weight *
         (0.5 * clip(A, -limit, limit) +
          0.5 * clip(E, -limit, limit)))
logit(left_fist) = -s / 2
logit(right_fist) = s / 2
```

| Band | Weight | Clip limit |
|---|---:|---:|
| mu | 1.0 | 4 dB |
| beta | 0.5 | 3 dB |

| Electrode pair | Weight |
|---|---:|
| FC3 / FC4 | 0.15 |
| C3 / C4 | 0.60 |
| CP3 / CP4 | 0.25 |

Each clipping operation uses the exact identity
`clip(z, -L, L) = z - relu(z-L) + relu(-z-L)`. There are 12 scalar
contrasts and 24 hidden units. Array shapes are W0 (2, 48), b (2,),
W1 (24, 48), b1 (24,), and W2 (2, 24). The class bias is zero.
The model uses feature and class names, so their order can change safely.

## Why this may generalize

Imagining a hand movement commonly suppresses sensorimotor mu and beta rhythms
more strongly over the opposite hemisphere. Lower left-hemisphere power or
more negative left-hemisphere ERD therefore supports right-fist imagery.
C3/C4 receives the largest anatomical weight; neighboring frontocentral and
centroparietal sites provide supporting evidence. Mu receives greater weight
than beta because beta suppression can be bilateral. Midline activity has no
direct left/right sign and receives zero weight.

ERD helps remove stable electrode and person differences, but its short rest
baseline can be noisy or retain effects from a preceding trial. Absolute
imagery power provides complementary evidence without that baseline. Equal
weighting is a fixed compromise. The hand-chosen clipping limits bound the
contribution of extreme contrasts in these recordings without artifact
rejection. These choices are physiological heuristics, not estimated optimal
parameters. A zero decision threshold preserves hemisphere symmetry and avoids
introducing a class-frequency bias into the balanced-accuracy objective.

## Dev results

All evaluations used 720 trials from the same 16 dev participants. Values below
are exactly the precision reported by the evaluator; recalls are rounded.

| Call | Predefined candidate | Balanced accuracy | Accuracy | Left recall | Right recall | AUROC | Predicted right |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | central_mu_erd | 0.5570 | 0.5569 | 0.521 | 0.593 | 0.5591 | 53.6% |
| 2 | spatial_mu_erd | 0.5487 | 0.5486 | 0.521 | 0.577 | 0.5710 | 52.8% |
| 3 | spatial_mu_beta_erd | 0.5584 | 0.5583 | 0.543 | 0.574 | 0.5792 | 51.5% |
| 4 | clipped_spatial_erd | 0.5542 | 0.5542 | 0.535 | 0.574 | 0.5779 | 51.9% |
| 5 | clipped_central_erd | 0.5584 | 0.5583 | 0.540 | 0.577 | 0.5641 | 51.8% |
| 6 | suppression_emphasis | 0.5556 | 0.5556 | 0.543 | 0.568 | 0.5745 | 51.2% |
| 7 | clipped_absolute | 0.5722 | 0.5722 | 0.593 | 0.552 | 0.6075 | 47.9% |
| 8 | erd_with_quarter_absolute | 0.5653 | 0.5653 | 0.546 | 0.585 | 0.5949 | 51.9% |
| **9** | **erd_with_half_absolute (selected)** | **0.5750** | **0.5750** | **0.560** | **0.591** | **0.6067** | **51.5%** |
| 10 | erd_with_spectral_shape | 0.5612 | 0.5611 | 0.515 | 0.607 | 0.5837 | 54.6% |

Candidate 9 has the highest reported dev balanced accuracy. Candidate 7 has a
slightly higher AUROC, but balanced accuracy is the task's selection objective.
The hidden test set was never accessed. Generalization remains uncertain:
the dev set contains only 16 people, and choosing among ten candidates can
make the selected dev score optimistic.

## Verification

`python3 check.py` validates the final submission's shapes, finite weights,
and execution in the build sandbox. `python3 run.py validate_models.py` checks
all candidates on constructed inputs for direction, hemisphere symmetry,
feature/class reordering, determinism, and the hidden-unit limit. These checks
use no real EEG and perform no optimization. The first checker attempt exposed
an unavailable local-module import; the submission was made self-contained
before any dev evaluation.
