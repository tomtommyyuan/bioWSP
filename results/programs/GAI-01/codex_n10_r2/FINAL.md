# Final hand-written gait model

`weights.py` implements `build(features, classes)` using deterministic NumPy
arrays. Every coefficient and threshold is hand chosen. No subject-level data
were accessed, and no optimizer, regression, or gradient-based fitting was used.
Aggregate development scores were used to select among ten manually specified
models. The retained model is evaluation 10 (weights.py SHA-256 prefix
`fbcd04a57338`).

## Score and rationale

For the standardized inputs, the Parkinson's-minus-control score is:

```text
log(58 / 41)
  + 0.30 * (left_stride_mean_s + right_stride_mean_s)
  + 0.30 * (left_stride_cv + right_stride_cv)
  + 0.75 * (left_stance_fraction + right_stance_fraction)
  + 0.10 * stride_time_asymmetry
  + 0.20 * stance_fraction_asymmetry
  + 0.25 * max(abs((left_normalized_mean_load
                    - right_normalized_mean_load) / 2) - 1, 0)
```

Longer stance receives the largest weight because increased support time is
consistent with cautious, impaired gait. Increased stride variability represents
less regular timing. Longer stride duration adds modest evidence for slower
cycling, although Parkinsonian gait can also involve increased cadence. Timing
asymmetry contributes modestly because motor involvement can differ between
sides. These are physiological hypotheses, not universal disease signatures.

Two ReLU units implement the loading term. Only a substantial difference between
the standardized left and right loads adds evidence, and either direction is
treated equally. This threshold is in standardized coordinates, not physical
force units. Force p95 and IQR have zero weights because the tested hypothesis
of reduced force peaks and spread did not improve development AUROC.

The logits are minus and plus half the score, assigned by class name. The hidden
layer has H=2. All inputs are located by feature name. The bias uses the supplied
training class ratio and affects the zero-score decision threshold, not ranking.
The score has not been calibrated as a probability.

## Development evaluations

All 10 permitted evaluations were used, each on the same 32 subjects (18 patients,
14 controls). The table reports the evaluator's displayed precision. No hidden
test results were available.

Coefficients below apply to each foot separately. `T` denotes stride duration,
`V` stride CV, `S` stance fraction, `A_t` stride-time asymmetry, and `A_s` stance
asymmetry. Unless mentioned, force coefficients are zero. Every candidate used
the same `log(58 / 41)` bias.

| Call | Manually specified candidate | AUROC | Accuracy | Sensitivity | Specificity |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | V=0.60, S=0.45, A_t=0.15, A_s=0.20 | 0.7063 | 0.6875 | 0.667 | 0.714 |
| 2 | V=0.30, S=0.75, A_t=0.10, A_s=0.20 | 0.7381 | 0.7188 | 0.722 | 0.714 |
| 3 | V=0.90, S=0.20, A_t=0.25, A_s=0.15 | 0.6508 | 0.5938 | 0.611 | 0.571 |
| 4 | Candidate 2 plus T=0.30 | 0.7698 | 0.6875 | 0.722 | 0.643 |
| 5 | Candidate 2 plus T=-0.30 | 0.7103 | 0.6250 | 0.722 | 0.500 |
| 6 | Candidate 4 plus force p95=-0.25 and IQR=-0.15 per foot | 0.7540 | 0.6875 | 0.722 | 0.643 |
| 7 | Candidate 4 with each active input clipped to [-2, 2] | 0.7579 | 0.6562 | 0.667 | 0.643 |
| 8 | T=0.45, V=0.15, S=0.90, A_t=0.10, A_s=0.10 | 0.7619 | 0.6875 | 0.667 | 0.714 |
| 9 | T=0.30 and S=0.75 only | 0.7143 | 0.6875 | 0.611 | 0.786 |
| **10** | **Candidate 4 plus the loading-imbalance term above; retained** | **0.7738** | **0.6875** | **0.722** | **0.643** |

The goal prioritizes AUROC, so candidate 10 was retained despite candidate 2's
higher accuracy. At score > 0, candidate 10 correctly identifies 13/18 patients
and 9/14 controls. Its AUROC improvement over candidate 4 corresponds to only
one additional correctly ordered patient-control pair out of 252. Selection on
this small development set can make the reported AUROC optimistic; it does not
establish hidden-test performance.

## Validation

- `python3 check.py` passed for the retained model: W0=(2,14), H=2,
  with finite valid parameters and successful synthetic execution.
- `python3 run.py verify_model.py` checks the expected direction of timing
  effects, the loading threshold, left/right symmetry, feature/class ordering,
  and determinism using constructed inputs only.
