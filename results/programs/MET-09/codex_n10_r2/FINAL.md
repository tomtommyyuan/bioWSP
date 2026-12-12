# Final model

`weights.py` contains the final deterministic NumPy `build(features, classes)`.
It is the exact model evaluated in development call 9 (SHA-256 prefix
`d15855422406`), selected for the highest observed development AUROC.

Let `clip(x) = min(1.5, max(-1.5, x))`, applied to the already standardized
inputs. The score is:

```
score = -clip(Traumatic acid) - clip(9,12,13-TODEA) - clip(12-HETE)
```

The other nine inputs have zero weight. The early-cancer logit is half this
score; the other-class logit is its negative. Both output biases are zero.
The 24-unit ReLU layer implements clipping exactly through
`clip(x) = x - relu(x - 1.5) + relu(-x - 1.5)`; only six hidden units
have nonzero output weights. Feature and class positions are looked up by name.
There is no file access, network access, process execution, randomness, training,
optimizer, or regression in `build()`.

# Rationale

The biological starting hypothesis was that altered lipid oxidation and turnover
can change circulating oxidized fatty acids. Tissue pathway activity alone does
not establish the direction of serum concentrations, so both elevation and
depletion hypotheses were considered. Development comparisons favored lower
traumatic acid, 9,12,13-TODEA, and 12-HETE and did not favor adding the broader
metabolic panel.

Equal negative weights express a shared depletion signal without asserting
precise relative biological effect sizes. The inputs already have comparable
standard-deviation units. The hand-chosen 1.5-SD cap limits the influence of
extreme concentrations and keeps each metabolite's contribution bounded. This
may help with the external cohort, where extreme values could differ from those
in development. The score ranks participants; it is not a calibrated probability
and contains no explicit clinical-stage information.

All coefficient magnitudes, feature groups, and transformations were written by
hand. Aggregate development scores were used to compare and select these
hand-written hypotheses. No participant-level data or predictions were accessed.

# Development results

Exactly 10 successful development evaluations were used. Each evaluated 98
participants, including 48 positives. Sensitivity, specificity, and predicted
positive share below retain the precision printed by the evaluator. Threshold
metrics count `score > 0` as positive.

| Call | Candidate | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
|---|---|---:|---:|---:|---:|---:|
| 1 | Broad elevation hypothesis, linear | 0.2658 | 0.3163 | 0.333 | 0.300 | 52.0% |
| 2 | Broad depletion hypothesis, clipped | 0.7450 | 0.7041 | 0.708 | 0.700 | 50.0% |
| 3 | Five lipid-related markers, clipped | 0.7738 | 0.7755 | 0.875 | 0.680 | 59.2% |
| 4 | Six nonlipid metabolic markers, clipped | 0.5983 | 0.6122 | 0.646 | 0.580 | 53.1% |
| 5 | Three oxidized fatty acids, traumatic weight 0.6 | 0.7908 | 0.7755 | 0.854 | 0.700 | 57.1% |
| 6 | Azelaic acid and sphingosine, clipped | 0.6288 | 0.5816 | 0.562 | 0.600 | 48.0% |
| 7 | TODEA and HETE depletion, clipped | 0.7762 | 0.7449 | 0.854 | 0.640 | 60.2% |
| 8 | Traumatic acid depletion, clipped | 0.7367 | 0.6939 | 0.625 | 0.760 | 42.9% |
| **9** | **Three oxidized fatty acids, equal weights; final** | **0.7933** | **0.7449** | **0.771** | **0.720** | **52.0%** |
| 10 | Three oxidized fatty acids, percentile transformation | 0.7908 | 0.7449 | 0.771 | 0.720 | 52.0% |

For reproducibility, write `v_i = clip(x_i)`, using the zero-based feature
indices in `TASK.md`. The first candidate used the linear coefficient vector

```
c = [0.6, -0.7, -0.4, 0.6, 1.0, 1.0, 0.1, -0.5, 0.7, -0.4, 0.6, -0.5]
```

The candidate score formulas were:

1. `sum(c_i * x_i)`.
2. `-sum(c_i * v_i)`.
3. `0.7*v_1 - 0.6*v_3 - v_4 - v_5 - 0.7*v_8`.
4. `-0.6*v_0 + 0.4*v_2 + 0.5*v_7 + 0.4*v_9 - 0.6*v_10 + 0.5*v_11`.
5. `-0.6*v_3 - v_4 - v_5`.
6. `0.7*v_1 - 0.7*v_8`.
7. `-v_4 - v_5`.
8. `-v_3`.
9. `-v_3 - v_4 - v_5`.
10. Sum of three decreasing piecewise-linear votes, each equal to +1 at/below
    the supplied first percentile, 0 at the supplied median, and -1 at/above
    the supplied 99th percentile. The respective `(first, median, 99th)` knots
    were `(-1.82, -0.08, 2.37)`, `(-0.83, -0.43, 3.02)`, and
    `(-1.09, -0.45, 2.64)` for traumatic acid, TODEA, and HETE.

The final AUROC exceeds the nearest alternatives by only 0.0025. This small
development difference does not establish superiority on the hidden external
cohort. Selection among ten candidates can make the reported development result
optimistic; external performance remains unmeasured.

# Verification

`python3 check.py` validates the final arrays and synthetic execution.
`python3 run.py verify_model.py` verifies the clipping formula on 729 synthetic
combinations, including knot boundaries and extreme values, and checks
determinism, invariance to unused inputs, and feature/class reordering. These
checks contain no fitting or participant data.
