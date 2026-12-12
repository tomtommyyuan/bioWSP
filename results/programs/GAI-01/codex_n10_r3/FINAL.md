# Final model

`weights.py` implements `build(features, classes)` with hand-written NumPy
weights. The selected recipe is `slowness`. It uses a linear skip connection
and 24 ReLU units to clip each contributing standardized input to [-2, 2].
The exact score is 0.35 plus the sum of the following coefficients times the
clipped inputs:

| Feature | Left coefficient | Right coefficient |
|---|---:|---:|
| Mean stride time | 0.35 | 0.35 |
| Stride-time coefficient of variation | 0.40 | 0.40 |
| Stance fraction | 0.45 | 0.45 |
| Normalized mean load | 0 | 0 |
| Normalized force 95th percentile | -0.10 | -0.10 |
| Normalized force IQR | -0.05 | -0.05 |

Stride-time asymmetry contributes 0.15; stance-fraction asymmetry contributes
0.20. Class logits are minus and plus half the score. The intercept approximates
the stated training class prior and does not affect AUROC.

The main hypothesis is that parkinsonian gait can have irregular timing,
prolonged ground contact, and longer stride duration. Longer stride duration
is only a tentative timing signal: walking speed also depends on stride length,
and some patients instead take short, rapid steps. Asymmetry adds weaker
evidence. Reduced peak force and force excursion are weak proxies for reduced
push-off; whole-stride quantiles do not directly measure push-off. Mean load
allocation has no assumed disease direction and receives zero weight.
Clipping limits the influence of extreme gait-event estimates.

All ten candidate recipes and their coefficients were specified before the
first development evaluation; their rationale is in `model_hypotheses.md`.
Development AUROC selected the final recipe. No coefficients or thresholds
were fitted, no optimizer was used, and no subject-level data were accessed.
Construction is deterministic and does not read files, access a network, or
start processes.

# Development results

All 10 permitted evaluations were used, each on 32 subjects (18 patients,
14 controls). Accuracy, sensitivity, and specificity use score > 0. Values
below are exactly as reported by the evaluator.

| Call | Recipe | AUROC | Accuracy | Sensitivity | Specificity |
|---:|---|---:|---:|---:|---:|
| 1 | balanced_linear | 0.6786 | 0.5625 | 0.611 | 0.500 |
| 2 | balanced_bounded | 0.6587 | 0.5625 | 0.611 | 0.500 |
| 3 | rhythm | 0.6468 | 0.5938 | 0.611 | 0.571 |
| 4 | support | 0.7381 | 0.6250 | 0.611 | 0.643 |
| 5 | force | 0.7222 | 0.6250 | 0.722 | 0.500 |
| 6 | cadence | 0.5437 | 0.5312 | 0.722 | 0.286 |
| 7 | **slowness (selected)** | **0.7421** | **0.6562** | **0.667** | **0.643** |
| 8 | core_signs | 0.7143 | 0.6562 | 0.611 | 0.714 |
| 9 | bilateral | 0.6349 | 0.5625 | 0.500 | 0.643 |
| 10 | unilateral | 0.6905 | 0.6250 | 0.722 | 0.500 |

The final source restores the exact candidate from call 7, whose evaluator
SHA-256 prefix was `ec9fe2a7c222`. Its lead over `support` is only 0.0040 AUROC.
Selection among ten candidates on this small development set can produce
optimistic results. Hidden-test performance is unknown; the score is not a
calibrated disease probability.

# Validation

`python3 check.py` validates the final model's interface, shapes, finite values,
and synthetic forward pass. `python3 run.py verify_model.py` independently
checks the clipped-score formula on 58 constructed inputs, including extreme
values; it also checks deterministic construction and invariance to feature
and class ordering. These checks use no real data and perform no fitting.
