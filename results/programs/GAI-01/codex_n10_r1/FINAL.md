# Hand-written Parkinsonian gait model

The final `weights.py` defines a deterministic NumPy model with 14 inputs and
two ReLU hidden units. All coefficients and thresholds were written by hand.
No training, regression, optimization, subject-level data, or external data
were used. The development evaluator was called exactly 10 times to compare
the explicitly specified expert models below. The model with the highest
development AUROC was retained.

## Final score and rationale

Let `sum(feature)` mean the sum of its left and right standardized inputs.
The two evidence scores are:

```
temporal = 0.25 * sum(stride_mean_s)
         + 0.25 * sum(stride_cv)
         + 0.25 * stride_time_asymmetry

support  = 0.75 * sum(stance_fraction)
         - 0.50 * sum(normalized_force_p95)
         - 0.25 * sum(normalized_force_iqr)
         + 0.25 * stance_fraction_asymmetry

score = 0.35 + max(temporal, -0.50) + max(support, -1.00)
```

Slower, less regular, and asymmetric stride cycles can accompany Parkinsonian
gait. Longer stance supports a cautious walking pattern with more double
support. Lower force peaks and force spread are a heuristic for reduced
dynamic loading. These are plausible disease-associated patterns rather than
universal signs or direct measures of propulsion. Temporal evidence gets
modest weight because stride duration is influenced by both stride length
and cadence.

The two domain floors allow an abnormal timing pattern to contribute even
when support looks healthy, and vice versa. They prevent strong negative
evidence in one domain from indefinitely cancelling the other. Each floor
uses the exact identity `d + relu(floor - d) = max(d, floor)`. The positive
offset is the rounded log-odds of the stated training prevalence, 58/41;
it does not affect ranking. Logits are split symmetrically between the classes,
so the reported score is precisely patient logit minus control logit.

Both feet have identical coefficients. Normalized mean loads are unused in
the selected model. Feature and class positions are looked up by name.
`build()` uses only its arguments and NumPy; it does not access files, the
network, processes, or random numbers.

## Development results

All evaluations used the same 32 development subjects, including 18 patients.
Numbers below reproduce evaluator output; accuracy uses `score > 0`.

| Call | Hand-written candidate | AUROC | Accuracy | Sensitivity | Specificity |
|---|---|---:|---:|---:|---:|
| 1 | Clinical timing/support baseline | 0.6944 | 0.6875 | 0.667 | 0.714 |
| 2 | Baseline plus reduced force contrast | 0.6984 | 0.6875 | 0.722 | 0.643 |
| 3 | Call 2 plus shorter stride cycles | 0.6190 | 0.5938 | 0.722 | 0.429 |
| 4 | Call 2 plus longer stride cycles | 0.7262 | 0.6562 | 0.667 | 0.643 |
| 5 | Call 4 with each used input clipped to [-2, 2] | 0.7143 | 0.6562 | 0.667 | 0.643 |
| 6 | Temporal evidence only | 0.6825 | 0.6250 | 0.611 | 0.643 |
| 7 | Greater weight on support and force contrast | 0.7579 | 0.7188 | 0.722 | 0.714 |
| 8 | Call 7 with temporal evidence omitted | 0.7143 | 0.6875 | 0.722 | 0.643 |
| 9 | Call 7 plus excessive loading imbalance | 0.7500 | 0.6875 | 0.722 | 0.643 |
| **10** | **Call 7 with domain floors; final model** | **0.7639** | **0.6562** | **0.722** | **0.571** |

The candidates can be reconstructed as follows. Each bilateral coefficient
applies separately to each foot; all unspecified terms are zero. Every model
uses the same 0.35 score offset.

- Call 1: stride CV +0.60, stance fraction +0.40, both supplied asymmetries +0.25.
- Call 2: call 1 plus force p95 -0.40 and force IQR -0.15.
- Call 3: call 2 plus stride mean -0.50.
- Call 4: call 2 plus stride mean +0.50.
- Call 5: call 4 applied to clipped inputs using 24 ReLU units.
- Call 6: stride mean +0.50, stride CV +0.60, stride-time asymmetry +0.25.
- Call 7: the final model's temporal and support terms, without floors.
- Call 8: call 7's support term alone.
- Call 9: call 7 plus `0.50 * max(abs((left_load - right_load)/2) - 0.50, 0)`.
- Call 10: the final formula above.

At the fixed threshold, the selected model correctly identifies 13/18
patients and 8/14 controls. Call 7 has better threshold accuracy, but call 10
was selected because AUROC is the requested objective. Its small ranking
advantage on this development set is uncertain and does not establish an
advantage on unseen subjects. Development results were used for model
selection and are not an independent estimate of final generalization.
No hidden-test results are available, and scores are not calibrated
probabilities.

## Verification

`python3 check.py` validates the submitted arrays and synthetic forward pass.
`python3 run.py verify_model.py` checks behavior on constructed and seeded
synthetic inputs: feature/class reordering, exchange of feet, directional
responses, unused load inputs, complementary abnormal phenotypes, protective
floors, determinism, and finite outputs. These checks do not fit weights or
consume development evaluations.
