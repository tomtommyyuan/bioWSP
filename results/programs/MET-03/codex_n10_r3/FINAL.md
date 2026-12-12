# Final model

`weights.py` contains the final deterministic NumPy `build(features, classes)`.
It uses 10 exercise markers and five reference amino acids, with a linear skip
connection and 20 ReLU units. All coefficients and clipping thresholds were
chosen manually. There was no training, regression, optimization, or access to
individual real samples. Model selection used the permitted aggregate dev scores.
The final file matches dev evaluation 8: SHA-256 prefix `9ba43d0177fb`.

## Score

Let `R` be the mean of these five centered log2 concentrations:

```
R = (0.35*x[Phenylalanine] + 0.38*x[Valine] + 0.42*x[Leucine]
     + 0.51*x[Tyrosine] + 0.38*x[Tryptophan]) / 5
```

The multipliers are the log2 standard deviations supplied in TASK.md. For each
exercise marker `j`, compute `q[j] = x[j] - R/s[j]`, using its supplied standard
deviation. The final score is the weighted sum of the following clipped `q`s:

| Marker | Weight | Lower bound | Upper bound |
|---|---:|---:|---:|
| Lactic_acid | 2.00 | -2 | 0.5 |
| Lactoyl_Phenylalanine | 0.25 | -2 | 2 |
| Hypoxanthine | 2.00 | -2 | 2 |
| Succinic_acid | 1.00 | -2 | 2 |
| CAR_2:0 | 0.50 | -2 | 1.5 |
| Xanthine | 0.50 | -2 | 2 |
| Pyruvic_acid | 0.50 | -2 | 2 |
| Fumaric_acid | 0.25 | -2 | 2 |
| Malic_acid | 0.25 | -2 | 2 |
| Inosine | 0.25 | -2 | 2 |

The logits are `[-score/2, score/2]` in the supplied class order. Both output
biases are zero. Each clipping operation is represented exactly by
`clip(q, lo, hi) = q + relu(lo-q) - relu(q-hi)`. Features and classes are resolved
by name. Metabolites outside these 15 inputs have zero influence.

## Rationale

Exhaustive exercise increases glycolytic flux, making lactate and pyruvate useful
immediate markers. ATP breakdown produces hypoxanthine, inosine, and xanthine.
Succinate and other TCA intermediates provide additional evidence of increased
energy turnover; acetylcarnitine reflects acetyl-group buffering. Lactoyl-
phenylalanine is exercise responsive, but receives a small contribution because
it was a weaker discriminator in these dev comparisons.

Reference correction expresses each marker relative to a geometric mean of amino
acid concentrations. It cancels a uniform multiplicative concentration change
across those inputs and aims to reduce variation from general sample
concentration and individual baseline differences. These amino acids are only
approximate references; their concentrations can also change with exercise.

Clipping limits the influence of extreme individual measurements. At typical
reference concentrations, the lactate cap corresponds to approximately
`3640 * 2**(2.33*0.5) = 8160` micromol/L. Higher lactate then adds no further
evidence, leaving other markers to distinguish samples with elevated lactate.
The model accepts the supplied median imputation and does not attempt to infer
missingness from exact input values.

## All dev results

All 10 permitted evaluations were used, each on 36 samples from 18 participants.
The following numbers are the evaluator's reported values. Sensitivity and
specificity use the required `score > 0` threshold.

| Eval | Manually specified candidate | AUROC | Accuracy | Sensitivity | Specificity | Predicted after |
|---|---|---:|---:|---:|---:|---:|
| 1 | Linear, 14 markers; lactate and lactoyl-phenylalanine emphasized | 0.8580 | 0.8333 | 1.000 | 0.667 | 66.7% |
| 2 | Lactoyl-phenylalanine alone | 0.7068 | 0.6389 | 0.833 | 0.444 | 69.4% |
| 3 | Lactate alone | 0.8580 | 0.7222 | 1.000 | 0.444 | 77.8% |
| 4 | Eight energy-turnover markers; no lactate or lactoyl-phenylalanine | 0.8735 | 0.8333 | 0.833 | 0.833 | 50.0% |
| 5 | Eval 4 plus lactate (2) and lactoyl-phenylalanine (0.25) | 0.8796 | 0.8889 | 1.000 | 0.778 | 61.1% |
| 6 | Eval 5 with the final clipping bounds | 0.8858 | 0.8611 | 0.944 | 0.778 | 58.3% |
| 7 | Broader clipped model, 17 markers and stronger TCA/acylcarnitine contributions | 0.8704 | 0.8889 | 1.000 | 0.778 | 61.1% |
| **8** | **Eval 6 plus reference correction; selected final model** | **0.8889** | **0.9167** | **1.000** | **0.833** | **58.3%** |
| 9 | Eval 8 with lactate weight 4 and upper cap 0.25 | 0.8889 | 0.9167 | 1.000 | 0.833 | 58.3% |
| 10 | Eval 9 with hypoxanthine, xanthine, and inosine weights doubled | 0.8889 | 0.8889 | 0.944 | 0.833 | 55.6% |

Evaluations 8–10 tied for best AUROC. Evaluation 8 was retained for its gentler
coefficients and its accuracy, which tied evaluation 9 and exceeded evaluation
10. Its threshold correctly classified 18/18 after-exercise samples and 15/18
before-exercise samples. No threshold fitting was performed.

These are dev results used for model selection, not hidden-test results. The
small dev set and repeated comparisons limit conclusions about generalization.

## Verification

- `python3 check.py` passed for the final file: `W0` shape `(2, 165)`, hidden
  width 20, valid finite arrays and synthetic outputs.
- `python3 run.py verify_model.py` passed synthetic checks of the clipped-score
  formula, invariance to uniform concentration shifts, feature/class reordering,
  monotonic marker responses, deterministic construction, and finite outputs.
- `build()` performs only deterministic array construction; it reads no files,
  starts no processes, and uses no network access.
