# Hand-written blood methylation age model

The final model is in `weights.py`. Its best observed dev MAE is **4.023 years**
on 124 people. All 10 permitted dev evaluations were used. Every coefficient
was set by hand; no optimizer, regression, gradient calculation, or fitting on
synthetic samples was used. Aggregate dev scores guided the choice between
hand-written variants; individual samples and labels were never accessed.

## Final calculation

First compute a linear age estimate `s` using these coefficients and an
intercept of **-47.3 years**. The other 56 input sites have zero coefficients.

| CpG | Gene | Coefficient on beta |
|---|---|---:|
| cg16867657 | ELOVL2 | 90.00 |
| cg24724428 | ELOVL2 | 10.25 |
| cg21572722 | ELOVL2 | 15.50 |
| cg06639320 | FHL2 | 20.00 |
| cg22454769 | FHL2 | 22.50 |
| cg07553761 | TRIM59 | 22.50 |
| cg14361627 | KLF14 | 14.00 |

The final age is:

```text
age = clip(s + 0.40 * max(s - 60, 0), 15, 94)
```

This is represented exactly by the required architecture with three hidden
ReLU units. Their input rows are `-W0`, `W0`, and `W0`; their biases are
`15-b`, `b-60`, and `b-(60+34/1.4)`; their output weights are `1`, `0.4`,
and `-1.4`. The hidden layer both implements the correction and bounds ages.

The linear estimate averages seven hand-written single-site age rules:

| CpG | Share | Single-site age rule |
|---|---:|---|
| cg16867657 | 0.50 | 180 × beta − 60 |
| cg24724428 | 0.05 | 205 × beta − 8 |
| cg21572722 | 0.05 | 310 × beta − 89 |
| cg06639320 | 0.10 | 200 × beta − 50 |
| cg22454769 | 0.15 | 150 × beta − 29 |
| cg07553761 | 0.10 | 225 × beta − 22 |
| cg14361627 | 0.05 | 280 × beta − 18 |

These loci are established blood age markers that tend to gain methylation
with age. ELOVL2 receives the largest share; neighboring probes receive small
shares because their biological information overlaps. FHL2, TRIM59, and KLF14
provide additional age signals. The supplied beta ranges informed the round
single-site slopes. Their endpoints need not coincide with the cohort's age
endpoints because methylation also varies between people of the same age.
Smoking-associated probes are excluded to limit dependence on smoking
prevalence and exposure history.

The correction above 60 is a hand-set allowance for methylation saturation
and compression of the combined age estimate. It maps a base age of 84 to
93.6. This is a modeling prior, not a biological relationship measured from
the hidden data. The bounds use the age range stated in the task.

`build(features, classes)` uses only numpy, constants, and feature-name
lookup. It returns deterministic float64 arrays with shapes `(1, 63)`,
`(1,)`, `(3, 63)`, `(3,)`, and `(1, 3)`. It performs no file access,
network access, or process creation.

## All dev results

MAE and RMSE are in years. Each evaluation used the same 124-person dev set.

| Call | Hand-written variant | MAE | RMSE | R² | Spearman | Pearson |
|---:|---|---:|---:|---:|---:|---:|
| 1 | ELOVL2 only: 180 × beta − 53 | 7.538 | 8.625 | 0.8210 | 0.9571 | 0.9535 |
| 2 | ELOVL2 only: 180 × beta − 60 | 4.866 | 6.251 | 0.9060 | 0.9571 | 0.9535 |
| 3 | 70% call 2 + 30% ASPA/ITGA2B/PDE4C prior | 5.135 | 6.535 | 0.8972 | 0.9598 | 0.9556 |
| 4 | Five sites: main ELOVL2 70%, FHL2 15%, TRIM59 10%, KLF14 5% | 4.422 | 5.731 | 0.9210 | 0.9687 | 0.9665 |
| 5 | Seven sites: main ELOVL2 60%, neighboring ELOVL2 10%, other shares as call 4 | 4.392 | 5.739 | 0.9208 | 0.9700 | 0.9672 |
| 6 | Seven-site linear model with the final shares above | 4.356 | 5.654 | 0.9231 | 0.9710 | 0.9692 |
| 7 | Call 6 + 30 × max(cg16867657 beta − 0.65, 0) | 4.198 | 5.421 | 0.9293 | 0.9709 | 0.9685 |
| 8 | Call 6 + 25% correction above base age 60, bounded to 15–94 | 4.069 | 5.367 | 0.9307 | 0.9710 | 0.9705 |
| 9 | 90% call 6 + 10% three-site prior, then call 8's correction and bounds | 4.262 | 5.563 | 0.9255 | 0.9705 | 0.9693 |
| 10 | **Final: call 6 + 40% correction above base age 60, bounded to 15–94** | **4.023** | **5.356** | **0.9310** | **0.9710** | **0.9687** |

The three-site prior in calls 3 and 9 was
`38 - 26.4*ASPA - 23.7*ITGA2B + 164.7*PDE4C`, using cg02228185,
cg25809905, and cg17861230 respectively. It was a literature-informed
candidate and is absent from the final model.

## Validation and limits

`python3 check.py` validates the final model's shapes and finite values.
`python3 run.py verify_model.py` checks determinism, feature reordering,
the exact piecewise calculation at and around its hinges, and age bounds
on constructed and random synthetic beta inputs. These checks do not fit
or select any coefficients. Both checks passed for the final model
(`weights.py` SHA-256 prefix `8782b8574a86`).

The final model was selected for lowest dev MAE. Hidden-test accuracy is
unmeasured: the hidden samples were run on arrays a year later, so dev
performance does not establish performance under that batch difference.
