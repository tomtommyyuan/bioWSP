# Final hand-written coronary disease model

The submitted model is `weights.py`, candidate 7, with **dev AUROC 0.8381**.
Its SHA-256 prefix reported by the checker is `d3ad6b2ddcd4`. Candidates 2
and 7 tied at the precision printed by the evaluator; candidate 7 was selected
because it uses fewer hidden units. No hidden-test results were available.

## What the model does

`build(features, classes)` returns deterministic NumPy arrays for the specified
architecture. It locates features and the positive class by name. The negative
class logit is zero; the positive class logit is the ranking score. Construction
does not read files, access the network, or start processes.

The model is additive, with 19 nonzero direct feature coefficients and five
ReLU units implementing modest nonlinear effects:

- Age increases the score by 0.27 per category through age group 10, then by
  0.23 per category. This captures increasing accumulated disease with a
  shallower rise among the oldest respondents.
- General health increases the score by 0.55 per category, with the final
  fair-to-poor increment reduced to 0.40.
- BMI has a small conditional slope of -0.015 through BMI 30, -0.005 from
  30 to 45, and zero above 45.
- Physically unhealthy days contribute 0.006 per day through day 10 and
  0.003 per day afterward.

Other principal positive coefficients are stroke (0.95), male sex (0.74),
high cholesterol (0.58), high blood pressure (0.52), lifetime smoking (0.35),
diabetes (0.28), and difficulty walking (0.24). Education, income, activity,
access to care, and mental-health days have smaller contributions. Fruit and
vegetable indicators receive zero weight because their broad survey categories
provide little clear additional information conditional on the stronger inputs.
The intercept is -7.40; it affects threshold metrics but not AUROC.

These choices reflect accumulated vascular risk, shared vascular disease, and
the effect of existing coronary disease on reported health. Overlapping markers
receive modest conditional weights to avoid counting their entire marginal
association repeatedly. The small negative BMI and heavy-drinking coefficients
represent possible associations with *prevalent reported disease*, including
illness-related weight loss or behavior changes; they are not causal claims
that obesity or alcohol prevents coronary disease.

Every weight and knot was specified manually. No respondent records were
inspected, and no optimizer, regression, gradient updates, or fitting on
synthetic data was used. Aggregate dev results were used to compare the ten
manually specified candidates below. The score is intended to rank this
complete-case, unweighted survey population; it is not a calibrated estimate
of future cardiovascular risk.

## All dev results

All ten permitted evaluations were used. Each evaluation contained 40,218
respondents, including 3,759 positives. Values below reproduce the precision
printed by the evaluator. Threshold metrics use score > 0.

| Call | Manually specified candidate | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
|---|---|---:|---:|---:|---:|---:|
| 1 | Initial epidemiologic weights and additive splines | 0.8368 | 90.82% | 8.8% | 99.3% | 1.5% |
| 2 | Reduced overlapping health/diagnosis effects; stronger male coefficient | 0.8381 | 90.75% | 11.4% | 98.9% | 2.0% |
| 3 | Candidate 2 with a different age curve and age-by-sex interaction | 0.8378 | 90.75% | 9.8% | 99.1% | 1.7% |
| 4 | Candidate 2 with larger early general-health increments | 0.8372 | 90.11% | 22.0% | 97.1% | 4.7% |
| 5 | Candidate 2 with weaker general-health contributions | 0.8378 | 90.81% | 4.7% | 99.7% | 0.7% |
| 6 | Candidate 2 with stronger vascular-diagnosis coefficients | 0.8373 | 90.29% | 19.2% | 97.6% | 3.9% |
| **7** | **Candidate 2 with a small decreasing, saturating BMI contribution; selected** | **0.8381** | **90.79%** | **6.7%** | **99.5%** | **1.1%** |
| 8 | Candidate 7 with risk-factor associations attenuating with age | 0.8374 | 90.83% | 4.3% | 99.7% | 0.6% |
| 9 | Candidate 7 emphasizing age, male sex, and smoking | 0.8366 | 90.60% | 15.0% | 98.4% | 2.9% |
| 10 | Candidate 7 with larger middle general-health increments | 0.8379 | 90.83% | 4.6% | 99.7% | 0.7% |

These small AUROC differences do not establish statistically significant
differences or guarantee the same ordering on the hidden test set.

## Final validation

- `python3 check.py` passed for the restored final model: `W0` shape (2, 21),
  19 nonzero direct coefficients, and hidden width 5. The reported hash matches
  the candidate scored in evaluation 7.
- `python3 run.py verify_model.py` passed synthetic checks for determinism,
  invariance to feature/class ordering, increasing scores with age and worse
  general health, positive vascular-diagnosis contributions, and the expected
  ordering of four illustrative health profiles. These checks did not access
  respondent data or estimate weights.
