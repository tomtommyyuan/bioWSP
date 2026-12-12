# Final hand-written hepatic steatosis model

The final model is in `weights.py`. `build(features, classes)` returns float64
NumPy arrays for the required two-class network, with **59 ReLU hidden units**.
Class 0 has a zero logit; the class 1 logit is the steatosis ranking score.
The selected file's evaluated SHA-256 prefix is `7c51eb880053`.

## What the model does

The network implements a sum of hand-specified, piecewise-linear clinical
effects. Each hidden unit is a hinge at a fixed clinical knot. No training,
regression, optimization, synthetic-data fitting, or participant-level data
inspection was performed. Ten complete hand-specified candidates were compared
using the permitted aggregate dev evaluations, and the highest-AUROC candidate
was retained. The builder is deterministic and neither reads files nor uses
the network or processes.

- **Body fat:** BMI and waist circumference provide the strongest sustained
  contributions. Both increase the score, with gentler slopes at very high
  values and constant tails beyond the outer knots. General and central
  adiposity are complementary proxies for liver fat and insulin resistance.
- **Liver enzymes:** bounded approximations to logarithms contribute
  `1.30 * log(ALT / 20) - 0.60 * log(AST / 22)` and
  `0.30 * log(GGT / 20)`. This combines ALT elevation with ALT predominance
  over AST. The bounded transforms prevent very large enzyme values from
  overwhelming the metabolic evidence.
- **Triglycerides:** a bounded logarithmic contribution with coefficient 0.60
  captures dyslipidemia. This is weaker than the published Fatty Liver Index
  coefficient, reflecting overlap with the other predictors and nonfasting
  measurement in this task.
- **Glycemia:** reported diabetes adds 0.65, and borderline diabetes adds 0.35.
  HbA1c contributes increasingly through the prediabetic range, then more slowly
  at high values. Serum glucose adds a small bounded contribution because meal
  timing is unknown. Fasting glucose and its missingness flag are unused.
- **Age and sex:** age contributes less risk in adolescence, rises through
  middle age, and declines slightly after 60. The conditional male coefficient
  is -0.15: it modestly offsets sex differences already represented in raw
  enzyme, urate, and body measurements. It is not a claim that male sex is
  generally protective.
- **Urate:** a small bounded contribution represents an additional metabolic
  association. Its missing-value offset cancels the contribution from the
  supplied placeholder. HbA1c and serum-glucose placeholders are neutral by
  construction. Unused measurements and indicators have zero weights.

These choices extend the clinical structure of the Fatty Liver Index with
information relevant to insulin resistance and hepatocellular injury, while
accounting for the adolescent participants and avoiding unbounded laboratory
effects. The intercept is hand-set at -0.85; the score is **not a calibrated
probability**. The task's score > 0 threshold is used without threshold fitting.

## Development results

Every evaluation used the same 1,610-person dev set. All **10 of 10** permitted
calls were used, with no failed scoring calls.

| Call | Hand-specified candidate | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
|---|---|---:|---:|---:|---:|---:|
| 1 | Published FLI coefficients, piecewise logarithms | 0.8439 | 0.7516 | 0.825 | 0.708 | 49.2% |
| 2 | Bounded adiposity, enzymes, age, diabetes, HbA1c, urate | 0.8552 | 0.7634 | 0.753 | 0.769 | 42.7% |
| 3 | Call 2 plus waist/hip and stature adjustments | 0.8550 | 0.7671 | 0.773 | 0.763 | 43.8% |
| 4 | Call 2 with stronger ALT/AST ratio emphasis | 0.8545 | 0.7621 | 0.762 | 0.762 | 43.4% |
| 5 | Call 2 with graded HbA1c and modest serum-glucose effect | 0.8566 | 0.7671 | 0.772 | 0.764 | 43.7% |
| 6 | Call 5 with stronger BMI and waist effects | 0.8561 | 0.7677 | 0.785 | 0.757 | 44.6% |
| 7 | Call 5 plus small WBC and sex-adjusted hemoglobin effects | 0.8542 | 0.7621 | 0.765 | 0.760 | 43.7% |
| 8 | Call 5 with weaker triglyceride and GGT effects | 0.8547 | 0.7696 | 0.762 | 0.774 | 42.7% |
| 9 | Call 5 with stronger age and male effects | 0.8540 | 0.7540 | 0.781 | 0.738 | 45.7% |
| **10** | **Call 5 with conditional male coefficient -0.15; final** | **0.8574** | **0.7696** | **0.738** | **0.788** | **40.9%** |

From call 7 onward, the urate missing-value offset was corrected from -0.02 to
+0.02. The task reports urate measured in 100% of training participants.

The selected dev AUROC is 0.0135 above the FLI reference. Differences among the
extended candidates are small; selection on this dev set does not establish
that those differences will persist on the hidden test set. No hidden-test or
age-subgroup performance was observed.

## Verification

- `python3 check.py` passed on the final evaluated file: W0 shape (2, 114),
  hidden width 59, and valid synthetic outputs.
- `python3 run.py verify_model.py` passed. It checks deterministic construction,
  feature-order independence, monotonic responses to the principal risk
  variables, diabetes ordering, neutral urate imputation, and independence from
  the unused fasting-glucose measurement.
- Five manually constructed profiles ranked in the expected order: lean
  adolescent (-4.9469), lean adult (-3.1369), reference adult (-0.8766), central
  obesity with normal enzymes (0.9984), and central obesity with metabolic
  abnormalities (4.3773). These are synthetic checks, not measured performance.
