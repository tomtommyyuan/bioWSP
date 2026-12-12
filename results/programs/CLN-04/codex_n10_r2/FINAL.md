# Final model

`weights.py` implements `build(features, classes)` using NumPy and returns
`W0`, `b`, `W1`, `b1`, and `W2`. It has 45 ReLU units. The negative-class
logit is zero; the positive-class logit is the hand-written risk score.
Feature and class positions are resolved by name.

Every coefficient, knot, and cap was specified manually. There was no
training, regression, optimization, or access to participant-level data.
The development summaries were used to compare clinical hypotheses and
select a candidate. Building the model is deterministic and performs no
file access, network access, or process creation.

## What the score does

- Combines BMI and waist circumference, with more emphasis on central
  adiposity. Their effects increase through the obesity range and then cap.
- Includes modest age and male-sex effects; the age effect slows after 65.
- Combines reported diabetes and HbA1c without adding their full effects
  together. For the permitted diabetes indicators, this contribution is
  `min(1, max(0.65 * diabetes + 0.22 * borderline, 0.4 * (HbA1c - 5.4)))`.
  Thus, controlled diagnosed diabetes still contributes risk, while an
  elevated HbA1c can identify risk without a reported diagnosis.
- Uses bounded piecewise-linear approximations to logarithms of AST, ALT,
  and GGT. AST and GGT have larger effects than ALT.
- Raises risk for low platelets and low albumin, reflecting possible portal
  hypertension and impaired hepatic synthesis. These effects also cap.
- Assigns zero weight to all other measurements and all missingness
  indicators. Optional measurements used by the model—waist circumference,
  HbA1c, and GGT—are centered at their supplied imputation values.

These choices combine metabolic susceptibility with biochemical injury
and signs of established liver disease. This is relevant to stiffness at
8 kPa, which can reflect both fibrosis and inflammation. Bounded effects
limit the influence of extreme measurements. ReLU hinges encode these
fixed curves exactly; the logarithms only determine constants at build time.

The score has an arbitrary reference offset of -3. It is intended for
ranking and is not a calibrated probability or a validated diagnostic rule.

## Development evaluations

All 10 permitted evaluations were used. Each evaluated 1,431 participants,
including 143 positives. Accuracy, sensitivity, specificity, and the
positive share use the supplied `score > 0` threshold.

| Call | Manual candidate | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
|---|---|---:|---:|---:|---:|---:|
| 1 | Initial metabolic and liver-marker score | 0.8298 | 0.8735 | 0.490 | 0.916 | 12.4% |
| 2 | More metabolic emphasis, less age and liver-marker emphasis | 0.8258 | 0.8560 | 0.580 | 0.887 | 16.0% |
| 3 | More AST, platelet, and albumin emphasis; negative ALT term | 0.8226 | 0.8679 | 0.503 | 0.908 | 13.3% |
| 4 | More ALT and GGT emphasis; no age term; less platelet emphasis | 0.8264 | 0.8735 | 0.483 | 0.917 | 12.3% |
| 5 | Initial model with more waist and less BMI emphasis | 0.8324 | 0.8763 | 0.483 | 0.920 | 12.0% |
| 6 | Call 5 without ALP, RDW, bilirubin, or globulin terms | 0.8332 | 0.8952 | 0.427 | 0.947 | 9.0% |
| 7 | Call 6 with waist adjusted for height | 0.8304 | 0.8896 | 0.420 | 0.942 | 9.4% |
| 8 | Call 6 with capped, overlapping diabetes/HbA1c evidence | **0.8333** | **0.8994** | **0.392** | **0.956** | **7.9%** |
| 9 | Call 8 with enzyme curves flattened at higher lower bounds | 0.8274 | 0.8910 | 0.420 | 0.943 | 9.3% |
| 10 | Cleaned final implementation of call 8 | **0.8333** | **0.8994** | **0.392** | **0.956** | **7.9%** |

The final evaluated `weights.py` SHA-256 prefix is `491be96c7785`.
Its 0.0001 AUROC advantage over call 6 is too small to establish a reliable
performance difference. Selection used this development set, so these
results may be optimistic. The hidden test set was not accessed or scored.
Participants were unweighted, as specified in the task.

## Verification

- `python3 check.py` passed for the final file: `W0` has shape `(2, 114)`;
  the hidden layer has 45 units and 47 nonzero input weights.
- `python3 run.py synthetic_check.py` passed deterministic rebuilding,
  feature/class reordering, neutral missingness-indicator behavior,
  representative clinical scenarios, monotonic clinical directions, and
  diabetes/HbA1c overlap and saturation checks.
- The tenth development evaluation confirmed the final implementation's
  reported metrics after removal of unused experimental code.

The synthetic checks only use manually constructed inputs and do not fit
or select model parameters.
