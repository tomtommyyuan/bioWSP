The final model is `weights.py`, with `PROFILE = "central_adiposity"`.
It achieved the highest observed development AUROC, **0.8295**, among ten
manually specified clinical profiles. All ten profiles were written before
the first development evaluation. Development results were used only to
choose a profile; no parameters were estimated, no optimizer was used, and
no participant-level data were accessed.

`build(features, classes)` returns deterministic NumPy arrays for the requested
architecture: `W0` has shape (2, 114), `b` has shape (2,), `W1` has shape
(61, 114), `b1` has shape (61,), and `W2` has shape (2, 61). Feature and class
positions are looked up by name. The below-threshold class logit is zero;
the above-threshold class logit is the risk score. The function performs no
file access, network access, or process execution.

The score combines age, sex, diabetes status, BMI, waist circumference,
HbA1c, AST, ALT, GGT, platelet count, albumin, and small contributions from
ALP, globulin, RDW, MCV, and bilirubin. Hidden ReLU units implement
piecewise-linear curves with constant tails, plus a bounded AST-predominance
term. This limits the influence of extreme measurements. Missing optional
measurements contribute zero at their specified healthy imputation values;
missingness indicators and unused measurements have zero weights.

The clinical rationale is that central obesity and diabetes identify metabolic
liver-disease risk; aminotransferases and GGT reflect liver injury; and low
platelets and albumin provide evidence of more advanced disease. Age has a
modest effect that levels off after 65. The selected profile multiplies the
baseline waist contribution by 2.4 and the BMI contribution by 0.65, giving
more emphasis to abdominal adiposity while retaining overall body size.
All curve locations, heights, and multipliers are hand-written clinical
judgments. The intercept is fixed at -3.4 for the reference profile and was
not calibrated to observed outcomes.

All development results are reproduced below as printed by the evaluator.
Each evaluation used 1,431 participants, including 143 positives. Sensitivity,
specificity, accuracy, and predicted-positive share use score > 0.

| Call | Profile | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | balanced | 0.8283 | 0.8945 | 0.378 | 0.952 | 8.1% |
| 2 | metabolic | 0.8237 | 0.8707 | 0.531 | 0.908 | 13.6% |
| 3 | injury | 0.8290 | 0.8896 | 0.399 | 0.944 | 9.0% |
| 4 | fibrosis | 0.8176 | 0.8763 | 0.378 | 0.932 | 9.9% |
| 5 | central_adiposity (selected) | **0.8295** | **0.8875** | **0.434** | **0.938** | **9.9%** |
| 6 | no_age | 0.8259 | 0.8959 | 0.322 | 0.960 | 6.8% |
| 7 | core_signals | 0.8264 | 0.9050 | 0.259 | 0.977 | 4.7% |
| 8 | metabolic_injury | 0.8256 | 0.8770 | 0.490 | 0.920 | 12.1% |
| 9 | adiposity_injury | 0.8166 | 0.8784 | 0.469 | 0.924 | 11.5% |
| 10 | ast_fibrosis | 0.8212 | 0.8742 | 0.427 | 0.924 | 11.1% |

Exactly ten successful development evaluations were used. The final file
restores the version from evaluation 5, with evaluator SHA-256 prefix
`b5b2260726d3`.

Validation: `python3 check.py` passed. `python3 run.py verify_model.py`
passed synthetic checks for all ten profiles, covering determinism, finite
arrays, hidden-layer size, reference centering, missing-value neutrality,
feature/class reordering, clinically plausible example rankings, and bounded
effects at extreme inputs. The synthetic examples were used only for
verification; no fitting was performed on them.

The selected development advantage over the injury profile is only 0.0005
AUROC and does not establish a meaningful difference in generalization.
Selecting among ten profiles may make the best development result optimistic.
Hidden-test performance has not been measured. The score is an uncalibrated
ranking measure for the specified stiffness threshold; its fixed zero cutoff
has development sensitivity of 43.4%, and it is not a validated probability
or clinical diagnostic rule.
