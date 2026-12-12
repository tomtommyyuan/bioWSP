# Final hand-written coronary disease model

The final `weights.py` implements `build(features, classes)` using NumPy and
returns `W0`, `b`, `W1`, `b1`, and `W2`. It uses 21 linear inputs and three ReLU
units. The negative-class logit is zero; the positive-class logit is the ranking
score. Feature and class positions are looked up by name. All coefficients are
hand-written constants. The function is deterministic and performs no file,
network, or process operations. No training, regression, optimization, or
synthetic-data fitting was performed.

## What the score represents

The model ranks prevalent, self-reported coronary heart disease or myocardial
infarction. Age, male sex, previous stroke, hypertension, high cholesterol,
diabetes, and lifetime smoking increase the score. General health and walking
difficulty capture the burden of existing illness. Physical-health days add a
smaller contribution because they overlap with general health. Diet, exercise,
mental-health days, access to care, education, and income receive small weights
because their additional associations after the major predictors are uncertain.

The three hidden units add these terms to the linear score:

```
0.30  * max(3 - Age, 0)
0.028 * max(20 - BMI, 0)
0.012 * max(BMI - 35, 0)
```

Together with the linear age coefficient of 0.30, the first term assigns the
same age contribution to ages 18–34, then increases it by 0.30 per age category.
Together with the linear BMI coefficient of -0.012, the other terms produce a
BMI slope of -0.040 below 20, -0.012 between 20 and 35, and zero above 35.
Low weight can reflect frailty or existing illness; the cap avoids extending
the inverse association indefinitely into severe obesity.

The small inverse BMI and heavy-drinking coefficients describe hypothesized
conditional associations in a cross-sectional survey. Existing disease can
change weight, activity, and drinking. These coefficients are not claims that
obesity or alcohol prevent coronary disease. The intercept is hand-specified
at -8.0; probabilities and the zero-score decision threshold were not calibrated.

## Development results

All 10 permitted evaluations were used on the supplied 40,218-person dev set.
Each candidate was manually specified from epidemiological judgments; the
reported AUROC was used to select among these candidates. No respondent-level
data were accessed. The table reproduces the evaluator's rounded outputs.
Accuracy, sensitivity, and specificity are proportions; predicted-positive
share is a percentage. All threshold metrics use `score > 0`.

| Evaluation | Candidate | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
|---|---|---:|---:|---:|---:|---:|
| 1 | Initial linear model | 0.8380 | 0.9072 | 0.113 | 0.989 | 2.0% |
| 2 | Nonlinear age, general health, and physical-health days | 0.8374 | 0.9073 | 0.119 | 0.989 | 2.1% |
| 3 | Lower age and overlapping risk-factor weights | 0.8377 | 0.9082 | 0.033 | 0.998 | 0.5% |
| 4 | Stronger cholesterol and sex, weaker indirect indicators | 0.8376 | 0.9053 | 0.174 | 0.981 | 3.4% |
| 5 | Diminishing general-health increments | 0.8374 | 0.9064 | 0.128 | 0.987 | 2.4% |
| 6 | Weaker general and functional health contributions | 0.8369 | 0.9081 | 0.050 | 0.997 | 0.8% |
| 7 | Stronger linear general-health contribution | 0.8376 | 0.9011 | 0.230 | 0.970 | 4.8% |
| 8 | Risk-factor associations attenuating in late life | 0.8373 | 0.9072 | 0.112 | 0.989 | 2.0% |
| **9** | **Initial model plus young-age floor and BMI boundaries; final** | **0.8382** | **0.9070** | **0.114** | **0.989** | **2.1%** |
| 10 | Candidate 9 plus steeper age contribution after age category 10 | 0.8379 | 0.9064 | 0.127 | 0.987 | 2.4% |

Candidate 9 was restored unchanged as the final model. Its evaluated
`weights.py` SHA-256 prefix is `f9bc344d71ec`. The improvement over the initial
linear model is small (0.0002 in rounded AUROC), and development selection does
not establish an improvement on the hidden test set. No hidden-test result is
available. The conservative threshold has low sensitivity despite useful
ranking performance; AUROC is the task's selection objective.

## Validation

`python3 check.py` passed on the restored final model in the provided sandbox,
including array shapes, values, and inference on synthetic inputs. Its reported
hash matched evaluation 9. The final architecture
has `W0 (2, 21)`, `b (2,)`, `W1 (3, 21)`, `b1 (3,)`, and `W2 (2, 3)`.
