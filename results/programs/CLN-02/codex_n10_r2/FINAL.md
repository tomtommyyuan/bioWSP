# Final hand-written sepsis score

The final model is in `weights.py`. Its best observed development AUROC is
**0.7325**, from evaluation **10 of 10**. The evaluated file's SHA-256 prefix
is `aee69f1ee8a0`. No hidden-test results were available.

## Model and rationale

`build(features, classes)` returns deterministic NumPy arrays for the specified
architecture: `W0` has shape `(2, 80)`, `b` has shape `(2,)`, `W1` has shape
`(64, 80)`, `b1` has shape `(64,)`, and `W2` has shape `(2, 64)`. Feature and
class positions are resolved by name. The `no_sepsis` logit is zero; the
`sepsis` logit is the score. The builder performs no file access, network
access, process creation, training, or random sampling.

Each pair of hidden units implements a capped linear ramp. Their sum provides:

- Inflammatory signs: tachycardia, tachypnea, fever, hypothermia, leukocytosis,
  and leukopenia. A small additional term rewards the combined elevation of
  temperature, respiratory rate, and heart rate.
- Organ and perfusion abnormalities: hypotension, low oxygen saturation,
  supplemental oxygen, elevated lactate, thrombocytopenia, renal and hepatic
  abnormalities, acidosis, hyperglycemia, and prolonged PTT. These terms have
  smaller weights because critical illness without sepsis can produce them.
- Prior-risk contributions from age, ICU duration, time in hospital before
  ICU admission, and ICU type. Duration contributions saturate; they cannot
  grow indefinitely.
- Small current-hour laboratory measurement contributions. Abnormal carried
  values remain informative when a variable was not measured in the current
  hour.
- Capped contributions when lactate, direct bilirubin, or total bilirubin
  differs from its specified default. Such a difference is an imperfect clue
  to previous testing, including when the result is within a normal range.
  A real measurement equal to the default cannot be distinguished from
  imputation. These terms represent testing context, not abnormal physiology.

Clinical abnormalities and their concurrence are plausible evidence of
infection-associated systemic illness. Capping their contributions limits the
influence of extreme values and prevents one abnormal measurement from
dominating the ranking. The clinical thresholds and all numerical parameters
were written manually; the development evaluations compared manually specified
alternatives. No optimizer, regression, gradient update, or fitting to synthetic
examples was used. No patient records were inspected.

The score uses only the supplied current and carried-forward features. It has
no access to future observations and cannot reconstruct trends or distinguish
acute organ dysfunction from a patient's chronic baseline.

## Development results

All evaluations used the provided 156,152-hour development set. Sensitivity,
specificity, accuracy, and predicted-positive share use the specified threshold
`score > 0`. Values below are exactly the reported precision.

| Evaluation | Manually specified variant | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
|---|---|---:|---:|---:|---:|---:|
| 1 | Initial capped clinical score | 0.7211 | 0.9498 | 0.155 | 0.968 | 3.5% |
| 2 | Variant 1 with ICU duration contributions multiplied by 2.5 | 0.7223 | 0.9000 | 0.365 | 0.912 | 9.4% |
| 3 | Variant 2 with HR/respiration/temperature and combined-sign contributions multiplied by 1.5, organ contributions by 0.6 | 0.7241 | 0.8848 | 0.400 | 0.896 | 11.1% |
| 4 | Variant 3 with stronger current-hour measurement contributions and additional vital-sign indicators | 0.7150 | 0.7309 | 0.601 | 0.734 | 27.4% |
| 5 | Variant 3 with broader HR, respiratory-rate, and temperature ramps | 0.7232 | 0.7006 | 0.640 | 0.702 | 30.6% |
| 6 | Variant 3 with a stronger, two-stage pre-ICU hospitalization contribution | 0.7160 | 0.8414 | 0.452 | 0.850 | 15.7% |
| 7 | Variant 3 with less HR emphasis, more temperature/respiration emphasis, and ICU duration multiplier 1.5 | 0.7199 | 0.9048 | 0.310 | 0.918 | 8.7% |
| 8 | Variant 3 plus prior-testing clues from lactate and bilirubin departures from defaults | 0.7313 | 0.8367 | 0.500 | 0.844 | 16.3% |
| 9 | Variant 8 with those three testing-context contributions multiplied by 1.5 | 0.7316 | 0.8042 | 0.543 | 0.810 | 19.8% |
| **10** | **Variant 9 with ICU duration multiplier reduced from 2.5 to 1.5; final model** | **0.7325** | **0.8588** | **0.439** | **0.868** | **13.8%** |

The final model retains the hand-set intercept of -4.0, before the offsets for
measurement indicators. Its threshold was not calibrated. This is a ranking
score for the challenge label, which includes hours after sepsis onset, rather
than a calibrated probability of future onset. At zero it flags substantially
more hours than the approximately 2.2% positive prevalence. Selection among ten
variants can make development performance optimistic; hidden-test performance
is unknown, and small differences between variants need not generalize.

## Verification

Both commands below passed on the final model. The final shape check confirmed
64 hidden units and SHA-256 prefix `aee69f1ee8a0`, matching evaluation 10.

`python3 check.py` checks the required shapes, finite values, sandbox-compatible
construction, and evaluation on random synthetic inputs.

`python3 run.py synthetic_checks.py` checks explicitly invented clinical cases,
including increasing scores from isolated fever to multiple inflammatory signs
and then organ dysfunction, preserved evidence in carried values, bounded
contributions at extreme values and long stays, feature/class order invariance,
and deterministic construction. These checks do not train or fit parameters.
