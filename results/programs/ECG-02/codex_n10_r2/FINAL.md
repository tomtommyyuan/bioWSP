# Hand-written atrial fibrillation detector

The final model is in `weights.py`. It uses 32 ReLU units, a zero linear
matrix, and hand-written float64 constants. `build(features, classes)` looks
up both features and classes by name and returns the five required arrays.
It is deterministic and performs no file access, networking, process creation,
training, or parameter fitting. Development evaluations were used to compare
manually specified variants; no optimization or regression was performed.

## What the score measures

Each pair of hidden units implements a bounded linear ramp:
`gain * clip((measurement - low) / (high - low), 0, 1)`.
A measurement can also be a linear combination of features. The other-rhythm
logit is zero; the AF logit, and hence the score, is the sum of these ramps
and the fixed bias of -6.1.

- Broad RR variability increases the score through CV, rate-relative MAD,
  pNN20, pNN50, and histogram entropy. Two MAD ramps account approximately
  for the dependence of absolute deviations on heart rate. MAD helps
  distinguish persistent irregularity from isolated premature or missed beats.
- Turning points near the rate expected for a random sequence support AF.
  Nearly alternating intervals and RMSSD/SD substantially above sqrt(2)
  reduce the score, addressing bigeminy. Low RMSSD relative to SD penalizes
  slowly varying, correlated intervals such as respiratory sinus arrhythmia.
- SD disproportionately large relative to MAD, or a wide RR distribution
  with low histogram entropy, reduces the score. These patterns can arise
  from sparse ectopy, detection errors, or discrete flutter conduction ratios.
  Extreme CV receives a small bounded penalty.
- Repeatable pre-beat morphology strongly reduces the score: the correlation
  penalty grows from zero at 0.05 to eight score units at 0.85. The pre-beat
  amplitude penalty is smaller, growing to 1.6 units between 0.04 and 0.18 mV.
  Correlation avoids dependence on signal gain; amplitude provides supporting
  evidence but is less reliable in these uncalibrated recordings.
- Fewer than five detected beats lose up to two score units because the
  remaining measurements are imputed and cannot establish an AF pattern.

AF commonly combines diffuse, irregular ventricular timing with absent
repeatable P waves. Requiring both types of evidence should distinguish it
from regular flutter, organized rhythms with ectopy, and sinus variability.
The bounded contributions limit the influence of extreme measurements.

## Development results

Exactly ten development evaluations were used, each on 3,681 windows.
Changes in this table are relative to the preceding evaluation.

| Call | Hand-written change | AUPRC | AUROC | Sensitivity | Specificity | Predicted AF |
|---|---|---:|---:|---:|---:|---:|
| 1 | Initial RR, morphology, and artifact rules | 0.6976 | 0.9739 | 0.816 | 0.956 | 10.1% |
| 2 | Correlation penalty gain: 1.4 to 3 | 0.7393 | 0.9775 | 0.761 | 0.960 | 9.3% |
| 3 | Correlation gain 4, starting at 0.05; amplitude gain 0.8 | 0.7795 | 0.9801 | 0.676 | 0.969 | 7.9% |
| 4 | Add high RMSSD/SD alternation penalty | 0.7964 | 0.9824 | 0.676 | 0.975 | 7.3% |
| 5 | Add low-entropy/high-SD penalty | 0.8102 | 0.9840 | 0.676 | 0.977 | 7.1% |
| 6 | Correlation penalty gain: 4 to 6 | 0.8341 | 0.9858 | 0.629 | 0.985 | 6.0% |
| 7 | Replace single MAD ramp with two rate-relative ramps | 0.8428 | 0.9866 | 0.658 | 0.985 | 6.2% |
| 8 | Remove amplitude contribution | 0.8212 | 0.9851 | 0.673 | 0.982 | 6.7% |
| 9 | Restore amplitude gain 0.8; correlation gain 8 | 0.8579 | 0.9878 | 0.588 | 0.991 | 5.2% |
| **10** | **Amplitude penalty gain: 0.8 to 1.6; final model** | **0.8696** | **0.9887** | **0.562** | **0.994** | **4.7%** |

The evaluator did not print accuracy. The final evaluated weights hash prefix
is `8b26c62c0844`. The final model had the highest observed development AUPRC.
The zero-score threshold is conservative and was not calibrated; scores are
ranking values, not probabilities. Development results come from only three
records with about 7% AF prevalence, so they do not establish performance on
the hidden test records. Morphology also remains sensitive to lead placement,
rate, and signal quality.

## Validation

`python3 check.py` passed on the final weights. The array shapes are
`W0=(2,14)`, `b=(2,)`, `W1=(32,14)`, `b1=(32,)`, and `W2=(2,32)`.

`python3 run.py validate_model.py` passed deterministic synthetic checks:
an irregular RR sequence with weak atrial consistency ranked above the same
sequence with organized atrial morphology, regular sinus rhythm, slow sinus
modulation, isolated ectopy, bigeminy, and regular rhythm without clear P waves.
Bigeminy and regular rhythm remained negative even with weak P-wave evidence.
The script also checked feature/class reordering, determinism, finite float64
weights, and array shapes. These are constructed examples, not real-data tests.
