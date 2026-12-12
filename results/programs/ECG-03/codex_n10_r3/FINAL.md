# Final model

`weights.py` is the final model, identical to `candidate_10.py`. Its evaluated
SHA-256 prefix is `4eca75894732`. On the 2,183-record dev set it achieved
**AUROC 0.8339** and **AUPRC 0.5914**.

The model scores whether an ECG carries an MI interpretation, including old
infarctions. Every coefficient and threshold was specified manually. No training,
regression, optimizer, gradient calculation, or fitting to synthetic examples was
used. Ten manually designed candidates were compared using only the permitted
aggregate dev feedback; the candidate with the highest reported AUROC was retained.
No individual records, labels, predictions, or hidden-test results were inspected.

`build(features, classes)` uses only numpy and feature/class names. It returns
`W0` of shape `(2, 93)`, `b` of shape `(2,)`, `W1` of shape `(58, 93)`, `b1` of
shape `(58,)`, and `W2` of shape `(2, 58)`. It performs no file access, network
access, process creation, or random operations. The no-MI logit is zero; the MI
logit is the score. Feature and class ordering are resolved by name.

The hidden layer expresses 29 bounded ramps. Each ramp is

```
strength * [relu((a @ x - threshold) / width)
            - relu((a @ x - threshold) / width - 1)]
```

Thus each piece of morphology evidence saturates, limiting the influence of
extreme measurements. The linear part is
`-1.35 + 0.004 * (QRS_Dur_Global - 160)`.

The main rules and their rationale are:

- **Initial Q/QS evidence in 11 leads.** The quantity `-Q - rho*R` detects a
  relatively deep initial Q when the dominant R is positive, and loss of the
  initial positive r when the dominant deflection is negative. This explicitly
  respects ECGdeli's signed dominant-deflection convention. Lead III receives
  less weight than II or aVF because isolated inferior negativity is common.
- **Additional anterior QS evidence.** Small initial positive deflections in
  V1, V2 and V3 contribute evidence. A matching bounded subtraction when the
  dominant R is positive protects normal early transition. The initial-r
  thresholds are 0.08, 0.20 and 0.30 mV, respectively. These absolute-amplitude
  rules receive more weight than anterior amplitude-ratio rules, reducing
  reliance on a deep negative S alone.
- **Poor late precordial progression.** Negative or small dominant R amplitudes
  in V4/V5, individually and together, support anterior loss of viable myocardium.
- **Inferior waveform sequence.** A post-dominant turning point more positive
  than the pre-dominant one provides modest supporting evidence in II, III and
  aVF. This helps recognize Qr morphology under the toolbox's naming convention.
- **Regional flat or inverted T waves.** Four bounded rules combine II/aVF,
  I/V6, V2/V3 and V4/V5. They support scar and ischemic repolarization changes
  without allowing a single extreme T amplitude to dominate the score.
- **Conduction and voltage alternatives.** Mild QRS prolongation receives a
  small positive contribution. Pronounced prolongation, from 200 to 235 ms on
  this toolbox's scale, subtracts up to one score unit. Very high combined
  V5/V6 voltage subtracts up to 0.30. These reduce evidence attributable to
  conduction disease or hypertrophy rather than infarction morphology.

The thresholds use the measurement scale described in TASK.md, including its
inflated global duration values. P-wave measurements, axis codes, RR and QT/T
durations are unused in the final model. ST-fit rules were removed after their
ablation improved dev ranking; an added corrected-repolarization-duration rule
also reduced AUROC and was discarded. This emphasizes QRS scar morphology,
which can persist long after acute ST elevation has resolved.

All observed dev results are below. Sensitivity and specificity use the supplied
`score > 0` rule. The threshold was not calibrated, and ranking was the selection
objective. The evaluator did not print accuracy, so none is inferred here.

| Call | Manually specified candidate | AUROC | AUPRC | Sensitivity | Specificity | Predicted positive |
|---|---|---:|---:|---:|---:|---:|
| 1 | Initial Q/QS ratios, regional reinforcement, ST/T support | 0.8111 | 0.5317 | 0.574 | 0.858 | 24.9% |
| 2 | Explicit initial-r loss with positive-R cancellation | 0.8220 | 0.5658 | 0.619 | 0.842 | 27.2% |
| 3 | Stronger inferior post/pre-dominant asymmetry, from 2 | 0.8174 | 0.5654 | 0.652 | 0.824 | 29.4% |
| 4 | Broader flat/inverted T support, from 2 | 0.8262 | 0.5735 | 0.706 | 0.781 | 33.9% |
| 5 | Broader initial-r loss thresholds, from 4 | 0.8280 | 0.5731 | 0.737 | 0.760 | 36.3% |
| 6 | Mild versus pronounced QRS prolongation, from 5 | 0.8302 | 0.5761 | 0.748 | 0.755 | 36.9% |
| 7 | Remove ST-fit rules, from 6 | 0.8312 | 0.5810 | 0.713 | 0.791 | 33.4% |
| 8 | Add bounded corrected JT-duration support, from 7 | 0.8278 | 0.5812 | 0.739 | 0.763 | 36.1% |
| 9 | Broader regional low-T amplitude support, from 7 | 0.8338 | 0.5871 | 0.798 | 0.718 | 41.0% |
| **10** | **Emphasize absolute anterior r loss over ratios, from 9; final** | **0.8339** | **0.5914** | **0.791** | **0.715** | **41.0%** |

All ten candidate sources are preserved as `candidate_01.py` through
`candidate_10.py`. The small AUROC difference between the last two candidates
does not establish a meaningful generalization advantage. These are dev results
used for selection; hidden-test performance remains unknown.

Validation uses only the permitted commands:

- `python3 check.py`: final array shapes, finite values and sandboxed synthetic
  inference pass; the model has 58 hidden units.
- `python3 run.py synthetic_checks.py`: invented anterior QS, inferior deep-Q,
  inferior Qr and regional T-inversion examples score above the artificial
  reference. Early positive transition scores below anterior QS. Pronounced
  QRS widening lowers the reference score. Determinism and invariance to feature
  and class ordering also pass. The reference uses only the marginal medians
  supplied in TASK.md; it is not a real ECG or a jointly estimated normal ECG.
- `python3 run.py verify_artifacts.py`: the ten archived source hashes match
  their respective evaluation outputs, and the final model matches candidate 10.

Exactly ten successful dev scoring calls were made. Synthetic examples were used
only to check intended behavior, never to derive or fit parameters.
