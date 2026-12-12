The final model is in `weights.py`. It is the candidate from dev evaluation 7,
which had the highest observed **AUROC, 0.8519**, with **AUPRC 0.6134**.
The final checker confirmed its SHA-256 prefix is `8390f6564eb0`, matching
that evaluation. All 10 permitted dev evaluations were used.

The model implements the requested architecture with 64 hidden ReLU units,
zero linear weights, and a bias of -1.5 for `mi_statement`. The other class's
logit is zero. Each pair of hidden units implements a bounded ramp:
`weight * clip((a @ x + offset) / width, 0, 1)`. Bounding contributions
limits the influence of extreme waveform measurements. All coefficients
and thresholds are hand-written constants; there is no training, regression,
optimization, or fitting to synthetic examples. Manual candidates were
compared using only the permitted aggregate dev feedback. `build()` uses
NumPy and feature/class names, with no file access, network, or processes.

The main evidence is loss of initial ventricular forces, consistent with
old infarction as well as infarction accompanied by current ST/T changes:

- **Q/QR/QS morphology:** regional scores combine the initial turning point,
  dominant deflection, and terminal turning point in inferior, anterior, and
  lateral leads. They account for ECGdeli's signed dominant-deflection
  convention: a negative value of `R_Amp` is not automatically a pathological
  Q wave. A small initial positive deflection or a negative initial turning
  point supplies stronger evidence than a negative main deflection alone.
- **Small initial R waves:** for II, aVF, V2, V3, and V4, the model adds
  `weight * [clip((t - Q) / t, 0, 1) - clip(R / t, 0, 1)]`.
  With a negative main deflection, ECGdeli's Q measurement commonly represents
  the initial positive r wave. An upright main R cancels the deficit score
  once it reaches the threshold. Thresholds are 0.12 mV in II/aVF, 0.20 mV
  in V2, 0.30 mV in V3, and 0.40 mV in V4. These are approximate morphology
  heuristics, not diagnostic criteria validated for this toolbox.
- **Delayed transition:** negative main deflections in V4 and V5 provide
  modest additional support. V3 is omitted from this term because a negative
  dominant deflection there is common in the supplied feature description.
- **Repolarization:** regional T inversion, inferior ST elevation with
  reciprocal aVL depression, anterior/lateral ST elevation, and lateral ST
  depression provide smaller contributions. Anterior ST thresholds allow for
  the substantial positive offsets in the supplied ECGdeli summary.
- **Conduction confounding:** a small penalty increases between 180 and
  230 ms of toolbox QRS duration, since wide complexes can mimic infarct
  morphology. The cutoffs reflect the supplied measurement scale rather than
  textbook manually measured QRS durations.

P-wave measurements, heart-axis codes, and other global intervals have zero
weight. Multiple involved leads accumulate evidence, while lead III and V1
individually receive less weight because their patterns are less specific.
There is no strict requirement that two contiguous leads be abnormal.

These features should help rank records with infarction interpretations
because they emphasize persistent QRS changes rather than requiring acute
ST elevation. Remaining limitations include absent Q-wave duration, ambiguous
turning-point measurements, lead placement effects, conduction abnormalities,
and non-infarction ST/T changes. The score is not a calibrated probability or
a diagnosis of acute MI; its fixed zero threshold was not optimized.

The following are all observed dev results, on 2,183 records. Sensitivity and
specificity use `score > 0`. Changes are relative to the candidate indicated
in the second column; discarded changes were reverted.

| Evaluation | Manual candidate | AUROC | AUPRC | Sensitivity | Specificity | Predicted positive |
|---|---|---:|---:|---:|---:|---:|
| 1 | Initial morphology, transition, ST/T, and QRS-duration model | 0.8146 | 0.5552 | 0.515 | 0.879 | 21.8% |
| 2 | From 1: remove ST/T contributions | 0.8069 | 0.5589 | 0.398 | 0.921 | 15.8% |
| 3 | From 1: broaden anterior relative-amplitude criteria | 0.8083 | 0.5399 | 0.574 | 0.843 | 26.0% |
| 4 | From 1: add small-initial-R terms in V2–V4 | 0.8257 | 0.5792 | 0.609 | 0.839 | 27.2% |
| 5 | From 4: add small-initial-R terms in II/aVF; remove V3 transition term | 0.8468 | 0.6006 | 0.626 | 0.851 | 26.7% |
| 6 | From 5: increase small-initial-R weights | 0.8479 | 0.6080 | 0.720 | 0.823 | 31.1% |
| **7** | **From 6: reduce main-deflection coefficients in inferior/anterior morphology; selected final model** | **0.8519** | **0.6134** | **0.672** | **0.846** | **28.2%** |
| 8 | From 7: narrow small-initial-R amplitude thresholds | 0.8495 | 0.6127 | 0.624 | 0.869 | 25.3% |
| 9 | From 7: double ST/T contributions | 0.8467 | 0.5999 | 0.746 | 0.789 | 34.4% |
| 10 | From 7: halve ST/T contributions | 0.8494 | 0.6149 | 0.643 | 0.867 | 25.9% |

Evaluation 10 had slightly higher AUPRC, but evaluation 7 was selected because
AUROC is the requested objective. The evaluator did not print accuracy, so
no accuracy value is inferred here. These are dev selection results; hidden
test performance has not been observed.

Final validation passed with `python3 check.py`: W0 has shape (2, 93), H is
64, and W1 has 136 nonzero entries. `python3 run.py synthetic_checks.py` also
passed. Those checks use only invented ECGs and verify deterministic builds,
finite weights, feature/class permutation consistency, and expected ranking
of example morphologies. Final synthetic scores were normal -1.5000,
anterior scar 1.9839, inferior scar 0.4878, and isolated lead-III change
-1.0847. Synthetic examples were used only for sanity checks, not fitting.
