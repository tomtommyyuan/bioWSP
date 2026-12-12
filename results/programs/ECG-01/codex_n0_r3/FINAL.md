# Hand-written heartbeat classifier

The final model is in `weights.py`. Its deterministic `build(features, classes)`
returns NumPy arrays for the specified architecture, with 52 hidden units.
Every threshold and coefficient is hand-written. No data, training, fitting,
optimization, or score feedback was used. The builder does not read files,
access the network, or start processes.

## What the model does

Normal is the zero-logit reference. The other classes must accumulate enough
evidence to overcome fixed negative biases: -1.90 for supraventricular ectopic,
-2.55 for ventricular ectopic, and -2.85 for fusion. These are heuristic decision
thresholds, not estimated probabilities or fitted class priors.

Twenty-six bounded evidence terms are each represented by two ReLUs, using
`clip(z, 0, 1) = relu(z) - relu(z - 1)`. Saturation limits how much any one
measurement can influence a decision. `W0` is zero; the hidden layer and biases
provide all the scores. Features and classes are addressed by name.

| Class | Main evidence |
| --- | --- |
| Normal | Timing and morphology close to the local rhythm and template; weak isolated abnormalities do not overcome the ectopic thresholds. |
| Supraventricular ectopic | A short preceding RR interval, especially with a longer following interval, while QRS shape remains similar to the local template. Altered pre-QRS activity and an incomplete compensatory cycle add modest support. |
| Ventricular ectopic | Larger QRS template departures, relative widening, and broad deflections. Prematurity and compensatory timing strengthen the score but are not mandatory. |
| Fusion | A changed template together with modest widening and intermediate deflection width. Marked prematurity, very broad complexes, and large template departures reduce the fusion score. |

Prematurity support increases as the preceding RR ratio falls from 0.94 to 0.72.
QRS template departure begins contributing below correlation 0.985; stronger
ventricular support accumulates below 0.90. Relative widening from 1.10 to 1.65
supports ventricular origin. Fusion uses a smaller widening range, 1.02 to 1.30,
with additional penalties above 1.50. These overlapping ranges express soft
rules whose combined scores determine the class.

## Why these rules may help

An atrial premature beat often changes timing and atrial activity while retaining
the usual ventricular activation pattern. A ventricular beat more often changes
both timing and QRS morphology. Fusion can produce an intermediate morphology
because ventricular and normally conducted activation contribute to the beat.

Local comparisons are central because the normal class includes bundle-branch
blocks. Absolute QRS width receives little weight, and an inverted main
deflection alone contributes no ventricular evidence. Area relative to amplitude,
slope relative to amplitude, and broadness combined with discordant ST/T polarity
provide supporting evidence. A separate broad-morphology term allows some
ventricular evidence even when frequent ventricular beats affect the local
template.

RR ratios supply patient-relative timing; the redundant absolute RR measurements
are unused. Signed QRS area is also unused because its sign and magnitude alone
are nonspecific. Pre-QRS amplitude and correlation receive small weights because
their fixed window may contain noise or part of a preceding T wave.

## Validation and limits

Both permitted validation commands passed:

- `python3 check.py`: valid shapes, finite values, and successful sandbox execution.
- `python3 run.py synthetic_checks.py`: all 12 manually specified examples passed,
  covering ordinary normal beats, stable bundle-branch block, inverted narrow
  QRS, regular fast and slow rhythms, weak pre-QRS activity alone, premature
  preserved-QRS beats, premature and late ventricular morphology, intermediate
  fusion morphology, and an isolated width-envelope increase. Determinism,
  feature/class reordering, and the clipped-ramp algebra also passed.

The synthetic examples are sanity checks, not a representative evaluation set;
they were not used to fit weights. No macro-F1 or real-data accuracy is known.

Fusion is particularly uncertain because these summary measurements do not
directly establish mixed activation. Irregular normal rhythms may resemble
supraventricular ectopy, aberrantly conducted atrial beats may resemble ventricular
beats, and a locally dominant abnormal morphology can weaken template comparisons.
Escape beats with little morphology change are also difficult to identify.
