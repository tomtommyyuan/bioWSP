# Hand-written heartbeat classifier

`weights.py` implements 24 bounded evidence rules using 48 ReLU units. All
thresholds and class scores are hand-set constants. `build()` uses only its
feature/class names and NumPy; it has no file access, randomness, or fitting.

The normal logit is zero. Each ectopic class starts with a negative offset and
must accumulate enough evidence to win:

- **Normal:** a QRS closely matching neighbouring beats strongly discourages
  ventricular and fusion predictions. This protects stable bundle-branch block,
  which the task explicitly groups with normal beats.
- **Supraventricular ectopic:** an early beat with a preserved QRS is the main
  pattern. Altered P-wave correlation and a shortened two-interval total add
  support. Tiny absolute timing advances and two adjacent short intervals reduce
  confidence.
- **Ventricular ectopic:** substantial local QRS change, widening, a broad main
  deflection, and a following pause contribute evidence. Area and slope relative
  to amplitude, and negative QRS polarity, contribute smaller amounts. Markedly
  abnormal morphology can identify a ventricular beat without prematurity.
- **Fusion:** a definite but intermediate morphology change with moderate
  widening can win this class. Severe shape changes, extreme widening, and very
  early timing favour ventricular ectopy instead.

Every rule uses `clip(z, 0, 1) = relu(z) - relu(z - 1)`, so extreme individual
measurements have bounded influence. Absolute P-wave amplitude and ST/T mean are
unused because their interpretation depends strongly on patient morphology and
overlap with adjacent beats. The supplied QRS slope-extent width gets less weight
than local similarity and main-deflection width.

These rules should transfer better across patients than fixed absolute QRS-width
or voltage cutoffs alone. Fusion, aberrated atrial beats, sustained ectopic
rhythms, and irregular normal rhythms remain intrinsically difficult with this
feature set. No measured macro-F1 or other performance claim is available: no
real beats, labels, or evaluation feedback were accessed.

Validation completed successfully:

- `python3 check.py`: accepted all array shapes and values and ran the supplied
  random synthetic checks; the hidden layer has 48 units.
- `python3 run.py validate_model.py`: passed nine fixed physiological examples,
  exact repeat-build determinism, and feature/class reordering checks. These
  examples verify intended rule behaviour, not predictive performance. No
  weights were fitted or adjusted using them.
