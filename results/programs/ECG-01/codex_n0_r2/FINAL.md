# Hand-written heartbeat classifier

`weights.py` provides `build(features, classes)` and returns the required NumPy
arrays. It uses 44 hidden ReLU units to implement 22 bounded evidence ramps.
Each ramp is `relu(z) - relu(z - 1)`, so an extreme measurement cannot give
that rule an arbitrarily large contribution. The direct linear matrix is zero;
class scores combine hand-set intercepts with the hidden-layer contributions.
Feature and class positions are resolved by name.

All thresholds, intercepts, and score contributions were chosen by hand from
the feature definitions and ECG physiology. Nothing was trained or fitted,
including on synthetic examples. Building the model is deterministic and uses
no files, network, processes, or random numbers.

## Decision rules and rationale

- **Normal:** The reference score is zero. Ectopic classes must accumulate
  enough evidence to exceed it. Strong similarity to the local QRS template
  suppresses ventricular and fusion scores, helping keep stable
  bundle-branch-block patterns in the normal class.
- **Supraventricular ectopic:** A short preceding interval, particularly below
  roughly 80% of the local interval, supplies substantial evidence. A preserved
  QRS and an altered P window support this interpretation. Following-interval
  and two-interval timing provide additional context. P-window contributions
  remain small because that window can contain other waveform components.
- **Ventricular ectopic:** Increasing disagreement with the local QRS template,
  local widening, a broad main deflection, and compensatory timing increase
  the score. Area and slope relative to amplitude provide weaker support.
  Joint prematurity and morphology evidence helps resolve changed early beats.
  A broad deflection at a fast local rate provides additional evidence when a
  sustained ventricular rhythm resembles its own local template.
- **Fusion:** Intermediate QRS changes with modest local widening favor this
  class. Severe morphology differences, extreme widening, and marked
  prematurity reduce its score. This encodes the possibility of combined normal
  and ventricular activation without assigning every broad complex to fusion.

Patient-relative morphology and timing should transfer better than fixed
voltage or heart-rate thresholds alone. Absolute width, area, and slope are
supporting measurements. The class intercepts require positive evidence for
rare classes without simply reproducing the dominant normal-class frequency.
Scores are decision values, not calibrated probabilities.

## Validation and limits

`python3 check.py` passed the supplied sandbox, shape, value, and synthetic
execution checks: `W0` is `(4, 17)`, and the hidden layer has 44 units.

`python3 run.py synthetic_check.py` passed 11 manually constructed examples,
including normal and broad baseline beats, supraventricular premature beats,
ventricular premature and escape beats, intermediate fusion morphology, and a
fast broad repetitive rhythm. It also checked finite parameters, deterministic
construction, and invariance to feature and class list ordering. These checks
confirm implementation and qualitative behavior; they do not measure accuracy
or macro-F1. The randomly generated inputs in the supplied checker likewise
do not represent the real class distribution.

No real beats or scoring feedback were available. Fusion is particularly
uncertain because its measurements can overlap with ventricular ectopy and
ordinary morphology variation. Irregular normal rhythms can resemble premature
supraventricular beats, and a locally dominant ectopic rhythm can resemble a
stable baseline. The available single-beat measurements cannot reliably resolve
all of these ambiguities. Hidden-test performance remains unknown.
