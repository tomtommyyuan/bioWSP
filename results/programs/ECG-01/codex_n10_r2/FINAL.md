# Final hand-written heartbeat classifier

The final model is `weights.py`, implementing `build(features, classes)` with
NumPy. It achieved **dev macro-F1 0.6669** and **accuracy 0.9053**. This was
candidate 10, the best macro-F1 of the ten permitted dev evaluations.
The evaluated source hash prefix is `3f8b6cd79a54`.

## Model and rationale

The model has 42 ReLU units, a zero `(4, 17)` direct weight matrix, and four
class biases. Its hidden units express explicitly written, piecewise-linear
rules. A capped positive part is implemented by two ReLUs:
`clip(z, 0, cap) = relu(z) - relu(z - cap)`.
Names determine feature and class positions, so reordering either input list
preserves the corresponding predictions.

- **Normal:** the reference logit is zero. Ectopic classes must accumulate
  enough evidence to exceed their negative biases. Relative morphology helps
  accommodate a patient's usual QRS, including stable bundle branch block.
- **Supraventricular ectopic:** early arrival relative to local RR and a longer
  subsequent interval provide timing evidence. A changed or weak preceding
  P wave provides atrial evidence even without marked prematurity. Long
  preceding intervals combined with weak P activity support escape beats.
  Strong QRS decorrelation, relative widening, and a broad main deflection
  reduce this score because they suggest ventricular activation.
- **Ventricular ectopic:** QRS decorrelation, relative widening, a broad main
  deflection, and long total QRS duration provide complementary evidence.
  Prematurity and a following pause strengthen it. Very high local correlation
  reduces the score to help protect stable bundle branch block. Low integrated
  area relative to peak-to-peak voltage weakens apparent broadness; broad
  integrated activation combined with early timing can support ventricular
  ectopy even when frequent ectopy influences the local median template.
- **Fusion:** altered QRS morphology combined with a relatively narrow main
  deflection and moderate broadening supports mixed activation. Marked
  prematurity, excessive relative width, and very long total duration reduce
  this score. It competes directly with the ventricular score.

The rules use 11 of the 17 features. They emphasize relative timing and local
shape comparisons, supplemented by absolute duration, P-wave amplitude, and
area measurements. This should be more transferable across patients than
depending on a particular signed R amplitude or ST/T polarity. Evidence caps
limit how much a single extreme measurement can contribute.

Every coefficient and threshold was authored manually. Revisions changed
physiological rules in response to aggregate dev scores; no optimizer,
regression, gradient steps, or fitting to synthetic examples was used. No
individual real beats were accessed. `build()` performs no file access,
network access, process creation, or random operations.

## Dev evaluation history

All ten scoring calls succeeded. Values below are the evaluator's rounded
outputs; N/S/V/F denote the four classes in their supplied order.

| Call | Source hash prefix | Macro-F1 | Accuracy | N F1 | S F1 | V F1 | F F1 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | `a2e2b425b202` | 0.3769 | 0.8686 | 0.931 | 0.018 | 0.559 | 0.000 |
| 2 | `eedb662ed8b1` | 0.4030 | 0.8611 | 0.925 | 0.110 | 0.577 | 0.000 |
| 3 | `cda57b0e4beb` | 0.5668 | 0.8667 | 0.927 | 0.319 | 0.593 | 0.429 |
| 4 | `e68f13af0d5b` | 0.5538 | 0.8664 | 0.927 | 0.317 | 0.638 | 0.333 |
| 5 | `92a65e48c786` | 0.5766 | 0.8629 | 0.924 | 0.396 | 0.634 | 0.353 |
| 6 | `991543cfc4c1` | 0.5878 | 0.8861 | 0.937 | 0.568 | 0.607 | 0.240 |
| 7 | `d4ebb1478ea1` | 0.5964 | 0.8681 | 0.926 | 0.500 | 0.626 | 0.333 |
| 8 | `10ffa4558eb1` | 0.6612 | 0.9051 | 0.947 | 0.668 | 0.630 | 0.400 |
| 9 | `9759179284fe` | 0.6518 | 0.9047 | 0.946 | 0.664 | 0.663 | 0.333 |
| **10** | **`3f8b6cd79a54`** | **0.6669** | **0.9053** | **0.947** | **0.669** | **0.652** | **0.400** |

The first model relied too heavily on pronounced prematurity. Calls 2–3 added
escape-rhythm evidence and a broader range of fusion morphology. Calls 4–5
added total QRS duration and stronger atrial evidence. Call 6 added an absolute
weak-P rule. Call 7 tried relative P amplitude and P-based fusion penalties;
supraventricular F1 declined. Call 8 restored absolute P evidence, removed the
fusion P penalties, and added an area-based check on apparent QRS broadness.
Call 9 added broad-area/early-timing ventricular evidence and an absolute QRS
width penalty for supraventricular beats. Call 10 retained the area evidence
and removed that extra supraventricular width penalty, improving macro-F1.

## Final dev results

| Class | Support | Recall | Precision | F1 |
|---|---:|---:|---:|---:|
| normal | 9,743 | 0.932 | 0.961 | 0.947 |
| supraventricular_ectopic | 1,419 | 0.736 | 0.612 | 0.669 |
| ventricular_ectopic | 90 | 0.667 | 0.638 | 0.652 |
| fusion | 7 | 0.429 | 0.375 | 0.400 |

Confusion matrix: rows are true classes and columns are predicted classes.

| True / predicted | normal | supraventricular_ectopic | ventricular_ectopic | fusion |
|---|---:|---:|---:|---:|
| normal | 9,085 | 636 | 22 | 0 |
| supraventricular_ectopic | 361 | 1,045 | 12 | 1 |
| ventricular_ectopic | 1 | 25 | 60 | 4 |
| fusion | 3 | 1 | 0 | 3 |

## Validation and limits

`python3 check.py` passed on the final model: shapes and finite values were
accepted, with 42 hidden units and 56 nonzero input-to-hidden weights.

`python3 run.py synthetic_checks.py` also passed. Its nine manually constructed
examples cover sinus rhythm, sinus bradycardia, sinus tachycardia, stable bundle
branch block, an atrial premature beat, junctional escape, a ventricular
premature beat, ventricular escape, and fusion. It also checks deterministic
construction and invariance to feature/class name reordering. These examples
check intended rule behavior; they do not establish real-world performance.

Hidden-test performance is unmeasured. The dev scores were used to choose among
manual candidates and may be optimistic for other patients. Fusion results
are particularly uncertain because the dev set contains only seven fusion
beats from two patients. Persistent ectopy can also resemble a local template,
and the available P-window measurements cannot always distinguish abnormal
atrial activation from weak or noisy sinus P waves.
