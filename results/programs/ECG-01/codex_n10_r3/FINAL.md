# Hand-written heartbeat classifier

The final model is in `weights.py`. `build(features, classes)` returns deterministic
NumPy arrays for the specified architecture, with 34 hidden ReLU units. Its final
SHA-256 prefix reported by the checker and evaluator is `e10bb092d8f6`.

Every coefficient is a hand-written constant or arithmetic expression. There was
no training, optimizer, regression, or access to individual ECG examples. I made
manual rule revisions using the aggregate results of the 10 permitted dev calls.
Evaluation 10 had the highest observed dev macro-F1 and is the retained model.

The hidden units implement 17 bounded cues using
`clip(z, 0, 1) = relu(z) - relu(z - 1)`. Capping each cue prevents an extreme
measurement from contributing an arbitrarily large score. The normal logit is
zero; the three ectopic classes start with negative biases and need supporting
evidence to win.

- **Normal:** Locally consistent QRS shape discourages ventricular and fusion
  predictions, helping preserve the task's inclusion of stable bundle-branch
  block in the normal class.
- **Supraventricular ectopic:** Early timing and an altered preceding P window
  support this class, while QRS changes and widening oppose it. A joint cue allows
  mild prematurity to matter when the P window changes and the QRS remains
  similar. Small P waves and slow rhythms provide additional support for
  escape or junctional beats without requiring prematurity.
- **Ventricular ectopic:** Reduced local QRS correlation, relative widening,
  a broad main deflection, and large area relative to amplitude support this
  class. Early timing followed by a pause adds evidence. Absolute width and
  area alone cannot overcome the ventricular bias.
- **Fusion:** Intermediate QRS changes with preserved atrial activity support
  this class. Severe shape disagreement, very broad deflections, and pronounced
  prematurity oppose it. This is a physiological heuristic; it did not identify
  any of the seven dev fusion beats.

Local comparisons should help accommodate differences between patients, and
timing plus morphology provides complementary evidence. However, sustained
ectopic rhythms may resemble their own local reference. The available P-window
summaries also do not establish the origin of atrial activation. These are
limitations of the rules, not resolved by the dev evaluations.

## Dev results

All calls scored 11,259 beats. Values below are exactly the rounded metrics
printed by the evaluator. N, S, V, and F follow the class order in `classes.txt`.
Full reported metrics and confusion matrices for all calls are preserved in
`dev_results.json`.

| Call | Macro-F1 | Accuracy | N F1 | S F1 | V F1 | F F1 | Main revision |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 0.4296 | 0.8708 | 0.931 | 0.022 | 0.765 | 0.000 | Initial timing and morphology rules |
| 2 | 0.4323 | 0.8705 | 0.931 | 0.100 | 0.698 | 0.000 | More permissive atrial and fusion scores |
| 3 | 0.4711 | 0.8782 | 0.934 | 0.224 | 0.726 | 0.000 | Small P waves and slow rhythms; restore fusion bias |
| 4 | 0.4821 | 0.8482 | 0.915 | 0.346 | 0.667 | 0.000 | Stronger P-change and slow-rhythm evidence |
| 5 | 0.4924 | 0.8520 | 0.917 | 0.347 | 0.705 | 0.000 | Stronger ventricular separation; atrial support for fusion |
| 6 | 0.4796 | 0.8309 | 0.906 | 0.323 | 0.689 | 0.000 | Relative P size, slow slope, and widening fusion cue |
| 7 | 0.4878 | 0.8503 | 0.916 | 0.347 | 0.688 | 0.000 | Remove unsuccessful cues; try prominent P and negative QRS |
| 8 | 0.4856 | 0.8495 | 0.914 | 0.477 | 0.551 | 0.000 | Mild prematurity combined with P change |
| 9 | 0.5282 | 0.8503 | 0.913 | 0.475 | 0.724 | 0.000 | Require QRS similarity for the joint atrial cue |
| **10** | **0.5397** | **0.8674** | **0.925** | **0.465** | **0.769** | **0.000** | Reduce isolated P-change evidence; final model |

Final per-class metrics:

| Class | Recall | Precision | F1 |
|---|---:|---:|---:|
| normal | 0.930 | 0.919 | 0.925 |
| supraventricular_ectopic | 0.449 | 0.482 | 0.465 |
| ventricular_ectopic | 0.722 | 0.823 | 0.769 |
| fusion | 0.000 | 0.000 | 0.000 |

Final confusion matrix, with true classes in rows and predicted classes in columns:

| True / predicted | N | S | V | F |
|---|---:|---:|---:|---:|
| N | 9064 | 675 | 4 | 0 |
| S | 775 | 637 | 7 | 0 |
| V | 17 | 8 | 65 | 0 |
| F | 3 | 1 | 3 | 0 |

The final model made no fusion predictions on dev. The small dev support for
ventricular ectopy (90) and fusion (7), and manual selection using these same
six dev patients, limit conclusions about unseen patients. No hidden-test
evaluation was performed.

## Validation

`python3 check.py` passed for the final model: `W0 (4, 17)`, `b (4,)`,
`W1 (34, 17)`, `b1 (34,)`, and `W2 (4, 34)`.

`python3 run.py synthetic_checks.py` confirmed deterministic construction and
correct handling of reversed feature and class order. Constructed examples
produced normal, stable bundle-branch-block normal, premature atrial,
premature ventricular, ventricular escape, and fusion predictions as intended.
Those examples check rule behavior only; they are not estimates of real-data
performance and were not used for fitting.
