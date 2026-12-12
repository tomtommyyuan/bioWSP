# Hand-written heartbeat classifier

The final model is in `weights.py`. Its `build(features, classes)` returns
deterministic NumPy arrays for the specified model, using 34 ReLU units. The
direct linear weights are zero. All coefficients, thresholds, and class biases
are explicit hand-written constants; no training, optimization, regression, or
access to individual real beats was used. `build()` performs no file access,
network access, or process creation.

## What it does

Each pair of hidden units implements bounded evidence:
`relu(z) - relu(z - cap)`. Bounding contributions prevents a single extreme
measurement from overwhelming the remaining cues. Class 0 has score zero;
the other classes must accumulate enough evidence to exceed their negative
biases. Feature and class names determine array indices.

- **Normal:** the default when timing and morphology lack evidence of ectopy.
  A close match to the local QRS template inhibits ventricular classification,
  helping preserve normal classification for stable bundle-branch-block beats.
- **Supraventricular ectopic:** supported by an early preceding interval,
  a following interval longer than the preceding one, and a changed P-wave
  window. QRS dissimilarity, broad main deflections, and large QRS area with
  slow slopes oppose this classification. A sharp main deflection within a
  long measured QRS allows some aberrantly conducted supraventricular beats.
- **Ventricular ectopic:** supported by a changed local QRS shape, relative
  widening, a broad main deflection, large area with slow slopes, prematurity,
  and a following pause. Absolute widths have limited influence because normal
  bundle-branch blocks can also be broad.
- **Fusion:** favors intermediate QRS dissimilarity and widening, with a
  relatively preserved P-wave window. Very large morphology changes reduce
  its score. This is a physiological heuristic, with no demonstrated dev recall.

Local comparisons should transfer better across patients than fixed amplitude
thresholds. Absolute shape cues supplement them because neighboring templates
can themselves contain ectopic beats. These expectations remain hypotheses
about hidden-test performance, which was not measured.

## Dev evaluations

Exactly ten dev evaluations were used. Revisions were made manually from
physiological reasoning and aggregate dev reports; there was no automated
parameter search. Scores below are the evaluator's rounded outputs. Complete
reported precision, recall, F1, and confusion matrices are in `dev_results.json`.

| Run | Macro-F1 | Accuracy | Normal F1 | Supraventricular F1 | Ventricular F1 | Fusion F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.3687 | 0.8692 | 0.931 | 0.018 | 0.526 | 0.000 |
| 2 | 0.4072 | 0.8501 | 0.919 | 0.199 | 0.511 | 0.000 |
| 3 | 0.3811 | 0.8330 | 0.909 | 0.095 | 0.520 | 0.000 |
| 4 | 0.4425 | 0.8767 | 0.934 | 0.360 | 0.477 | 0.000 |
| 5 | 0.4394 | 0.8412 | 0.911 | 0.395 | 0.452 | 0.000 |
| 6 | 0.4587 | 0.8911 | 0.942 | 0.426 | 0.466 | 0.000 |
| 7 | 0.5190 | 0.8960 | 0.950 | 0.510 | 0.616 | 0.000 |
| 8 | 0.5321 | 0.8995 | 0.950 | 0.601 | 0.577 | 0.000 |
| 9 | **0.5819** | 0.9106 | 0.951 | 0.648 | 0.729 | 0.000 |
| 10, final | 0.5796 | **0.9117** | 0.951 | 0.668 | 0.700 | 0.000 |

The early models missed most supraventricular beats. Interval asymmetry and
bounded P-wave discordance helped. An experimental slow-rhythm/escape rule
reduced performance and was removed. Shifting emphasis from total measured
QRS width to the main deflection improved discrimination of supraventricular
and ventricular beats. Broader fusion rules produced false positives without
recovering any true fusion beats.

The final model retains run 10's coefficients. Run 9 had a slightly higher dev
macro-F1, by 0.0023. Run 10 adds explicit protection for stable broad QRS
templates, increases supraventricular recall, and classifies the constructed
bundle-branch-block example as normal. Run 9's formula would classify that
example as ventricular. This physiological consideration motivated retaining
run 10 for the patient-disjoint hidden test; improved test performance is not
established. Only a source comment changed after the final dev evaluation.

Final dev metrics, over 11,259 beats:

| Class | Recall | Precision | F1 |
| --- | ---: | ---: | ---: |
| Normal | 0.948 | 0.953 | 0.951 |
| Supraventricular ectopic | 0.682 | 0.654 | 0.668 |
| Ventricular ectopic | 0.622 | 0.800 | 0.700 |
| Fusion | 0.000 | 0.000 | 0.000 |

Confusion matrix: rows are true classes; columns are predicted classes, in
`classes.txt` order.

```text
                    normal   supraventricular   ventricular   fusion
normal                9241                486             7        9
supraventricular        440                968             4        7
ventricular               8                 26            56        0
fusion                    3                  1             3        0
```

## Verification and limits

`python3 check.py` passed the sandbox, shape, finite-value, and synthetic-input
checks. `python3 run.py validate_scenarios.py` passed deterministic rebuild and
feature/class reordering checks, plus explicitly constructed examples of normal,
stable bundle-branch-block, supraventricular, ventricular, and fusion beats.
Those examples are sanity checks, not estimates of real-world performance.

Fusion remains the main unresolved limitation: all seven dev fusion beats were
missed, and all 16 final fusion predictions were false positives. The dev set
contains only 90 ventricular beats and seven fusion beats, and repeated manual
dev revisions can overstate generalization. Sustained ectopy resembling its
local template, late escape beats, and unreliable P-wave windows also remain
challenging.
