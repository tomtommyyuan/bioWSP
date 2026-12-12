The final model is `weights.py`, selected from evaluation 10 of 10. Its dev
macro-F1 is **0.5814**, with **0.7956 accuracy** on 65,866 epochs. The evaluator
reported source SHA-256 prefix `941a7feb7ad2`. No hidden test results were available.

`build(features, classes)` returns deterministic NumPy arrays: `W0` (5, 28),
`b` (5,), `W1` (46, 28), `b1` (46,), and `W2` (5, 46). Feature and class positions
are looked up by name. The linear skip matrix is zero. The 46 ReLU units implement
23 bounded evidence rules, each using the identity
`clip(z, 0, 1) = relu(z) - relu(z - 1)`. Biases and rule strengths are handwritten
constants. There was no training, regression, optimizer, or fitting on synthetic
examples. Manual revisions used only the aggregate reports from the ten permitted
dev evaluations. The builder reads no files and starts no processes.

Wake evidence comes from posterior alpha, beta relative to theta, increased
relative chin-muscle tone, and large or fast EOG activity. N1 evidence comes from
theta activity, theta exceeding posterior alpha, reduced muscle tone, and slower
eye movements. N2 uses sigma power relative to alpha, beta, and theta, together
with delta activity. N3 combines detected high-amplitude slow waves, delta power
and dominance, and a high delta-to-sigma ratio. REM combines low median muscle
tone, a low muscle-tone maximum throughout the epoch, mixed theta activity, and
eye movements, with penalties for spindles and abundant slow waves.

These rules reflect the physiological distinctions used in sleep scoring. Power
differences in dB express band-power ratios and reduce dependence on overall EEG
amplitude. Relative EMG avoids relying on the recorder's variable absolute offset.
Bounded rules keep an extreme measurement from contributing unlimited evidence.
Fast EEG power, muscle activity, and disproportionately large frontal delta reduce
N3 evidence because waking movement and ocular artifacts can also produce large
slow waves. The initial model's main error was precisely this artifact confusion.

Every successful dev evaluation is listed below. Values are rounded as printed
by the evaluator. `dev_results.json` preserves all ten reports' recall, precision,
F1, confusion matrices, and source hash prefixes.

| Evaluation | Macro-F1 | Accuracy | W F1 | N1 F1 | N2 F1 | N3 F1 | REM F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.3642 | 0.6250 | 0.790 | 0.105 | 0.371 | 0.135 | 0.420 |
| 2 | 0.4811 | 0.7126 | 0.842 | 0.157 | 0.613 | 0.247 | 0.546 |
| 3 | 0.5291 | 0.7656 | 0.886 | 0.152 | 0.615 | 0.448 | 0.543 |
| 4 | 0.5005 | 0.7106 | 0.873 | 0.183 | 0.600 | 0.480 | 0.367 |
| 5 | 0.5262 | 0.7444 | 0.877 | 0.157 | 0.617 | 0.457 | 0.523 |
| 6 | 0.5626 | 0.7925 | 0.907 | 0.174 | 0.671 | 0.512 | 0.549 |
| 7 | 0.5626 | 0.7861 | 0.904 | 0.178 | 0.640 | 0.564 | 0.528 |
| 8 | 0.5768 | 0.7959 | 0.912 | 0.183 | 0.663 | 0.602 | 0.524 |
| 9 | 0.5741 | 0.7880 | 0.905 | 0.165 | 0.670 | 0.596 | 0.534 |
| **10 (final)** | **0.5814** | **0.7956** | **0.911** | **0.189** | **0.675** | **0.593** | **0.539** |

The final model's per-stage results are:

| Stage | Recall | Precision | F1 |
|---|---:|---:|---:|
| W | 0.914 | 0.909 | 0.911 |
| N1 | 0.233 | 0.159 | 0.189 |
| N2 | 0.637 | 0.717 | 0.675 |
| N3 | 0.563 | 0.626 | 0.593 |
| REM | 0.512 | 0.570 | 0.539 |

Final confusion matrix, with scored stages as rows and predictions as columns:

| Scored / predicted | W | N1 | N2 | N3 | REM |
|---|---:|---:|---:|---:|---:|
| W | 41362 | 1545 | 1050 | 548 | 769 |
| N1 | 1673 | 813 | 700 | 23 | 284 |
| N2 | 1647 | 1720 | 6991 | 105 | 515 |
| N3 | 105 | 93 | 696 | 1156 | 3 |
| REM | 708 | 955 | 308 | 15 | 2082 |

`python3 check.py` passed for the final source. Its model has 46 hidden units,
within the limit of 64. `python3 run.py verify_model.py` also passed: constructed
physiological examples for all five stages, a waking-artifact example with large
frontal slow waves, independent feature/class reordering, repeatability, and
finite outputs under extreme constructed inputs. Those examples were written
after the final dev evaluation and were not used to change any weights.

N1 remains the main limitation: 1,673 of its 3,493 dev epochs are classified as
wake. The fixed epoch summaries also provide no temporal context or direct
spindle, K-complex, or eye-movement event timing. These omissions limit separation
of transitional sleep and REM. Dev performance informed manual model selection,
so it is not an independent estimate of hidden test performance.
