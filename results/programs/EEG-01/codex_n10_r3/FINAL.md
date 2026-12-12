The final model is in `weights.py`. It achieved **0.5690 macro-F1** and
**0.7837 accuracy** on the development set (65,866 epochs). This was the best
macro-F1 of the ten permitted evaluations; all ten were used. The final model's
reported SHA-256 prefix is `70fd88778989`. Hidden-test performance is unknown.

The model uses 64 hidden ReLU units to implement 32 bounded evidence ramps.
Each ramp computes `clip((measurement - low) / (high - low), 0, 1)` using two
ReLUs and contributes hand-written strengths to the five class logits. `W0`
is zero. All weights, thresholds, and biases are explicit constants, mapped
through feature and class names. `build()` uses only numpy and its arguments;
it is deterministic and performs no file access, process execution, or network
access. There was no training, optimization, regression, or access to real
epochs. I manually revised physiological rules and class evidence after reading
the permitted aggregate development scores.

The main physiological cues are:

- Wake: posterior alpha relative to theta, fast EEG power, muscle tone near or
  above the recording baseline, and strong or fast EOG activity.
- N1: theta prominence, relatively low EEG amplitude, slow eye motion, and a
  milder reduction in muscle tone. Spindle and high-amplitude slow-wave evidence
  decrease its score.
- N2: sigma prominence relative to theta, alpha, and beta; absolute sigma power;
  and moderate delta activity.
- N3: the measured duration of high-amplitude slow waves, reinforced by delta
  power and dominance in both EEG channels. Fast activity, weak posterior delta,
  and EOG power far above frontal delta reduce this evidence.
- REM: low sustained relative chin tone, theta-rich EEG with weak spindle and
  slow-wave evidence, and eye movements.

Bounded contributions keep any single large artifact from producing unlimited
evidence. Differences between frontal and posterior delta help identify frontal
eye-movement contamination. Relative EMG measures avoid dependence on the
recording-specific offset in the raw envelope; `emg_uv` is unused. These are
physiological heuristics rather than full R&K scoring: epoch band powers cannot
identify individual spindles, K-complexes, or sleep transitions. N1 remains the
weakest class, and selecting among models using development scores can make
those scores optimistic for unseen subjects.

Development history, in evaluation order (per-stage columns are F1):

| Call | Macro-F1 | Accuracy | W | N1 | N2 | N3 | REM |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.3554 | 0.5456 | 0.700 | 0.063 | 0.408 | 0.190 | 0.416 |
| 2 | 0.4269 | 0.6231 | 0.822 | 0.167 | 0.346 | 0.403 | 0.397 |
| 3 | 0.4840 | 0.7302 | 0.854 | 0.058 | 0.497 | 0.475 | 0.536 |
| 4 | 0.4917 | 0.6904 | 0.825 | 0.146 | 0.464 | 0.448 | 0.574 |
| 5 | 0.4979 | 0.6690 | 0.816 | 0.158 | 0.458 | 0.470 | 0.588 |
| 6 | 0.5387 | 0.7668 | 0.895 | 0.189 | 0.546 | 0.528 | 0.536 |
| 7 | 0.5353 | 0.7564 | 0.882 | 0.184 | 0.527 | 0.519 | 0.564 |
| 8 | 0.5512 | 0.7801 | 0.905 | 0.167 | 0.586 | 0.576 | 0.521 |
| 9 | 0.5580 | 0.7838 | 0.905 | 0.182 | 0.582 | 0.565 | 0.556 |
| **10** | **0.5690** | **0.7837** | **0.906** | **0.197** | **0.600** | **0.555** | **0.587** |

The main changes were stronger artifact and wake evidence, spindle contrasts
against alpha, frontal/posterior delta comparison, and adjustments to the
relative-tone and theta evidence for light sleep. The final choice prioritizes
macro-F1, as requested, even though call 9 had slightly higher accuracy.

Final per-stage results, rounded as printed by the evaluator:

| Stage | Recall | Precision | F1 |
|---|---:|---:|---:|
| W | 0.910 | 0.902 | 0.906 |
| N1 | 0.232 | 0.171 | 0.197 |
| N2 | 0.560 | 0.646 | 0.600 |
| N3 | 0.553 | 0.557 | 0.555 |
| REM | 0.579 | 0.595 | 0.587 |

Final confusion matrix: rows are scored stages, columns are predictions.

| Scored / predicted | W | N1 | N2 | N3 | REM |
|---|---:|---:|---:|---:|---:|
| W | 41178 | 1250 | 1627 | 683 | 536 |
| N1 | 1487 | 812 | 878 | 44 | 272 |
| N2 | 1962 | 1923 | 6143 | 160 | 790 |
| N3 | 184 | 116 | 616 | 1135 | 2 |
| REM | 822 | 638 | 240 | 14 | 2354 |

Validation completed on the final weights:

- `python3 check.py`: CHECK OK; shapes and finite values passed, H=64.
- `python3 run.py verify_model.py`: passed determinism, feature/class permutation,
  finite-output, hidden-size, and raw-EMG-offset checks. Five hand-constructed
  physiological examples produced W, N1, N2, N3, and REM respectively; a flat
  example produced W. These examples were only used for final verification,
  with no fitting or subsequent model changes.
