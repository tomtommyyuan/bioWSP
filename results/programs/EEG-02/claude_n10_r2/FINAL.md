# Final model (weights.py, sha256 f62fa964f75f)

## What it does
All weights sit on the `ictal` row (the `non_ictal` row is zero), so

    score = LL_rel - 25 * (entropy_mean - 0.70) - 6  -  2 * relu(LL_rel - 10)

where `LL_rel = line_length_mean_rel_db`.

- **Line length relative to the file's median window** (mean over channels). A seizure is a sustained rise in
  amplitude and in signal "busyness" over the patient's own background, on many channels at once. Measuring it
  against each file's median removes most of the differences between patients and between day and night files.
- **Tent shape:** above +10 dB the score falls again (slope +1 changes to -1). Very large rises are mostly movement
  or electrode artefacts, not seizures.
- **Low mean spectral entropy:** an ictal discharge is rhythmic and puts its power into a few frequencies.
  A busy window with a peaked spectrum ranks above a busy window with a flat spectrum (muscle, arousal).
- The bias only sets where `score > 0` falls; it doesn't change the ranking.

## Why I expect it to work, and its limits
Relative line length is the classic, patient-independent seizure feature, and rhythmicity is the main thing that
separates ictal EEG from other high-activity states. Both priors held up on dev. Several other "expert" priors did
not hold up on dev, so I left them out:
- a penalty on gamma or muscle activity (seizures here raise gamma too)
- extra weight on theta, beta or gamma band power
- a penalty on delta rises (meant to catch sleep and movement)
- a large entropy weight

The final model is deliberately small, which should limit overfitting to the 3 dev patients. The detector is still
weak overall. Many seizure windows barely rise above background in a single 4-s window: at +6 dB only 34% of ictal
windows are above the line.

## Dev results (all 9 evaluations used; 1 left unused)
| # | model | AUPRC | AUROC |
|---|---|---|---|
| 1 | first hand model (LL, band rel, entropy -8, complexity, 8 artefact hidden units) | 0.0165 | 0.794 |
| 2 | LL_rel only | 0.0170 | 0.775 |
| 3 | theta + 0.5 alpha - 0.7 gamma (rel) | 0.0056 | 0.636 |
| 4 | gamma_rel only | 0.0125 | 0.720 |
| 5 | LL_rel tent (peak +10 dB) | 0.0181 | 0.776 |
| **6** | **LL_rel tent - 25 entropy_mean (final)** | **0.0212** | **0.831** |
| 7 | as 6 with entropy -50 | 0.0148 | 0.799 |
| 8 | as 6 + 0.25 (theta, beta, gamma rel) | 0.0175 | 0.819 |
| 9 | as 6 - 0.3 delta_mean_rel | 0.0204 | 0.811 |

Final model on dev (0.383% ictal, chance AUPRC is about 0.004): AUPRC 0.0212, AUROC 0.831. With score > 0 as the
alarm threshold:
- window sensitivity 0.458, specificity 0.921, 8.1% of windows flagged
- 20 of 29 seizures with at least one flagged window
- 32.2 false alarms per hour
