# Hand-written seizure detector: final model

## What the model does
`weights.py` is a model I wrote by hand, mostly linear, with two safety hidden units. All of its weight is on the
`ictal` logit, so the score is:

    score = sum over q of [ (w_q + 0.1) * q_mean_rel_db  -  0.1 * q_max_rel_db ]
            - 4 * (entropy_mean - 0.70)
            - 2 * relu(-line_length_mean_rel_db - 10)      # dropout / flat-signal guard
            - 10 * relu(4 - 20 * entropy_mean)             # "no channel recording" guard

The sum runs over these quantities (q), with these weights (w_q):

| q | w_q |
|---|---|
| line_length | 0.2 |
| rms | 0.2 |
| delta | 0.2 |
| theta | 0.2 |
| alpha | 0.2 |
| beta | 0.2 |
| gamma | 0.1 |

What each part does:
1. **Rise above the patient's own background.** Every amplitude and band-power term uses the `_rel_db` features,
   which compare the window with the typical window of its own recording file. That matters because the test
   patients are unseen, and absolute EEG amplitude varies a lot between children and between electrodes. Seizures
   raise line length, RMS and power in all bands together, with somewhat less weight on gamma.
2. **Spatial spread.** The term `-0.1 * (max_rel - mean_rel)` lowers the score of changes on only one or two
   channels, which usually come from an electrode pop or lead artefact. Changes across the whole montage keep their
   score.
3. **Rhythmicity.** Lower spectral entropy raises the score a little, because ictal discharges concentrate the
   spectrum into one rhythm.
4. **Guards.** One hidden unit pushes down windows whose signal collapses far below the file median (dropouts). The
   other pushes down windows with no recording, where entropy is 0; without it, the entropy term would reward them.

## Why I expect it to work, and its limits
Seizures in CHB-MIT are mostly rhythmic, high-amplitude activity that changes over time and covers many channels,
against a background that is stable within a file. "Widespread rise over the file median" is the most consistent
sign across patients. Several ideas I expected to help made the dev results worse, so I removed them:
- Penalising muscle (gamma) or movement and slow waves (delta). Clinical seizures in children often come with
  motor artefact and rhythmic delta.
- Capping very large changes.
- Rewarding the largest single channel.

A ranking of single 4-second windows with no time context is still crowded with artefact at the top, so precision
stays low. Dev AUPRC is about 4 times the base rate.

## Dev results (3 patients, 70,700 windows, 0.383% ictal)
I used 9 of the 10 allowed dev runs.

| # | change | AUPRC | AUROC |
|---|---|---|---|
| 1 | relative theta/alpha/beta/line-length + entropy/complexity + artefact units | 0.0146 | 0.764 |
| 2 | same, without entropy/complexity | 0.0144 | 0.745 |
| 3 | saturation, balance between bands, muscle/delta/mobility penalties | 0.0106 | 0.722 |
| 4 | plain broadband relative rise (mean over channels), no penalties | 0.0149 | 0.784 |
| 5 | 4 + max-channel terms + entropy/complexity | 0.0139 | 0.780 |
| 6 | 4 + one-channel penalty 0.1 + entropy -4 | 0.0158 | 0.791 |
| 7 | 6 with one-channel penalty 0.25 | 0.0111 | 0.740 |
| 8 | 6 with delta 0, gamma 0.05, delta-beyond-theta penalty | 0.0154 | 0.764 |
| **9** | **6 with delta 0.2 (final)** | **0.0159** | **0.802** |

Final model on dev, counting score > 0 as flagged:
- Window sensitivity 0.904, specificity 0.469; 53% of windows flagged.
- All 29 of 29 seizures have at least one flagged window.
- 123.6 false alarms per hour.

The threshold at 0 is not tuned. Only the ranking, and so AUPRC and AUROC, is meaningful.
