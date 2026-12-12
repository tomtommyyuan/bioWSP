# Hand-written seizure detector (CHB-MIT, 4 s windows)

All weights are set by hand in `weights.py`. Nothing is fitted. The score goes on the `ictal` logit and the
`non_ictal` logit is 0. There is a linear part plus 12 ReLU units, each labelled in the code.

## What the score measures
1. **Departure from the file's own baseline (linear backbone).** A seizure looks different from the rest of the
   same patient's recording. The model uses the `_rel_db` features, which compare each window with its file's
   median, rather than absolute levels, because absolute levels vary a lot between patients, ages and montages.
   - Mean-over-channel relative line length has the largest weight (0.35/dB), since line length is the classic
     single best seizure feature.
   - Theta (0.25), alpha (0.20) and beta (0.15) relative power come next, then RMS and delta, which get small
     weights.
   - I chose the mean over channels rather than the max because seizure activity spreads across many channels,
     while an artefact often affects only one.
2. **Rhythmicity.** An ictal discharge is a strong, evolving rhythm, so it should have lower spectral entropy
   (weights of -5 on the mean entropy and -1 on the minimum) and lower Hjorth complexity (-0.3).
3. **Conjunctions (positive ReLUs).** Extra score is added when line length *and* theta rise together, and when
   theta, alpha and beta all rise together. This pushes clear seizures to the very top of the ranking, which is
   the part of the ranking that matters most for AUPRC at 0.5% prevalence.
4. **Artefact and state penalties (negative ReLUs):**
   - Muscle: gamma rising more than 3 dB beyond beta, gamma more than 8 dB above baseline, or mobility above
     15 Hz.
   - Sleep slow waves and eye movements: delta rising without theta.
   - A single bad electrode or a pop: the max over channels far above the mean, in both relative RMS and
     absolute line length.
   - Implausible amplitude: RMS above about 52 dB (roughly 400 uV).
   - Flat or disconnected signal.
   - Saturation: the slope on line length is cut back beyond +12 dB and the slope on theta beyond +14 dB, because
     extreme departures are more often artefacts.

A bias of -3 places the `score > 0` cut between background and typical seizure levels.

## Check on made-up prototype windows (`probe.py`)
These are inputs I constructed by hand, not real data. `check.py` passes.

| prototype window | score |
|---|---|
| background | -7.6 |
| rhythmic seizure | +3.6 |
| muscle burst | -7.0 |
| sleep slow waves | -5.7 |
| electrode pop | -9.5 |

## Why it should work, and its limits
- Seizures in this dataset are mostly rhythmic theta/alpha discharges with more amplitude and line length than
  the patient's own baseline, so features normalised to each file should carry over to unseen patients.
- The penalty units target the main non-seizure causes of high line length in long recordings: chewing and
  muscle, movement, electrode problems and sleep.
- Limits:
  - Seizures that mainly lower the amplitude (electrodecremental onsets) are scored low.
  - Seizures with heavy muscle overlay are partly penalised.
  - None of the weights could be checked on real data.
