# Final model: hand-set seizure detector (weights.py)

## What it does
All weight sits on the `ictal` logit (the `non_ictal` logit is 0). Let `L = line_length_mean_rel_db` and
`R = rms_mean_rel_db` (both in dB above the recording file's median window). Then:

    score = L + R + 0.3*line_length_max_rel_db + 0.3*theta_mean_rel_db - 5*entropy_mean - 2.5
            - relu(L - R - 2) - relu(R - L - 2)

- **Core evidence: activity rises above the file's own background** (`L + R`). The relative features cancel out the
  large differences in amplitude between patients, ages and electrode impedances, and that matters because the
  test patients are unseen. A seizure raises both the line length and the amplitude by several dB.
- **AND of line length and amplitude (the two hinge units).** Taking off `|L - R|` beyond a 2 dB tolerance makes
  the score behave like `2*min(L, R)`. A window ranks high only if *both* rise. If only line length rises, it is fast
  or muscle activity (chewing, arousal); if only amplitude rises, it is slow activity (sleep slow waves, movement,
  eye artefact). Ictal discharges raise both. This was the one change that clearly helped on dev.
- Small extra terms: the focal maximum line-length rise (focal seizures are diluted in the channel mean), a theta
  rise (the typical ictal rhythm in children), and low spectral entropy (rhythmic, narrow-band activity). These
  were neutral to slightly positive on dev.
- The bias only sets the flag threshold (score > 0) and doesn't change AUPRC or AUROC.

## Dev results (all 10 evaluations, in order)
| # | model | AUPRC | AUROC |
|---|---|---|---|
| 1 | broad first guess (LL, bands, -gamma, -entropy, -complexity, artefact hinges) | 0.0164 | 0.790 |
| 2 | line_length_mean_rel only | 0.0170 | 0.775 |
| 3 | theta/alpha up, delta and gamma down | 0.0074 | 0.679 |
| 4 | LL + beta + gamma | 0.0136 | 0.757 |
| 5 | LL - 3*complexity, high-mobility penalty | 0.0103 | 0.663 |
| 6 | LL + 0.5 rms_rel + 0.3 LL_max_rel | 0.0175 | 0.796 |
| 7 | #6 + cap/bump on extreme values (never active on dev) | 0.0175 | 0.796 |
| 8 | LL + rms_rel + 0.3 LL_max, soft AND (0.5, 3 dB) | 0.0185 | 0.811 |
| 9 | #8 + theta_rel + entropy, bias | 0.0185 | 0.813 |
| 10 | **#9 with stricter AND (1.0, 2 dB): final** | **0.0205** | **0.815** |

Final model on dev: AUPRC 0.0205 (the constant baseline is 0.0038, so about 5x), AUROC 0.815. At score > 0:
sensitivity 0.646, specificity 0.822, 18.0% of windows flagged, 27 of 29 seizures with at least one flagged window,
69 false alarms per hour.

## Caveats
- The absolute performance is low. Scoring single 4-second windows across patients, with only 37 summary features,
  no temporal context and the full artefact-laden stream, is hard. The model ranks seizures well above typical
  background (AUROC around 0.8), but many artefact or arousal windows rise just as much, so precision stays low.
- Several tests went against my prior assumptions. Penalizing gamma (as muscle) and rewarding low Hjorth complexity
  both made results clearly worse, probably because many CHB-MIT seizures come with muscle artefact and sharp,
  spiky waveforms. I left those terms out.
- The dev set has only 3 patients and 29 seizures, and I compared 10 variants on it. The gains from #6 to #10 are
  small and may partly reflect those patients, so expect the hidden-test figures to differ. I chose the final
  structure (relative amplitude rise, AND of line length and RMS) because it makes physiological sense, not only
  because it scored best.
