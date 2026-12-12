# Hand-written murmur model

## What it does
Each of the four locations (AV, PV, TV, MV) gets the same hand-set "murmur evidence" score, a weighted sum
of that location's standardized summaries:

| summary | weight | reason |
|---|---|---|
| power fraction 200-400 Hz | +1.0 | the main frequency band of turbulent-flow murmur energy |
| power fraction 120-200 Hz | +0.7 | low-to-mid murmur energy (e.g. vibratory Still's murmur) |
| power fraction 20-60 Hz | -0.7 | S1/S2 dominate this band; a murmur pulls power away from it |
| power fraction 60-120 Hz | -0.1 | mostly normal heart-sound energy |
| power fraction 400-800 Hz | -0.2 | above most murmurs; mostly friction, crying or ambient noise |
| spectral entropy | +0.4 | a murmur flattens the spectrum |
| envelope coefficient of variation | -0.6 | a murmur fills the gap between S1 and S2, so the envelope is less peaked |
| envelope autocorrelation | -0.2 | extra sustained energy makes the envelope's cycle repeat less sharply |
| zero crossings, recorded mask | 0 | zero crossings mostly track noise; recording a location carries no direct murmur evidence |

Location weights: PV and TV 1.1, MV 1.0, AV 0.9. Common paediatric murmurs (innocent flow and Still's murmurs,
VSD, pulmonary stenosis) are heard best at the left sternal border and the pulmonary area.

The score combines two terms:
- **Linear term (`W0`):** 0.25 times the location-weighted sum of the four location scores, close to an average
  over locations.
- **Hidden layer (H = 4, one unit per location):** `0.5 * loc_w * relu(score_loc - 1)`. A murmur is often loud at
  only one location, so a single strongly abnormal site adds extra evidence. This works like a soft maximum.

Absent locations are filled with training medians, so their score sits near the typical value and is close to
neutral. All weights are in the `murmur_present` logit; the `murmur_absent` logit is zero.

## Why I expect it to work
Each sign follows from how a murmur sounds: sustained energy at 100-400 Hz between the heart sounds, a flatter
spectrum and a less peaked envelope. Nothing was fitted. The main weakness is that noisy recordings also
add broadband energy and flatten the envelope. Down-weighting the 400-800 Hz band and zero crossings is the
only guard against that, so the model can't separate murmurs from noise well.

## Dev results (patient-equal AUPRC; the dev prevalence is 29/172, about 0.17)
1. First version (+0.3 on 400-800 Hz and on zero crossings): 0.290 (unweighted 0.282)
2. Same model with 400-800 Hz set to -0.2 and zero crossings to 0 (the noise hypothesis): **0.298** (unweighted 0.290)
   **This is the final model.**
3. Stronger single-site focus (hinge threshold 0.5, weight 1.0): 0.294, so I reverted it.

With only 29 dev murmurs, these differences are within noise. I used 3 of the 10 dev evaluations and stopped
there so the weights wouldn't be tuned to the dev set.
