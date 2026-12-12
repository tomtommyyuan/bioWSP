# Hand-set AF detector

## What the model is
The score is a sum of 12 capped ramps, one feature each, plus a bias of -4. Each ramp is 0 on one side of a
range from clinical knowledge and reaches a fixed weight on the other side. Each ramp is two ReLU hidden units
(H = 24) whose outputs are subtracted, so `W0 = 0`. Every range and weight is a constant in `TERMS` in
`weights.py`. Nothing was fitted.

| evidence | feature (ramp range) | max contribution |
|---|---|---|
| RR spread over many 50 ms bins | rr_entropy_bits 1.6 to 2.8 | +2.0 |
| robust RR spread (barely moved by isolated ectopic beats) | rr_mad_ms 15 to 50 | +2.0 |
| beat-to-beat variability | rmssd_norm 0.08 to 0.20 | +1.5 |
| overall dispersion | rr_cv 0.06 to 0.14 | +1.0 |
| large successive differences | pnn50 0.15 to 0.55, pnn20 0.40 to 0.85 | +1.0, +0.7 |
| unordered sequence (random series give TPR ≈ 2/3) | rr_tpr 0.50 to 0.64 | +0.4 |
| alternating pattern (bigeminy, TPR near 1) | rr_tpr 0.78 to 0.92 | -1.5 |
| repeatable P wave before each beat | p_corr_mean 0.25 to 0.65 | -2.0 |
| averaged P wave survives averaging | p_avg_ptp_mv 0.03 to 0.10 mV | -0.8 |
| faster ventricular rate | rr_median_ms 900 down to 650 | +0.4 |
| implausibly few beats (signal loss, features imputed) | n_beats 20 down to 10 | -2.5 |

## Why I expect it to work
- AF shows as two things: an "irregularly irregular" ventricular response and no organised atrial activity.
  The model scores both and adds them up.
- Ectopic beats and bigeminy are the usual cause of false positives from irregularity alone. Three things guard
  against them:
  - the median absolute deviation and the binned entropy get the biggest irregularity weights, because a few
    premature beats barely change them;
  - a turning-point ratio near 1 (strict alternation) counts against AF;
  - sinus rhythm with ectopy still has P waves, so p_corr_mean and p_avg_ptp_mv stay high.
- Capping every ramp means one extreme value, such as an RMSSD inflated by noise or missed beats, can't decide
  the score by itself. AF has to be supported by several independent measurements.
- Atrial flutter and junctional rhythm are labelled `other_rhythm`. They are usually regular, so they score low.

## How it was checked
There is no real data here, so I only checked hand-made example windows (`try_profiles.py`, run with
`python3 run.py`). The ordering came out as intended:

| example window | score |
|---|---|
| typical AF | +4.9 |
| mild, slow AF | +2.1 |
| fast AF | +1.3 |
| all features at the training median | +2.3 |
| noise window with few beats | -0.2 |
| bigeminy | -0.2 |
| sinus rhythm with premature ventricular beats | -2.4 |
| 2:1 atrial flutter | -6.1 |
| clean sinus rhythm | -6.5 |

The bias puts the threshold between typical AF and sinus with ectopy. AUPRC depends only on the ranking, so the
bias matters only for the accuracy-type numbers.

`python3 check.py` passes.

## Known weak spots
- AF at fast rates has smaller absolute RR spread in ms, so it scores lower than slower AF (+1.3 above).
- Flutter with variable block is irregular and will look like AF.
- Noisy windows where QRS detection fails can look irregular.
