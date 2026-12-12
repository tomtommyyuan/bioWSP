# Hand-set AF detector (weights.py)

## What the model does
The model uses one hidden layer with H = 30 ReLU units and no direct linear term (W0 = 0). The units come in
pairs. Each pair forms a clipped ramp, `weight * clip((v·x − lo)/(hi − lo), 0, 1)`, which works as a soft threshold
on one feature or on a linear mix of features. The AF score is the weighted sum of these bounded pieces of
evidence plus a bias of −4.2. Because each piece is bounded, no single outlying value can control the ranking.

Evidence for AF (the weights are the maximum each piece can add):
- **Irregular RR intervals** (AF is "irregularly irregular"):
  - rmssd_norm ramp 0.05→0.20 (+1.4)
  - pnn50 ramp 0.15→0.60 (+1.0)
  - robust spread `rr_mad − 0.02·rr_median`, ramp 0→45 ms (+1.4). MAD hardly moves with isolated ectopic beats
    but rises to about 8–15% of the RR interval in AF.
  - rr_cv ramp 0.04→0.15 (+0.6)
  - RR entropy ramp 1.3→2.7 bits (+0.8)
  - turning-point ratio ramp 0.42→0.58 (+0.5). A random sequence gives about 2/3; smooth sinus variation gives less.
- **No consistent P wave**:
  - p_corr_mean ramp from 0.75 down to 0.25 (+1.3)
  - beat-averaged pre-beat peak-to-peak ramp from 0.10 down to 0.03 mV (+0.5), because f-waves cancel out when
    averaged
- **Both together**: a ramp on `rmssd_norm/0.15 − p_corr_mean/0.4` (+0.8). This rewards an irregular rhythm
  without P waves more than either sign alone.
- **Faster rate**: mean RR ramp from 950 down to 650 ms (+0.4).

Evidence against AF (artefacts and patterns that look like AF):
- Turning-point ratio above 0.80→0.93 (−1.2): a strictly alternating pattern such as bigeminy.
- More than 78→100 beats in 30 s (−2.5): implausibly many detections, most likely noise.
- Fewer than 22→12 beats (−1.5) or mean RR above 1300→1800 ms (−2.0): lost signal or pauses.
- Pre-beat peak-to-peak above 0.28→0.6 mV (−0.6): baseline wander or artefact rather than a P wave.

## Why I expect it to work
AF is defined by a disorganised atrial rhythm. In the ECG this shows as irregularly irregular ventricular timing
and no repeating P wave before each QRS. The features measure these two things directly.
- **Sinus rhythm** is regular and has a consistent P wave, so it scores low on both groups.
- **Atrial flutter** with fixed conduction and **junctional rhythm** are regular, so they score low on
  irregularity even though P waves are absent.
- **Sinus rhythm with ectopic beats** raises RMSSD but leaves MAD, entropy and P-wave correlation mostly
  unchanged. Giving robust and P-wave evidence high weight keeps these windows below true AF.
- **Noise and lost signal** are the main way irregularity can be faked. The rate-plausibility and artefact
  penalties pull those windows down.

## Testing and limitations
No real data was available, so the model has not been scored on any. The only checks were `check.py`, which
passed, and `proto_test.py`, which scores hand-made example windows:
- **Typical AF windows** scored between +2.9 and +4.4: rapid, slow, and with partly preserved pre-beat
  correlation.
- **Sinus and 2:1 flutter windows** scored between −2.3 and −3.9. Sinus with PVCs scored −0.4.

The examples are my own guesses at typical values, so these numbers show the model behaves as designed, not how
it will perform on the test set.

Known weak spots:
- **Flutter with variable conduction** (example score +1.5) and **bigeminy** (+2.3) can still look like AF.
- **Noise with plausible beat counts** (example +2.0) also still scores above zero.

The bias only moves the cut-off for accuracy, sensitivity and specificity. It does not affect AUPRC or AUROC.
