# Final model: hand-set murmur score

All weights are constants in `weights.py`. Nothing was fitted, and no data was seen.

## What it does
1. **Evidence score for each location.** For each of AV, PV, TV and MV, the model adds up that location's standardized
   summaries using fixed signs and sizes:
   - more power at **120–200 Hz (+0.6)** and **200–400 Hz (+0.9)**: this is the main band for murmurs in children
     (VSD, Still's murmur, pulmonary flow and stenosis murmurs). **400–800 Hz** gets a small weight (+0.25) because
     noise and friction also put energy there.
   - less power at **20–60 Hz (−0.5)** and a little less at 60–120 Hz (−0.15). S1 and S2 are low-frequency sounds,
     so their share of the power falls when turbulent energy is added.
   - lower **envelope coefficient of variation (−0.6)**: the murmur fills the gap between the heart sounds, so the
     envelope is less peaked.
   - higher **spectral entropy (+0.35)** and **zero-crossing rate (+0.2)**: the spectrum is flatter and more
     broadband.
   - slightly lower **envelope autocorrelation (−0.1)**: kept small, because a systolic murmur still repeats with
     every heartbeat.
   - the **recorded mask gets weight 0**. Whether a location was recorded says nothing about a murmur. An absent
     location's summaries are filled with training medians, so it adds a roughly neutral score.
2. **Linear part (W0).** The four location scores are averaged with mild location weights: TV 1.1, PV 1.0,
   MV 1.0, AV 0.9. The left sternal border, apex and pulmonary area are where most murmurs in children are heard best.
3. **Hinge part (hidden layer, H = 4).** Each location's score is scaled to unit norm, and the model adds
   `0.6 · relu(score − 1)`. A murmur is often loud at only one or two locations. With this term, one clearly
   abnormal location raises the score more than a small shift spread over all four. This works like a soft maximum
   over locations.

`score = logit[murmur_present] − logit[murmur_absent]`. The absent logit is fixed at 0.

## Why I expect it to work
Turbulent flow adds sustained energy at about 100–400 Hz between S1 and S2. Every weight follows from that one
fact: more mid-band power, a smaller low-band share, a flatter and less peaked envelope, and a more broadband
spectrum. All these effects push in the same direction, so a sign-correct sum of them should rank murmur visits
above normal ones. The goal is a ranking metric (AUPRC), so only the direction and the relative size of the weights
matter, not their calibration.

## How it was tested
`python3 check.py` passes: the shapes and values are valid, and the model runs on random synthetic inputs. There was
no feedback on real data, so its accuracy is untested.

## Weak points
Noisy recordings also raise high-frequency power and entropy. That will produce some false positives, which is why
the 400–800 Hz weight and the autocorrelation weight are kept small.
