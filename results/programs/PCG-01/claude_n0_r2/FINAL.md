# Hand-written murmur model

## What it does
For each location (AV, PV, TV, MV) the model forms one "murmur evidence" score from the nine signal summaries
of that location, using the same hand-set direction everywhere (weights before normalisation):

| summary | weight | reason |
|---|---|---|
| power 200-400 Hz | +1.00 | murmur energy (turbulent flow) is mostly 100-400 Hz |
| power 120-200 Hz | +0.80 | same |
| power 20-60 Hz | -0.50 | normal S1/S2 energy lives here; its share falls when a murmur is added |
| power 60-120 Hz | -0.20 | same, weaker |
| power 400-800 Hz | +0.10 | harsh murmurs reach here, but so does recording noise, so it stays small |
| spectral entropy | +0.30 | a murmur spreads the spectrum |
| envelope CV | -0.60 | a murmur fills systole/diastole, so the envelope is less peaked |
| envelope autocorrelation | +0.20 | a murmur repeats every beat; noise breaks regularity, so this helps separate murmur from noise |
| zero crossings / s | +0.15 | more high-frequency content |

The vector is divided by its norm. The visit score is
`0.25 * sum_loc s_loc + sum_loc [0.6*relu(s_loc - med_loc - 0.5) + 0.6*relu(s_loc - med_loc - 1.5)]`,
placed in `logits[1]` (`logits[0] = 0`). The hidden layer (H = 8, two hinges per location) makes the strongest
locations count more than the average, because a murmur is often loud at only one or two spots.
`med_loc` is the score of a location sitting at the training medians from TASK.md.

## Missing locations
An absent location is filled with the training medians, so its score equals `med_loc`: its hinges are off and
its linear share is a constant. Missing locations therefore add no evidence either way. The mask inputs get
weight 0, since I don't know of any reason for the number of recorded sites to depend on the label.

## Why I expect it to work, and the limits
The features were chosen to describe exactly what a murmur changes: power shifts from the low S1/S2 band into
100-400 Hz, and the envelope gets flatter. The summaries are right-skewed (median about -0.2, 99th percentile
about +3.5), and the hinges respond to that upper tail. Checked on inputs I built myself (`sanity.py`):
a visit at the medians scores -0.06, a murmur-like PV recording scores 3.10, and a noise-like PV recording
(400-800 Hz power, irregular envelope) scores 0.11.

The main risk is recording noise (crying, friction, talking). It also pushes energy upward and flattens the
envelope, and I can only partly separate it from a murmur. I have no data to validate on, so I can't measure
performance here.
