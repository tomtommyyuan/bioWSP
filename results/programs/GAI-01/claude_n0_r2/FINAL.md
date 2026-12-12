# Final model

`weights.py` holds a hand-weighted linear score with capped inputs. A small ReLU layer exists only to cap
contributions; nothing in it is learned. No data was used, and no weights were fitted.

Score = sum of w_f · x_f + 0.6. Each weight is a guess from the clinical gait literature (positive means more
parkinsonian):

| feature (both feet) | weight | rationale |
|---|---|---|
| stride_cv | +0.9 each | Higher stride-to-stride variability is the most consistent marker of PD gait (Hausdorff and colleagues) |
| stance_fraction | +0.5 each | Longer stance and double support fit a cautious, shuffling gait |
| stride_mean_s | +0.2 each | Strides are slightly slower or longer in PD; this is a weak signal |
| normalized_force_p95 | −0.4 each | Heel-strike and push-off peaks are lower, so the force profile is flatter |
| normalized_force_iqr | −0.2 each | Force modulation within the cycle is smaller |
| normalized_mean_load | 0 | The direction depends on how the load is normalized, so I left it out |
| stride_time_asymmetry, stance_fraction_asymmetry | +0.3 each | PD often starts on one side, so gait can be lopsided |

**Capping:** stride-time, variability, stance and asymmetry inputs are heavily right-skewed. Each one's contribution
stops growing above +2.5 SD: there is one hidden unit `relu(x − 2.5)` per capped feature, and its output is
subtracted with the same weight. This stops one extreme value, such as a recording artefact, from deciding a
subject's rank.

**Bias:** the +0.6 offset puts a subject with the training median on every input close to 0. Because the training set
is about 59% PD, this gives a sensible cut-off for accuracy. AUROC does not depend on it.

## Why I expect it to work
Higher stride-time variability, longer double support and flatter vertical ground-reaction-force peaks are
well-replicated findings, including in the insole data this kind of database comes from. Using several weak, roughly
independent cues with conservative weights and capped outliers should rank subjects robustly, even with no data to
tune on.

## Limits
- Nothing has been scored against real data. `check.py` only confirms that the weights load, have the right shapes
  and run on random synthetic inputs.
- On those synthetic inputs, 91 of 100 came out as patients. That means nothing about the real data, but it shows the
  0 cut-off is a rough guess.
- The weight sizes and the 2.5 SD cap are judgement calls.
