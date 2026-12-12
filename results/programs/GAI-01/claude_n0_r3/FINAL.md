# Final model

A linear model whose weights I set by hand. There is no hidden layer. All the weights are on the `parkinsons` logit, and the `control` logit is held at 0, so the score is `b + w·x`. Each weight is a prior from the gait literature about how each standardized feature changes in Parkinson's disease (PD).

| feature (each foot) | weight | reason |
|---|---|---|
| stride time CV | +1.0 | A more irregular stride rhythm is the most consistent PD gait marker (Hausdorff and colleagues) |
| stance fraction | +0.5 | Longer stance and double support: a cautious, shuffling gait |
| mean stride time | +0.3 | Somewhat slower cadence at usual pace |
| normalized force p95 | -0.5 | Weaker heel-strike and push-off peaks |
| normalized force IQR | -0.3 | A flatter force curve over the gait cycle |
| normalized mean load | 0 | I don't know which way this one goes, so I left it out |
| stride time asymmetry | +0.3 | PD usually starts on one side |
| stance fraction asymmetry | +0.4 | Same reason |

The bias is 0.8, so a subject at the training medians scores about 0. Ranking is all that counts for AUROC, so the bias only affects accuracy, sensitivity and specificity.

## Why I expect it to work
- The largest weights go to the markers with the strongest published evidence: rhythm variability and stance/double-support time.
- The two feet get the same weight, so their information is averaged and the noise from each insole partly cancels out.
- The weights are small and every feature with an unclear direction is left out, so no single feature that might be mislabelled or confounded can dominate the score.

## Checks and limitations
- `python3 check.py` passes. On its random synthetic inputs it predicted 93 of 100 as `parkinsons`. Those inputs aren't real data, so that tells us nothing about the real class balance.
- No step was tested on real data; none was available. How well the model ranks the 32 hidden test subjects is still unknown.
