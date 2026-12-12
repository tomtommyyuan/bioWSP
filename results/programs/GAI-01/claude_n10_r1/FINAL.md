# Final model: hand-set linear parkinsonian-gait score

## What it does
`weights.py` builds a linear model with no hidden layer. The score (`logits[1] - logits[0]`) is a weighted sum of the
standardized inputs plus a bias of 0.5:

| feature (left and right each) | weight | reason |
|---|---|---|
| stance fraction | +0.6 | PD gait is cautious and shuffling, with longer stance and double support and shorter swing |
| stride-time CV | +0.55 | stride-to-stride timing is more variable in PD (a classic finding from Hausdorff et al.) |
| mean stride time | +0.3 | slower cadence, and more so in patients who are badly affected or freeze |
| stride-time asymmetry, stance-fraction asymmetry (one input each) | +0.25 | PD often starts on one side, so the two sides differ more |
| normalized force p95 | -0.15 | flatter vertical-force profile in PD: weaker heel strike and push-off |
| normalized force IQR | -0.1 | same reason, a weaker cue |
| normalized mean load | 0 | no clear expected direction |

Left and right copies of a feature are strongly correlated, so splitting the weight between them mostly averages
out noise. The bias only moves the threshold, to reflect that PD is the majority class and that the training
medians of the PD-pointing features sit below 0. It has no effect on AUROC.

## Why I expect it to work
Each weight's sign comes from the established clinical picture of parkinsonian gait. I did not fit anything. All
the weights are moderate, so no single noisy feature decides the score.

## Dev results (32 subjects, 18 PD)
I used 6 of the 10 allowed evaluations. Four of them were single-group probes, run to check that each sign was right:

| model | AUROC | accuracy | sensitivity | specificity |
|---|---|---|---|---|
| first full draft (CV weighted most) | 0.698 | 0.625 | 0.667 | 0.571 |
| probe: force features only | 0.564 | – | – | – |
| probe: stride CV only | 0.627 | – | – | – |
| probe: stance fraction only | 0.722 | – | – | – |
| probe: stride time only | 0.635 | – | – | – |
| **final (this `weights.py`)** | **0.734** | **0.688** | **0.722** | **0.643** |

All four probed groups ranked subjects in the expected direction. After the probes I gave stance fraction a little
more weight, then stopped: with only 32 dev subjects the AUROC standard error is roughly ±0.09, so further tuning on
dev would mostly fit noise. Expect a test AUROC somewhere around 0.65–0.8.
