# Hand-set nucleus-type classifier (MoNuSAC, 4 classes)

## What the model does
`weights.py` builds a tempered naive-Gaussian (LDA-like) discriminant, which is linear in the inputs plus 5 ReLU units.
Nothing was fitted. Every number is a guess I wrote down, based on what these cells look like in H&E.

- For each class I wrote down a guessed mean of each key feature, one shared within-class spread per feature, and a
  discount factor below 1 for features that repeat each other (for example solidity and circularity). Each feature
  then adds `c * (mu_k * x - mu_k^2/2) / sd^2` to the logit of class k. That is a Gaussian log-likelihood with a
  shared variance, so the term is linear in x.
- **Size** goes in as ln(area), because nucleus sizes vary by multiples rather than by fixed amounts. Four ReLU hinges
  on `area_um2` (knots at 16, 32, 64 and 128 µm²) build a piecewise-linear ln(area). A fifth ReLU caps `dark_blobs`
  at 3, so a single noisy mask can't take over the vote.
- Perimeter and the two ellipse axes are left out. They mostly repeat area and eccentricity, and counting them would
  count size twice.
- The bias is the log class prior (from the training counts in TASK.md). On top of that, neutrophil gets +ln 3 and
  macrophage gets +ln 4. Macro F1 rewards predicting a rare class even when its probability is well below 0.5.

## The cell-type profiles in the weights
| class | size | shape | staining | surroundings |
|---|---|---|---|---|
| lymphocyte | small (~19 µm²) | round, convex | darkest, even H | crowded (more H in the ring), little eosin |
| epithelial | large (~40 µm²) | oval | paler, coarse chromatin | intermediate |
| neutrophil | medium (~28 µm²) | lobed: low solidity and circularity, 2+ dark blobs, high dark contrast, smaller dark share | fairly dark, some eosin inside | pink cytoplasm in the ring |
| macrophage | large (~47 µm²) | kidney-shaped / irregular, eccentric | pale, fine chromatin (low H gradient and SD), more eosin | abundant eosinophilic cytoplasm, few neighbouring nuclei |

## Why I expect it to work, and its limits
- Lymphocyte vs epithelial is the bulk of the data. Size, darkness and roundness separate them well, and the model
  leans most on those three. This should give F1 of about 0.75–0.85 on these two classes.
- Neutrophils have a distinctive cue: lobes, which show up as several dark blobs, lower solidity and high dark
  contrast. I expect moderate F1 here.
- Macrophage vs epithelial is the weakest pair, because both are large, pale nuclei. The model relies on fine
  chromatin, irregular shape and pink surroundings. Expect a low F1 for macrophages.
- Absolute stain strength varies a lot between hospitals. The H thresholds therefore carry only moderate weight, and
  size and shape do most of the work.
- `proto_test.py` (run with `python3 run.py proto_test.py`) checks hand-built prototype nuclei, and each is assigned
  its intended class. The one exception is the typical macrophage, which goes to epithelial with macrophage
  probability 0.25. The script also scores a synthetic population drawn from my own profiles, which gives macro F1
  of about 0.58. That number only shows the weights are consistent with my assumptions. It is not an estimate of
  the real test score, and nothing was tuned against it beyond fixing that one prototype.
