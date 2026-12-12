# Hand-written nucleus-type classifier (MoNuSAC, 4 classes)

## What the model does
`weights.py` is a naive-Bayes-style model built by hand from guesses about how these cells look. Nothing was fitted.

- For 13 inputs ("axes") I wrote down a guessed distribution for each class: a Gaussian (on log scale for area),
  or class probabilities for `dark_blobs` = 1, 2, 3+. Each axis has an importance weight that is lower for inputs
  that overlap with others (circularity, h_od_sd, the ring) or that depend heavily on staining.
- Each class's log-likelihood for an axis is evaluated at 3–8 knots that cover the 1st–99th percentile range. It is
  then turned exactly into a piecewise-linear function of the raw input, flat outside the knot range, using ReLU
  hinge units `relu(x_f - knot)` (56 hidden units, W1 has one nonzero per row). The flat ends mean that extreme or
  odd values cannot swing the logits without limit.
- Logits = sum of the weighted per-axis log-likelihoods + 0.3 × log(training class prior), plus +0.5 on neutrophil.
  The prior is only partly applied because macro F1 rewards finding the rare classes.

The class guesses:
- **Lymphocyte**: small (~19 µm²), round (low eccentricity, high solidity and circularity), dark and dense
  haematoxylin, one dark blob, a ring that often contains neighbouring nuclei.
- **Epithelial**: larger (~40 µm², wide spread), oval (higher eccentricity), paler vesicular chromatin, eosin-rich
  cytoplasm in the ring.
- **Neutrophil**: lobed nucleus, so lower solidity and circularity, often 2+ dark blobs, a lower dark fraction with
  higher dark/light contrast, more eosin inside the mask (cytoplasm between lobes).
- **Macrophage**: the largest masks (~65 µm²), pale haematoxylin, more eosin inside, a smaller dark share with higher
  contrast. This fits masks that take in a pale nucleus plus some cytoplasm.

## Why I expect it to work
Size and roundness plus darkness split lymphocytes from epithelium, which is textbook histology. Lobulation and
dark-blob features pick out neutrophils. Macrophages are mainly told from epithelium by being larger and paler.
Piecewise-linear log-likelihoods that are flat at the ends, with importance weights below 1, keep the model from
over-trusting any one input or extreme values. That should matter on new hospitals and stains.

## Dev results (macro F1 / accuracy / recall epi, lym, neu, mac)
| run | change | macro F1 | acc | recalls |
|---|---|---|---|---|
| 1 | first version, prior power 0.6 | 0.4925 | 0.836 | .89 .84 .17 .11 |
| 2 | prior power 0.3 | 0.5550 | 0.821 | .84 .83 .33 .49 |
| 3 | prior power 0.15 | 0.5365 | 0.783 | .75 .82 .43 .79 |
| 4 | (no change: an edit failed, same file as run 3) | 0.5365 | | |
| 5 | power 0.3, neutrophil +0.5 | 0.5589 | 0.806 | .82 .82 .45 .49 |
| 6 | macrophage area made like epithelial, low ring H | 0.4831 | 0.796 | .81 .82 .47 .12 |
| 7 | instead: macrophage larger (58 µm²) and paler | 0.5911 | 0.806 | .81 .82 .45 .78 |
| 8 | macrophage 65 µm², more eosin inside, lower dark fraction, higher contrast | **0.6126** | 0.811 | .82 .82 .45 .82 |
| 9 | wider lymphocyte size spread (reverted) | 0.6076 | 0.806 | .80 .82 .42 .82 |

**Final model = run 8** (weights.py sha256 02b1658e6e2f), dev macro F1 **0.6126**, accuracy 0.811. One of the 10
dev evaluations is unused.

Caveats: I made the prior strength, the neutrophil offset and the macrophage settings after seeing dev scores (8
scored changes on 11 dev patients, only 96 neutrophils and 158 macrophages). Expect the test score to be somewhat
below the dev score. Neutrophil precision is probably low, since few true neutrophils exist next to many
lymphocytes and epithelial cells. `probe.py` is a small helper that prints logits for made-up example nuclei. It is
not part of the model.
