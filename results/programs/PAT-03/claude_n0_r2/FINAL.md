# Final model: a hand-set linear discriminant (no hidden layer)

## What it does
`weights.py` builds a linear model, `logits = W0 @ x + b`. All the weights come from a table
(`PROTOTYPES`) that I wrote from H&E morphology. For each of 14 features it lists:
- the typical value for each class,
- one within-class SD shared by all classes,
- a reliability factor r ≤ 1.

These numbers become a Gaussian naive-Bayes discriminant with shared variances, which is exactly
linear in x:

    logit_k = sum_f r_f * (mu_kf * x_f - mu_kf^2 / 2) / sd_f^2 + offset_k

- **r** lowers the weight of features that duplicate each other (the two axes; eccentricity,
  solidity and circularity; h_od_mean and gradient) or that shift a lot between hospitals
  (absolute staining). This stops correlated evidence from being counted twice.
- **Area and perimeter get zero weight.** Size comes in only through the major and minor axes,
  which are lengths and so less skewed than area.
- **Offsets**: 0 for epithelial and lymphocyte, -1.0 for neutrophil, -0.3 for macrophage. The
  rare classes are only about 2% of nuclei each. The full log prior ratio would be about -3, but
  that would almost stop the model predicting them, and macro F1 scores a class that is never
  predicted as 0. So the penalties are a small fraction of the prior ratio.

## The morphology encoded
- **Lymphocyte**: small (about 5.6 × 4.4 µm, roughly 19 µm²), round (low eccentricity, high
  circularity and solidity), dark and evenly stained (high H OD and gradient), scant cytoplasm
  (low ring eosin).
- **Epithelial**: large (about 9.5 × 6.3 µm, roughly 47 µm²), oval, paler vesicular chromatin,
  usually crowded with other nuclei (ring H fairly high).
- **Neutrophil**: segmented, lobed nucleus. When the whole nucleus is outlined this gives several
  dark blobs, low solidity and circularity, high dark/light contrast and some pink cytoplasm
  inside the outline (higher e_od_mean). Pink granular cytoplasm around it gives a higher ring
  eosin. Medium size.
- **Macrophage**: medium-large oval or kidney-shaped nucleus with slightly lower solidity, pale
  fine chromatin, and abundant cytoplasm with few close neighbours. That gives a low ring H OD
  (the clearest cue, so it has a higher r) and a somewhat higher ring eosin.

## Why I expect it to work
- Lymphocyte against epithelial carries most of the nuclei and is well separated by size,
  roundness and darkness. Several independent features agree, so accuracy on these two classes
  should be high.
- Neutrophils have a distinctive cue: many dark blobs, low solidity and high contrast.
- Macrophage against epithelial is the weak point; the shape and stain features overlap. The
  small offset is chosen so that only the most macrophage-like nuclei are labelled macrophage:
  isolated, medium-sized, pale and slightly indented. This should give a non-zero but modest F1
  for that class.
- Sanity check (`probe.py`, run with `run.py` on inputs I made up): each class prototype is
  classified as its own class. Points halfway between a common and a rare class go to the common
  class, which suits the class sizes.

## Risks
- Every number is my estimate; none was checked against data.
- Staining varies between hospitals, which is why the absolute OD features are discounted.
- How annotators outlined neutrophils (the whole nucleus or each lobe) changes their shape
  features.
- The macrophage offset is a guess at the precision/recall trade-off.
