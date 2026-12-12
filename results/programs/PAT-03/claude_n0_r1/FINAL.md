# Final model: hand-set linear Gaussian naive Bayes

`weights.py` returns a **linear** model (`W0`, `b` only, no hidden layer). Nothing was trained or fitted.

## How the weights are made
For each of the 16 features I wrote down, from H&E morphology at 40x:
- the value I expect for a typical nucleus of each class,
- one within-class spread shared by all classes,
- a discount (0.15 to 0.7) for features that repeat what other features already say. Size is measured four
  times (area, perimeter, major and minor axis), so perimeter and major axis get very little weight.

Each feature then adds the log-likelihood ratio of a Gaussian with shared variance, which is linear in x:
`w*mu_k/s^2 * x - w*mu_k^2/(2 s^2)`. The bias also gets `0.5 * log(class prior)`. These are flattened
training priors, because macro F1 rewards finding the rare classes. Macrophages get an extra +0.6, because
otherwise they are almost never predicted.

## The knowledge in the table
- **Lymphocyte**: small (about 20 µm²), round (low eccentricity, high circularity and solidity), dark and evenly
  dense (high mean haematoxylin, high gradient for its size), one dark blob. Its ring is often crowded with
  other lymphocytes (higher ring haematoxylin) and has little eosin.
- **Epithelial**: large (about 40 µm²), oval, paler with open chromatin and moderate texture. Its ring holds
  cytoplasm and neighbouring nuclei in sheets.
- **Neutrophil**: medium size, lobed. That means lower solidity and circularity, more dark blobs, higher dark
  contrast and haematoxylin SD, and pink granular cytoplasm inside the outline and in the ring (higher eosin).
- **Macrophage**: large and pale (lowest haematoxylin), often kidney-shaped or indented (lower solidity). It
  has more eosin in and around the mask, and a quieter ring (lower ring haematoxylin), because macrophages sit
  alone in stroma with plenty of cytoplasm.

## Why I expect it to work, and its limits
Lymphocyte against epithelial should be strong, because size, roundness and darkness all point the same way.
Neutrophils mostly depend on lobation (solidity, dark blobs) and eosin. Macrophage against epithelial is the
weak point: both are large and pale. I expect macrophage F1 to be low but above zero, thanks to the bias push.
Staining varies between hospitals, so the stain features have moderate weights, and the size and shape
features carry most of the decision.

`probe.py` is only a sanity check. It shows each class's prototype and runs the model on a made-up population
built from the same assumed means. Those numbers come from my own assumptions, not from data, and say nothing
about the real score.
