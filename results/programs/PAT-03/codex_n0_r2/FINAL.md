The final model is in `weights.py`. `build(features, classes)` returns a
deterministic NumPy model with 44 ReLU units, four output scores, and a zero
linear skip matrix. It resolves both feature positions and class positions
by name. Every threshold, coefficient, and bias was written by hand; there
was no training, fitting, data access, or score feedback.

The hidden units implement 22 bounded, piecewise-linear scoring rules. Each
rule is a difference of two ReLUs, which limits the influence of extreme
measurements. The rules use physical sizes and the optical-density scales
specified in TASK.md:

- Lymphocytes gain evidence from small, compact outlines, dense chromatin,
  and stronger nuclear staining than the surrounding ring.
- Epithelial nuclei gain evidence from intermediate or large size, oval
  shape, and cellular or eosin-stained surroundings.
- Neutrophils gain evidence from outline indentations, several substantial
  dark components, and heterogeneous dense chromatin. A joint indentation
  and dark-component rule strengthens lobation evidence. Very small or very
  large outlines reduce their score.
- Macrophages gain evidence from large area, broad axes, pale chromatin,
  and a lightly stained ring. A joint rule rewards that combination; small
  area substantially reduces their score.

The rare-class biases require morphological evidence without applying the
full penalty implied by their low frequencies, consistent with the equal
class weighting of macro F1. Staining and ring effects are bounded because
stain intensity varies across hospitals and rings can contain several
tissue components. The Otsu dark fraction is only a weak occupancy cue.
Perimeter is omitted because area and circularity already encode it;
haematoxylin gradient is omitted because its additional diagnostic value
is uncertain beyond the other texture measurements.

These rules should distinguish clear morphological examples, but overlapping
cell appearances, annotation boundaries, and staining variation remain
limitations. No accuracy, recall, or macro F1 can be established without
labelled evaluation. The synthetic examples in `validate_model.py` check
implementation and illustrate intended behavior; they are not performance
estimates.

Validation completed successfully:

- `python3 check.py` accepted all model shapes and values and ran its random
  synthetic-input checks.
- `python3 run.py validate_model.py` confirmed deterministic builds, correct
  behavior under reordered feature and class names, and numerical agreement
  between the ReLU implementation and the direct bounded scoring rules.
  The four hand-constructed examples produced their intended cell types.

The weights were not adjusted using either check's outputs.
