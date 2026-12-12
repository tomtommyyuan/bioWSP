# Final hand-written nucleus classifier

The final model is `weights.py`, development evaluation **10**, with evaluator
SHA-256 prefix `c8aeee391c4e`. It scored **0.7047 macro F1** and **0.8496 accuracy**
on the 7,233 development nuclei. Reported recalls were epithelial **0.84**,
lymphocyte **0.87**, neutrophil **0.48**, and macrophage **0.78**. This was the
highest macro F1 among the ten evaluated versions; version 9 had higher accuracy.

## How it works

`build(features, classes)` constructs the requested linear-plus-ReLU model with
38 hidden units. Every coefficient and threshold is hand-written. The function
uses NumPy, is deterministic, resolves inputs and outputs by name, and does not
read files, access a network, or start processes. There was no training,
regression, optimizer, gradient update, or synthetic-data fitting. Revisions and
final selection used only the evaluator's aggregate development metrics.

The logits express four morphological hypotheses:

- **Epithelial:** intermediate or large nuclei, often elongated, with surrounding
  nuclear staining supporting membership in an epithelial group. Very large
  nuclei receive only a mild size penalty, allowing atypical tumour nuclei.
- **Lymphocyte:** small, compact, smooth, chromatin-rich nuclei. Excess area,
  major-axis length, elongation, and indentation reduce this score.
- **Neutrophil:** indented outlines and coarse, strongly contrasting chromatin.
  Contrast is compared with overall haematoxylin staining and the spatial
  gradient to reduce confusion with stain intensity or fine nuclear texture.
  Dark-blob count supplies only weak, capped evidence because Otsu components
  need not correspond to anatomical lobes. Extremely small dark fractions are
  penalized to reduce confusion with pale nuclei containing a dark nucleolus.
- **Macrophage:** large, broad, pale instances with a relatively small dark part,
  consistent with annotations that include cytoplasm. Narrow, strongly elongated,
  or heavily stained instances receive lower scores.

ReLU hinges implement soft size and shape penalties; pairs of hinges implement
bounded evidence. In particular, ring staining has a capped influence: dense
lymphoid infiltrates can also have dark neighbouring nuclei. Macrophage size
rewards and neutrophil contrast rewards also saturate. Perimeter, haematoxylin
standard deviation, and both eosin features receive zero weight, avoiding extra
dependence on redundant shape/contrast measurements and variable eosin staining.

These rules reflect recognizable H&E morphology while accommodating sectioning,
stain variation, and imperfect correspondence between an annotated mask and a
biological nucleus. The logits are decision scores, not calibrated probabilities.

## All development evaluations

Recall columns contain the evaluator's rounded values. Exactly ten evaluations
were used; no hidden test data or individual development examples were accessed.

| Call | Change from preceding version | Macro F1 | Accuracy | Epithelial recall | Lymphocyte recall | Neutrophil recall | Macrophage recall |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | Initial morphology rules | 0.5185 | 0.7401 | 0.53 | 0.94 | 0.27 | 0.92 |
| 2 | Rebalanced class offsets; stronger indentation evidence | 0.6051 | 0.7780 | 0.76 | 0.81 | 0.27 | 0.81 |
| 3 | Neutrophil contrast relative to mean stain | 0.6125 | 0.7630 | 0.71 | 0.82 | 0.57 | 0.77 |
| 4 | More selective neutrophil offset; weaker large-epithelial penalty; broadness and elongation rules | 0.6299 | 0.8020 | 0.79 | 0.82 | 0.34 | 0.79 |
| 5 | Stronger blob-count reward and weaker contrast reward | 0.5781 | 0.7130 | 0.62 | 0.81 | 0.14 | 0.81 |
| 6 | Weak blob-count reward capped at two; stronger relative contrast | 0.6700 | 0.8170 | 0.82 | 0.83 | 0.56 | 0.78 |
| 7 | Penalized very small dark fractions for neutrophils | 0.6843 | 0.8226 | 0.82 | 0.83 | 0.54 | 0.80 |
| 8 | Included fine spatial gradient in contrast comparison | 0.6852 | 0.8266 | 0.84 | 0.83 | 0.43 | 0.80 |
| 9 | Capped ring-staining evidence for epithelial/lymphocyte distinction | 0.7030 | 0.8568 | 0.84 | 0.89 | 0.45 | 0.78 |
| **10** | **Stronger epithelial elongation evidence; final model** | **0.7047** | **0.8496** | **0.84** | **0.87** | **0.48** | **0.78** |

## Validation and limits

`python3 check.py` checks the final model's shapes, finite values, and execution.
`python3 run.py sanity_check.py` checks six hand-constructed morphological cases,
determinism, finite arrays, and invariance to feature/class name reordering.
These synthetic examples are illustrative checks, not performance estimates.

Development performance was used to select the model and is not an independent
test estimate. The rare-class recalls are based on only 96 neutrophils and 158
macrophages from 11 patients; unseen-patient performance remains unmeasured.
