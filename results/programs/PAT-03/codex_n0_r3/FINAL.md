# Hand-written nucleus classifier

`weights.py` supplies `build(features, classes)` and returns the five required
NumPy arrays. The model has 56 hidden ReLU units, arranged as 28 pairs. A pair
implements a clipped ramp, `relu(t) - relu(t - 1)`, so each morphological cue
has a bounded contribution to each class score. `W0` is zero; the bias and
hidden branch implement the classifier. Features and classes are located by
name, so either list can be reordered.

All thresholds, coefficients, and score offsets were written by hand using
H&E morphology and the units and unlabeled ranges supplied in `TASK.md`.
There is no training, fitting, optimization, randomness, data access, or
external dependency other than NumPy. `build()` does not read files, use the
network, or start processes.

## Biological rationale

- **Lymphocyte:** small, relatively round nuclei with condensed chromatin.
  Increasing area and width reduce this score. Absolute H staining and a
  weaker comparison with surrounding staining support dense nuclei.
- **Epithelial:** a broad range of larger, oval nuclei, often with relatively
  smooth outlines. This class receives broad size support without requiring
  a narrow stain intensity. Nearby H staining provides a modest additional cue.
- **Neutrophil:** appreciable outline indentations, several substantial dark
  components, and coarse chromatin contribute complementary evidence.
  Large area and width reduce the score. A dark component is not assumed to
  be a nuclear lobe, and low circularity alone has little influence.
- **Macrophage:** larger, pale nuclei receive support, with an additional
  modest contribution from elongated, indented outlines consistent with a
  reniform nucleus. Small outlines receive a strong penalty. Dense staining,
  coarse chromatin, and a crowded H-stained ring reduce the score.

Area supplies most of the size evidence; axes have smaller weights because
they measure related properties. Perimeter is deliberately unused because
area, axes, and circularity already capture its useful information. H standard
deviation and dark contrast are combined before contributing texture evidence,
with mean H subtracted to moderate dependence on stain strength. This is an
approximate adjustment, not stain invariance.

The ring is treated only as weak context, not as isolated cytoplasm. Eosin,
gradient, and Otsu dark fraction also have small weights. In particular,
dark fraction is not interpreted as the fraction above an absolute staining
threshold. All evidence saturates to limit the influence of extreme sizes,
unusual outlines, and scanner-dependent stain values.

The class offsets require affirmative evidence for the rare types without
applying the full empirical class imbalance as log priors. This is a manual
choice motivated by the equal class weighting of macro F1. The scores are
not calibrated probabilities.

## Validation and limitations

Both permitted checks passed:

- `python3 check.py` reported `CHECK OK`, accepting `W0` with shape `(4, 16)`
  and a hidden layer with 56 units.
- `python3 run.py validate_model.py` passed all eight invented morphological
  examples, repeatability, reordered feature/class lists, finite outputs,
  and the equivalence of the paired ReLUs to clipped ramps.

The custom check contains no search or weight updates. The weights were not
adjusted after either check. These examples are qualitative checks, not a
validation dataset.

No real nuclei or labels were inspected and no real-data metric is available.
Expected confusions include small epithelial nuclei versus lymphocytes,
pale epithelial nuclei versus macrophages, and nuclei whose annotations do
not preserve the usual neutrophil lobulation. Staining and annotation variation
across patients remain material limitations. No hidden-test performance is
claimed.
