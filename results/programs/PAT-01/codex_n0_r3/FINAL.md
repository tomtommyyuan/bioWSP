# Hand-written nuclear morphology model

`weights.py` supplies `build(features, classes)` and returns float64 NumPy
arrays for the specified model, with 12 ReLU hidden units. All parameters are
manual constants or algebraic conversions of those constants into weights.
There is no training, fitting, data loading, network access, or randomness in
`build()`.

The malignancy score combines six groups:

| Signal | Relative weight | Measurements |
| --- | ---: | --- |
| Nuclear size | 1.80 | Worst and mean radius |
| Contour indentation | 1.80 | Worst and mean concave-points values |
| Concavity severity | 0.25 | Worst and mean concavity |
| Grey-level variation | 0.75 | Mean and worst texture |
| Local contour variation | 0.35 | Worst and mean smoothness |
| Size variability proxy | 0.40 | Radius standard error |

Each measurement is centered at its supplied training median and divided by
a hand-selected round scale consistent with the supplied percentile range.
Related measurements are averaged within each group so that including both
mean and worst summaries does not give them two full independent weights.
The exact centers, scales, shares, and bend locations are documented in
`weights.py`.

Malignant lesions often have enlarged nuclei, irregular and indented nuclear
contours, and heterogeneous chromatin. Size and concave-point measurements
therefore dominate. Worst summaries emphasize the most atypical nuclei;
means add evidence about whether abnormalities extend across the image.
Texture measures grey-level variation, not mean darkness. The input named
smoothness measures local radius variation, so larger values contribute
positively. Radius standard error has a smaller contribution because it is
only a proxy for heterogeneity and also depends on the number of nuclei.

Each group has a piecewise-linear response. Its slope is reduced outside
manual lower and upper bends, retaining 10–25% of the original slope. This
limits the influence of an isolated extreme measurement while preserving a
strictly increasing response for every used feature. Two ReLUs per group
implement these slope changes exactly. There are no learned interactions.

Perimeter and area are omitted because radius already represents size.
Compactness is omitted because it overlaps contour information and its
documented formula does not match the input scale. Concave-points values
are used on their supplied fractional scale, never interpreted as counts.
Symmetry, fractal dimension, and the remaining standard errors are omitted
because their independent diagnostic contribution or direction is less
clear from the supplied descriptions.

The all-median reference vector receives score -1. This is a hand-chosen
benign-side offset reflecting that benign records are more common; it is
not a calibrated probability or a guarantee of a particular predicted class
share. The offset does not affect AUROC. Class rows and feature columns are
resolved by name.

Validation uses the permitted checker and `verify_model.py`, which checks
array shapes, finite values, determinism, invariance to feature/class
reordering, increasing responses through the tail regions, and synthetic
size/contour changes. Synthetic profiles are constructed from the supplied
percentiles; they are not real records and were not used to fit parameters.
No AUROC, accuracy, sensitivity, or specificity can be established without
the hidden evaluation.

Both permitted validation commands completed successfully:

- `python3 check.py`: CHECK OK; 2-by-30 linear weights and 12 hidden units.
- `python3 run.py verify_model.py`: all synthetic structural and behavioral
  checks passed.
