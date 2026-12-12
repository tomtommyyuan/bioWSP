The final model is in `weights.py`. Its `build(features, classes)` function
returns NumPy float32 arrays implementing the specified linear-plus-ReLU model:
`W0` (7, 33538), `b` (7,), `W1` (54, 33538), `b1` (54,), and `W2` (7, 54).
Every coefficient, threshold, and bias was set by hand. There is no training,
fitting, randomness, file access, network access, or process creation in
`build()`. Gene and class names determine array positions.

The classifier combines 81 genes into overlapping laminar marker scores and
broader tissue-composition signals. All 81 gene names occur in `features.txt`.
The main biological hypotheses are:

| Class | Principal evidence |
| --- | --- |
| L1 | RELN, NDNF, CXCL14, and astrocyte/pial signals, especially with relatively little neuronal expression |
| L2 | HPCAL1, CUX2, LINC00507, CALB1, and C1QL2, with support from CBLN2 |
| L3 | FREM3, CUX2, LINC00507, CBLN2, and RASGRF2, with modest neurofilament support |
| L4 | RORB, supported by TRPC3, IL1RAPL2, and other weaker middle-layer signals |
| L5 | PCP4, FEZF2, BCL11B, ETV1, and CRYM |
| L6 | TLE4, SYT6, FOXP2, TBR1, THEMIS, and weaker deep-layer/subplate markers |
| WM | MBP, PLP1, MOBP, and other oligodendrocyte/myelin genes, particularly relative to neuronal expression |

Markers shared between neighboring layers contribute to multiple classes.
Selected competing markers subtract evidence. This allows, for example, deep
layer markers to reduce a superficial prediction without requiring every
expected marker to be detected. PCP4 and myelin expression receive substantial
weight because the task describes their use in guiding the original labels.

Of the 54 hidden units, 46 cap selected direct marker contributions using
`min(x, cap) = x - relu(x - cap)`. The remaining eight implement fixed evidence
thresholds: myelin relative to neuronal expression, astrocyte expression
relative to neuronal expression, low neuronal expression, two superficial-layer
comparisons, and support for L4, L5, and L6. These pooled terms use the original
log-expression values; the caps apply only to the selected direct marker
terms. The architecture therefore combines graded marker evidence with
composition-dependent decisions suitable for spots containing several cells.

The modest L3 intercept provides a default for weakly informative profiles.
The supplied hidden-test class counts were not used to set weights or priors.

Validation completed:

- `python3 check.py` passed the sandbox, shape, value, and synthetic-input checks.
- `python3 run.py validate_model.py` confirmed deterministic builds, correct
  behavior under feature/class reordering, and finite float32 arrays.
- Seven fixed, idealized synthetic marker profiles each selected their intended
  class. These probes did not change any model coefficients.

There is no measured biological accuracy or macro-F1. The synthetic examples
only illustrate the intended behavior. Layer boundaries, sparse transcripts,
mixed cells, retained low-quality spots, donor variation, and the imperfect
specificity of individual markers remain important limitations. Distinguishing
L2 from L3 and separating RORB-positive L3/L4/L5 populations are particularly
uncertain. Without coordinates or histology, the model also cannot enforce
anatomically contiguous layers or reliably resolve all glia-rich cortical spots.
