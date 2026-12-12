# Hand-written breast tissue compartment classifier

`weights.py` implements `build(features, classes)` using only NumPy and fixed,
manually chosen constants. It returns float32 arrays for the specified model:
`W0` (3, 18714), `b` (3,), `W1` (41, 18714), `b1` (41,), and `W2` (3, 41).
Gene and class names determine their positions. The 14 biological panels contain
139 distinct genes, all present in the supplied feature vocabulary; other genes
have zero weight. No training, fitting, data-dependent parameter selection,
network access, file reads, processes, or randomness occur inside `build()`.

## Biological rationale

- **Invasive cancer:** KRT8/18/19, EPCAM, MUC1, and related epithelial markers
  supply the main evidence. Junction and epithelial differentiation genes
  reinforce it. Separate bounded luminal/secretory and basal keratin panels
  support different breast cancer phenotypes without requiring an ER-positive
  program. Epithelial evidence receives relatively strong weight because the
  cancer class explicitly includes spots mixed with stroma or lymphocytes.
- **Stroma:** DCN, LUM, fibrillar collagens, PDGFRA, and other fibroblast markers
  supply the main evidence. A broader extracellular matrix panel reinforces it;
  weaker endothelial and mural-cell panels cover vascular connective tissue.
  Nonspecific markers such as VIM and S100A4 are not used as stromal identifiers.
- **Lymphocytes:** Pan-leukocyte/lymphoid markers are combined with specific T-
  and B-cell programs. Their contribution is
  `1.70 * max(T, B) + 0.60 * min(T, B)`, allowing either lineage to dominate and
  giving additional credit to mixed aggregates. A bounded plasma-cell panel
  emphasizes MZB1, JCHAIN, DERL3, and TNFRSF17, with only small immunoglobulin
  weights. Cytotoxic markers contribute modestly. A myeloid-excess penalty
  reduces confusion with macrophage-rich tissue. HLA genes and CD74 alone do
  not count as evidence for lymphocyte aggregates.

Each panel is a fixed weighted mean of the provided log1p(CP10K) values. Its
denominator is the sum of its listed marker weights. Missing markers, if any,
contribute zero without changing the denominator.

## Nonlinear behavior and prior

Twenty-six hidden units cap selected abundant genes' contributions to the
linear scores. Caps range from 3.5 to 4.3 on the supplied log-expression scale,
reducing domination by a few keratin, collagen, or immune transcripts. Twelve
units implement six thresholded, bounded panel bonuses. Two units implement
the T/B maximum/minimum combination, and one implements the myeloid penalty.
All hidden features act directly on the original input; the panel bonuses do
not operate on the individually capped values.

The biases are 0.45 for cancer, 0.10 for stroma, and -0.65 for lymphocytes. This
is a modest preference for the common cancer class when evidence is weak,
rather than a fitted or calibrated prevalence model. The weights, thresholds,
caps, and margins were all fixed by biological judgment before the synthetic
checks. The output logits are evidence scores, not calibrated probabilities.

## Validation

`python3 check.py` passed the supplied shape, value, sandbox, and synthetic
execution checks. It reported 96 nonzero entries in `W0` and 198 in `W1`.

`python3 run.py validate_model.py` passed fixed synthetic checks for luminal
and basal epithelial profiles, fibrous stroma, T-cell, B-cell, and plasma-cell
aggregates, a mixed T/B aggregate, cancer/stroma and cancer/T-cell mixtures,
and macrophage-rich stroma. Isolated immunoglobulin and antigen-presentation
controls did not predict lymphocytes. Repeated builds produced identical
arrays, and reversing gene and class order preserved the corresponding logits.
The profiles sum to CP10K; mixtures are formed in normalized transcript space
before taking logarithms. Their mixture fractions describe RNA contributions,
not cell fractions. The validation script is retained for reproducibility.

These checks establish implementation consistency and selected qualitative
behaviors only. They do not estimate macro-F1, accuracy, precision, or recall.
No real expression profiles, labels, or scoring feedback were available or
used, and no weights were adjusted in response to the synthetic checks.

## Expected strengths and limitations

Multiple lineage markers should transfer across patients better than a single
tumor marker or a subtype-specific signature. Bounded secondary programs and
the T/B combination accommodate heterogeneous tissue while limiting some
ambient-expression and macrophage confounders.

Performance on the hidden patients remains unknown. RNA composition does not
exactly match the pathologist's assessment of a mixed 55-micrometre spot.
Sparse cancer cells in fibrous tissue, epithelial-marker-low carcinoma,
unusual lymphoid compositions, and section-specific capture differences can
therefore cause errors. The epithelial program also does not establish
malignancy by itself; its interpretation relies on the task's exclusion of
normal glands and DCIS from the evaluated classes.
