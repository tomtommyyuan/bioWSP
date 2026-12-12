# Handwritten immune-cell classifier

`weights.py` implements `build(features, classes)` and returns deterministic
NumPy arrays for the requested eight-class model. Every coefficient is a
handwritten constant. No observations, training, optimization, fitted
parameters, network access, file reads, or subprocesses are used by `build`.

The final model has 60 hidden units. Each implements a bounded marker score:

    s = sum(marker_weight[g] * x[g] / 3)
    bounded_score = s - relu(s - cap) = min(s, cap)

The linear branch adds each score's initial contribution; the hidden branch
subtracts the contribution above its cap. This preserves evidence from sparse
marker detection while limiting the influence of a single abundant transcript.
The divisor of 3 is a fixed, approximate scale for detected expression, not a
quantity estimated from data. Genes are located by name, repeated symbols are
pooled within bounded signals, and missing markers are skipped.

The main biological decisions are:

- **B cells:** CD79A/B, MS4A1, CD19, and additional B-lineage genes. Antigen
  presentation contributes modestly because it is shared with monocytes.
- **CD14 monocytes:** CD14/FCN1/VCAN, LYZ, S100A8/A9/A12, and mature myeloid
  programs provide redundant evidence.
- **CD34 progenitors:** CD34, SPINK2, and stem-cell genes, with separate support
  for myeloid- and lymphoid-primed progenitors. Shared genes such as SOX4 have
  smaller weights than lineage-specific markers.
- **NK cells:** innate receptors, TYROBP/FCER1G, NKG7, and GNLY. CD3 expression
  and CD8B oppose NK classification, helping distinguish cytotoxic T cells.
- **T cells:** CD3 and supporting T-lineage genes give all four T classes common
  evidence. CD8A/B favor the CD8 population; CD4 and helper-associated genes
  favor the CD4 populations. CCR7, TCF7/LEF1, MAL, SELL, and related signals
  support naive cells. S100A4, ANXA1, IL32, and other memory-associated signals
  support memory helper cells. IL7R supports conventional helper cells but is
  insufficient by itself to distinguish naive from memory.
- **Treg:** FOXP3, IL2RA, and CTLA4 receive strong weights, supplemented by
  IKZF2/4, RTKN2, and several weaker regulatory-associated programs. Naive
  markers are compatible with resting regulatory cells.

Cross-lineage negative contributions help prevent subtype markers from
overriding strong evidence of another lineage. Biases are modest manual
tie-breakers, not inferred class frequencies. An entirely uninformative vector
defaults to CD4 naive T; the specified model has no abstention output.

The expected strengths are separation of broad immune lineages and resilience
to dropout of individual markers. The main uncertainty is separation of the
closely related T populations. Purification labels describe surface-protein
selection, whereas these inputs contain sparse gene-level RNA measurements.
PTPRC does not identify CD45RA versus CD45RO splice forms in this representation.
Some conventional immune receptor genes are also absent from the feature list.
Consequently, surface-marker dropout, overlapping T-cell states, and imperfect
purification can all cause errors that marker rules cannot resolve reliably.

Validation completed successfully:

- `python3 check.py`: accepted shapes, finite values, and synthetic inference;
  W0 has shape `(8, 32738)`, and the hidden layer has 60 units.
- `python3 run.py validate_model.py`: passed 14 explicit biological archetypes,
  the bounded-score algebra, determinism, feature/class reordering, duplicate
  symbols, four isolated abundance stress cases, and eight selected marker
  dropouts.

These are implementation and illustrative biological checks only. No real data
were inspected, and no hidden-test macro-F1, accuracy, precision, or recall is
available. The weights were not fitted or adjusted using the synthetic panels.
