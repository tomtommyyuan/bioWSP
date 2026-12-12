The final model is `weights.py`. Its `build(features, classes)` function returns
the specified NumPy arrays: W0 (7, 33538), b (7,), W1 (53, 33538), b1 (53,),
and W2 (7, 53). It uses 112 genes. Every coefficient, cap, and offset was
chosen by hand from biological marker knowledge; no parameters were fitted,
and no real expression profiles or evaluation labels were accessed. Building
the model is deterministic and performs no file reads, network access, or
process creation.

The model combines positive and negative lineage evidence. CD79A/B, MS4A1,
and related markers support B cells; LYZ, CD14, FCN1, and S100-family markers
support monocytes. Cytotoxic and NK-receptor genes support NK cells, while
CD3 and T-cell receptor genes support all four T-cell classes. TYROBP and
FCER1G provide additional innate-lineage evidence. TCR expression and CD8B
reduce NK scores, helping distinguish cytotoxic T cells from NK cells.

Within T cells, CD8A/B favor CD8 identity, and CD4 plus weaker helper-associated
markers favor CD4 identity. A naive program led by LEF1, TCF7, CCR7, and MAL
is balanced against a memory program including S100A4, ANXA1, GZMK, KLRB1,
and IL7R. The CD8 class also receives modest cytotoxic support because the
protein CD45RA-positive definition can include differentiated CD8 cells.
Total PTPRC expression is not used to infer CD45RA versus CD45RO.

Treg scoring uses FOXP3, IL2RA, CTLA4, IKZF2, RTKN2, and weaker supporting
markers, with a penalty for IL7R expression. A small coexpression bonus
rewards agreement between the FOXP3/IL2RA panel and the CTLA4/IKZF2/RTKN2
panel. Treg identity does not require a particular naive or memory program.
Several markers can substitute for an undetected transcript. The Treg
offset requires positive regulatory evidence without imposing the large
negative log-frequency prior that its rarity would produce.

The hidden units implement bounded marker contributions using
`min(s, c) = s - relu(s - c)` and the regulatory coexpression bonus using
`min(a, b) = a - relu(a - b)`. Lineage panels have comparable ceilings, and
individual T-state markers are capped. This should reduce sensitivity to
isolated highly expressed genes while retaining evidence across multiple
markers. Shared T-lineage terms support consistent comparisons between
T-cell subclasses.

Validation completed:

- `python3 check.py`: passed the supplied shape, value, and synthetic-input
  checks, including the hidden-layer size constraint.
- `python3 run.py validate_model.py`: passed determinism, finite-value,
  input-preservation, feature/class permutation, and shape checks. Ten
  hand-written marker profiles produced their intended classes, including
  naive Treg, a Treg example without FOXP3, and cytotoxic CD8 examples.

The synthetic examples were used only for implementation sanity checks;
they were not used to fit or revise the weights. They are not a performance
estimate. Hidden-test macro-F1, accuracy, and per-class metrics remain
unknown. Expected limitations include RNA dropout, imperfect correspondence
between RNA and surface proteins, and overlap between naive and central
memory T-cell programs. These are particularly relevant to Treg recall and
the CD4 naive/memory boundary.
