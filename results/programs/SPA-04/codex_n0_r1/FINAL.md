# Hand-written breast tissue compartment model

`weights.py` implements `build(features, classes)` using only NumPy and fixed,
manually chosen biological rules. It reads no files, uses no network or processes,
and is deterministic. No patient expression, labels, training, optimization, or
fitting were used. The returned model has 42 hidden ReLU units, three output
logits, and a zero-valued linear `W0` term.

The model uses 21 gene-expression panels. Each panel is a weighted mean of the
specified log-normalized expression values, followed by a lower threshold and an
upper ceiling. Two ReLUs implement each panel exactly:
`relu(panel - lower) - relu(panel - upper)`. Thresholds discount weak background
expression; ceilings limit the influence of very abundant marker programs.
Every weight and threshold is written explicitly in the source. Available gene
names determine column placement and panel normalization; class names determine
output row placement.

- **Invasive cancer:** KRT8/18/19/7 and epithelial surface/junction genes such as
  EPCAM, TACSTD2, and CLDN4 supply the main evidence. Separate secretory/luminal
  and basal-keratin panels support both ER-positive and triple-negative disease.
  ESR1 and PGR are supplementary, never required. Combined epithelial panels
  add capped support for cancer in mixed spots, and epithelial evidence reduces
  the competing stromal and lymphocyte logits.
- **Stroma:** DCN, LUM, DPT, PDGFRA, and collagens provide the main evidence.
  Activated fibroblast, additional extracellular-matrix, contractile, and
  endothelial panels provide smaller contributions. Collagen expression alone
  does not negate evidence of carcinoma, since the invasive label includes
  cancer mixed with stroma.
- **Lymphocytes:** CD3/T-cell-receptor genes and B-cell genes such as MS4A1 and
  CD79A/B carry the largest weights. Plasma-cell identity, general leukocyte
  markers, and cytotoxic-cell markers provide supporting evidence. T- and
  B-cell evidence adds together to support TLS. Immunoglobulin support is weak
  and capped because a small plasma-cell population can contribute abundant Ig
  RNA. Broad antigen presentation and macrophage markers such as HLA-DRA, LYZ,
  and C1Q are not treated as direct lymphocyte evidence.

These lineage programs should transfer across patients more reliably than
subtype-specific tumor markers alone. The treatment of mixed spots follows the
task's inclusive invasive-cancer annotation. A modest cancer intercept resolves
spots lacking useful marker evidence, consistent with cancer's predominance in
the stated training counts; it is not a fitted class prior.

Validation completed successfully:

- `python3 check.py`: valid shapes and finite values; H=42, within the limit.
- `python3 run.py smoke_model.py`: 11 fixed artificial marker examples behaved
  as intended, including both epithelial subtypes, fibroblasts, T/B/plasma cells,
  mixed compartments, macrophage RNA, and isolated Ig RNA. Repeated builds were
  identical, and reversing feature and class orders preserved aligned logits.

The weights were not adjusted using the synthetic results. These checks verify
implementation behavior, not predictive performance. No real-data score is
available. Expected limitations include epithelial-poor/mesenchymal carcinoma,
substantial admixture, variable RNA capture, and differences between molecular
cell composition and histological region labels. The model identifies epithelial
identity rather than malignancy itself; exclusion of normal glands and DCIS is
therefore relevant to its intended use.
