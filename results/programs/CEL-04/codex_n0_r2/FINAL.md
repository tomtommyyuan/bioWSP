The final model is `weights.py`. Its deterministic `build(features, classes)`
returns NumPy float32 arrays for the specified eight-class model: `W0` has
shape `(8, 32738)`, `b` has shape `(8,)`, `W1` has shape `(60, 32738)`,
`b1` has shape `(60,)`, and `W2` has shape `(8, 60)`. It uses 237 distinct
available genes. Every coefficient and threshold was written by hand from
biological knowledge; there was no training, fitting, optimization, or access
to cell data. The build function performs no file, network, or process access.

The model first accumulates redundant lineage evidence, then distinguishes
the four T-cell populations through their differentiation and regulatory
programs. Feature and class names determine array positions, so their ordering
is not hard-coded.

| Population | Main evidence |
| --- | --- |
| B cell | CD79A/B, MS4A1, CD19, additional B-lineage genes, and antigen presentation |
| CD14 monocyte | CD14, LYZ, FCN1, S100A8/A9/A12, and supporting myeloid genes |
| CD34 progenitor | CD34, SPINK2, GATA2, stem-associated genes, and early lineage-priming genes |
| NK cell | GNLY, NKG7, PRF1, GZMB, NK receptors, and cytotoxic support genes |
| CD4 memory T | Shared T-lineage evidence plus IL7R, S100A4/A6, ANXA1, CD40LG, and other memory-associated genes |
| CD8 naive T | Shared T-lineage and naive-state evidence, with strong CD8B/CD8A contributions |
| CD4 naive T | CCR7, LEF1, TCF7, MAL, and secondary naive-state genes, supported by CD4/AQP3 |
| Treg | FOXP3, IL2RA, CTLA4, TIGIT, IKZF2, TNFRSF18, and redundant regulatory-state support |

The hidden layer bounds contributions rather than learning latent features.
For a nonnegative marker sum `s`, the identity
`s - relu(s - ceiling) = min(s, ceiling)` caps its influence using one hidden
unit. Individual T-cell markers generally saturate at 3–4.5 log-normalized
expression units. Four bounded ramps add modest evidence from elevated
IL32, LGALS1, S100A4, and S100A6. This preserves useful abundance differences
while limiting the influence of an isolated unusually abundant transcript.

These rules should help with sparse profiles because several genes can
support each decision when the sorting marker is undetected. Inhibitory
cross-lineage contributions discourage contradictory assignments. Shared
genes receive weaker or shared effects: antigen presentation alone is not
treated as B-cell identity, and CD8A does not penalize NK cells. IL7R supports
conventional CD4 cells and opposes the regulatory score. Secondary state,
cycling, and ribosomal modules have bounded, limited influence. Small fixed
intercepts balance the manually designed scores; they are not estimated
population frequencies.

The feature list lacks several familiar immunoglobulin and T-cell receptor
constant genes, so the model uses available alternatives such as CD79A/B and
CD3D/E/G. It does not attempt to infer CD45RA/RO directly from total PTPRC
expression: these sorting antigens represent isoforms that the supplied
gene-level vectors do not distinguish.

Validation completed successfully:

- `python3 check.py` accepted the array shapes and values and evaluated the
  supplied random synthetic inputs.
- `python3 run.py verify_model.py` passed 20 hand-constructed marker checks,
  covering all eight populations, removal of one important marker from each,
  and shared-marker cases involving NK/CD8 cells, B cells, and memory T cells.
  It also verified determinism, finite arrays, and invariance to reversing
  feature and class order.

The weights were fixed before these constructed checks and were not adjusted
using their outcomes. These checks validate implementation and intended rule
behavior; they do not estimate accuracy or macro-F1. Hidden-test performance
is unknown. The principal limitation is the biological overlap among the
purified T-cell samples, compounded by dropout of their most specific markers
and the difference between a purification label and a transcriptional state.
