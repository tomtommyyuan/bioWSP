The final classifier is `weights.py`, which provides `build(features, classes)`
and returns numpy arrays for the specified seven-class model. Every coefficient,
bias, and threshold is a handwritten constant. Construction is deterministic and
uses no files, network, processes, training, or fitting.

The model uses 52 hidden units to bound the influence of 52 marker modules. For
nonnegative log-normalized RNA input, each module computes
`min(sum(gene_weight * expression) / cap, 1)`. This is implemented exactly as a
linear contribution minus a ReLU above the cap. Bounding evidence prevents very
abundant transcripts from contributing without limit. Multiple markers provide
alternative sources of evidence when individual transcripts are undetected.

| Class | Principal evidence |
| --- | --- |
| B_cell | CD79A/B, MS4A1, CD19, CD22 and BANK1; weaker immunoglobulin and antigen-presentation support |
| CD14_monocyte | CD14, FCN1 and LYZ, supported by myeloid S100 genes, LST1, AIF1 and related lineage markers |
| NK_cell | GNLY/NKG7, KLRD1/KLRF1, cytotoxic effectors and innate adaptors, opposed by T-receptor evidence |
| CD4_memory_T | Shared T-cell identity, CD4 support, S100A4/ANXA1 and complementary GZMK, KLRB1 and RORA/GPR183 programs |
| CD8_naive_T | Shared T-cell and naive programs, strong CD8B/CD8A evidence and weaker NELL2 support |
| CD4_naive_T | Shared T-cell identity, CD4 support, CCR7/LEF1/TCF7, MAL and quiescence/homing genes |
| Treg | Strong FOXP3, IL2RA and CTLA4 evidence; IKZF2, RTKN2 and additional regulatory markers; negative IL7R evidence |

All T-cell classes receive the same CD3/TRAC and supporting T-lineage score.
Conflicting lineage evidence reduces their scores. Naive and memory programs
then distinguish conventional CD4 subsets. The regulatory score accommodates
both naive and memory states, and its negative intercept requires affirmative
regulatory evidence even when IL7R is undetected. Activation-associated genes
receive weaker regulatory weights than the principal markers. Biases are
handwritten defaults, not estimated class-frequency priors.

This should work best for the distinct B-cell, monocyte and NK transcriptional
programs. T-subtype assignments are intrinsically less certain: gene-level 3'
RNA does not resolve the CD45RA/RO protein definitions, CD4/CD8 transcripts can
drop out, and activated conventional T cells share some regulatory markers.
CD45RA positivity can also include effector-like CD8 cells; the CD8 score allows
some cytotoxic expression instead of requiring an exclusively naive program.

Validation completed successfully:

- `python3 check.py`: valid shapes and finite values; 52 hidden units,
  480 nonzero W0 entries and 103 nonzero W1 entries.
- `python3 run.py validate_model.py`: 11 illustrative profiles covering every
  class, naive and memory Tregs, and selected marker-dropout cases; deterministic
  construction, name-based ordering, missing-gene handling, saturation and
  equivalence to the direct bounded-module calculation.

The illustrative profiles only check intended behavior. No coefficients were
adjusted using their results. No real cells or scoring feedback were available,
so hidden-test macro-F1, accuracy and per-class performance remain unknown.
