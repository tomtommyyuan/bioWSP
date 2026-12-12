# Hand-written immune-cell classifier

`weights.py` provides `build(features, classes)` and returns float32 NumPy arrays
for the specified model: `W0`, `b`, `W1`, `b1`, and `W2`. The hidden layer has
22 units. Every coefficient, threshold, and intercept is explicitly specified;
there is no training, fitting, randomness, file access, network access, or
process creation inside `build()`.

The classifier combines several independent RNA markers for each broad
lineage. B-cell evidence includes CD79A/B, MS4A1, and CD19; monocyte evidence
includes LYZ, CD14, FCN1, VCAN, and S100A8/A9; NK evidence includes NKG7, GNLY,
KLRD1, and KLRF1. CD3 and T-cell receptor transcripts support all four T-cell
classes and oppose NK classification. Shared antigen-presentation and innate
markers provide smaller auxiliary contributions. Marker programs saturate so
that exceptionally abundant transcripts have bounded influence.

Within T cells, CCR7, LEF1, TCF7, MAL, and other naive-associated genes oppose a
memory-associated program containing S100A4, ANXA1, IL32, and effector genes.
This difference is clipped to a bounded naive/memory score. CD8A and, more
strongly, CD8B identify CD8 T cells; sparse CD4 and CD40LG transcripts provide
supporting CD4 evidence. CD8 identity competes against the better of the two
CD4-state scores, so an effector-like expression program does not automatically
exclude a CD8 cell. The specified CD45RA-positive protein gate can also contain
effector cells that re-express CD45RA.

Regulatory identity uses FOXP3, IL2RA, CTLA4, RTKN2, IKZF2, and TIGIT, with a
bounded contribution from supporting markers. IL7R expression opposes the
regulatory score, reflecting the CD127-negative protein definition. Missing
IL7R alone cannot trigger a regulatory call. Treg identity also competes against
the better CD4-state score, allowing both naive and memory Tregs. Individually
capped core markers and redundant evidence reduce dependence on any single
detected transcript.

These choices should capture established PBMC lineage differences while giving
the smaller CD8 and regulatory classes explicit identity evidence. Gene-level
RNA cannot directly resolve the CD45RA/RO protein distinction, and transcript
dropout or RNA/protein disagreement can obscure CD8, CD25, and CD127 status.
Central-memory versus naive CD4 cells, and sparsely detected Tregs, remain
particularly uncertain. No hidden-test performance is known or claimed.

Validation completed:

- `python3 check.py`: passed shape, value, and synthetic-execution checks;
  reported 331 nonzero entries in W0 and 22 hidden units.
- `python3 run.py review_model.py`: passed 17 manually constructed examples
  covering all seven classes, selected marker dropouts, regulatory cells in
  both states, and cytotoxic CD8 cells. Also verified the state-score algebra,
  marker saturation, deterministic rebuilding, and feature/class reordering.

The constructed examples are implementation checks, not real data or a
performance estimate. No weights were fitted or adjusted from their results.
