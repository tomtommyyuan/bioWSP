# Hand-written immune-cell classifier

`weights.py` implements `build(features, classes)` and returns the five NumPy
arrays required for the model. It uses 202 genes and 40 ReLU hidden units for the
supplied feature list. All coefficients, thresholds, and decision offsets are
hand-written constants. Nothing is trained, fitted, or estimated from expression
data. Building the model is deterministic and performs no file access, network
access, or process execution.

The classifier combines broad lineage programs with finer T-cell evidence:

| Population | Main evidence |
| --- | --- |
| B cell | CD79A/B, MS4A1, CD19, BANK1, and supporting antigen-presentation genes |
| CD14 monocyte | CD14, LYZ, FCN1, S100A8/A9/A12, and myeloid genes |
| CD34 progenitor | CD34, SPINK2, GATA2, KIT, primitive-cell and early differentiation programs |
| NK cell | GNLY, NKG7, granzymes, NK receptors, and innate adaptors; opposing CD3 evidence |
| CD4 memory T | IL7R, S100A4, ANXA1, AQP3, GPR183, CD40LG, and memory-associated receptors |
| CD8 naive T | CD8A/B and resting T-cell genes; allowance for cytotoxic cells in CD45RA enrichment |
| CD4 naive T | CCR7, LEF1, TCF7, MAL, and other resting T-cell genes |
| Treg | FOXP3, IL2RA, CTLA4, IKZF2, TNFRSF18, RTKN2, TIGIT, and supporting regulatory genes |

Each hidden unit implements a capped positive marker score using
`min(s, c) = s - relu(s - c)`. The direct weights add `s`; the hidden contribution
subtracts its excess above `c`. Caps limit the influence of unusually abundant
transcripts and large groups of weaker markers. Combining several markers lets
evidence survive the loss of an individual transcript. Strong alternative-lineage
evidence lowers competing scores. Shared genes receive weaker or shared effects:
antigen presentation supports both B cells and monocytes, and cytotoxicity supports
both NK and CD8 cells.

The T-cell rules avoid relying on detection of CD4 alone. Regulatory evidence can
outweigh a naive expression program, allowing resting Tregs. CD45RA/RO identity is
not inferred directly from total PTPRC expression, since the input is gene-level
3-prime RNA sequencing. Gene and class positions are resolved by name; absent
markers are skipped.

Validation completed successfully:

- `python3 check.py`: sandbox construction, array shapes, finite values, hidden
  layer size, and execution on synthetic inputs passed.
- `python3 run.py verify_model.py`: deterministic construction, class/feature
  ordering, unused-gene invariance, and 12 illustrative expression profiles passed.
  Examples include all eight populations, cytotoxic CD8 cells, naive Tregs, and
  individual CD8A/CD8B dropout. These examples did not fit or change the weights.

The expected strength is separation of broad immune lineages using established,
redundant expression markers. The largest uncertainty is discrimination among
closely related T-cell enrichment populations under sparse transcript detection.
Purification labels can also differ from transcriptomic identity. No real cells
were available, so these checks provide no estimate of hidden-test macro-F1,
accuracy, precision, or recall.
