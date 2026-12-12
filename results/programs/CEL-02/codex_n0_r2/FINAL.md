The final classifier is `weights.py`, exposing `build(features, classes)`.
It returns float32 arrays for the specified model: `W0` has shape
`(7, 33538)`, `b` has shape `(7,)`, and the optional hidden layer has 56 units.
Gene and class names determine their array positions. Every coefficient,
intercept, and threshold is a hand-written constant; no weights were trained
or fitted. Building the model uses only numpy and the supplied name lists,
with no file access, network access, subprocesses, or randomness.

The model combines complementary biological signals:

- B cells: CD19, MS4A1, CD79A/B, CD22, BANK1, and additional B-lineage genes.
  Antigen-presentation genes contribute weak supporting evidence.
- CD14 monocytes: CD14, LYZ, FCN1, VCAN, S100A8/A9/A12, and myeloid genes.
- NK cells: GNLY, NKG7, KLRD1, KLRF1, and cytotoxic genes, supplemented by
  NCAM1, NCR1, XCL1/2, and SH2D1B to cover less cytotoxic NK profiles.
  T-cell receptor transcripts count against the NK assignment.
- All four T-cell classes share CD3 and T-cell receptor evidence, with
  counter-evidence from B-cell, myeloid, and NK markers.
- CD8 identity contrasts CD8A/B with CD4 and weaker CD4-associated signals.
  CD8B receives more weight than CD8A. CD4 transcript detection is not required.
- Naive versus memory state contrasts LEF1, CCR7, TCF7, SELL, MAL, and related
  genes against S100A4, ANXA1, AQP3, GZMK, and other memory-associated signals.
- Treg identity combines FOXP3, IL2RA, CTLA4, IKZF2, RTKN2, and supporting
  regulatory markers. IL7R supplies counter-evidence consistent with the
  CD127-low protein definition. Regulatory evidence can override either
  naive or memory state, and sufficient supporting markers can compensate
  for FOXP3 dropout.

The hidden layer implements 49 individual lineage-marker caps and seven
hinges for the three T-cell modules. Marker caps prevent a single highly
abundant transcript from dominating. Bounded T-cell modules prevent subtype
scores from growing without limit. These transformations are expressed
exactly using the permitted single ReLU layer; no module requires another
hidden layer. Combining several markers should improve tolerance to sparse
RNA detection compared with requiring each defining surface marker's RNA.

Validation completed successfully:

- `python3 check.py`: passed the supplied shape, value, and synthetic-input
  checks; confirmed 56 hidden units.
- `python3 run.py verify_model.py`: passed 11 fixed biological archetypes
  spanning all seven classes, including naive-state Tregs, FOXP3 dropout,
  less cytotoxic NK cells, and CD4 memory cells with cytotoxic RNA. Additional
  checks passed for CD19/CD14 dropout, deterministic construction, reordered
  features/classes, and lineage-marker saturation.

The synthetic examples are implementation sanity checks, not a calibration
or evaluation dataset. The weights were not changed in response to them.
No real cells or hidden-test feedback were accessed, so macro-F1 and accuracy
remain unknown. The main expected limitations are RNA dropout, overlap
between activated conventional T cells and Tregs, and the indirect nature of
the naive/memory distinction: gene-level PTPRC counts cannot distinguish
CD45RA from CD45RO, and surface protein abundance need not match RNA.
