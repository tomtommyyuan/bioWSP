# Hand-written PBMC classifier

`weights.py` implements `build(features, classes)` for all 16 requested
populations. It returns deterministic float32 numpy arrays with a 64-unit hidden
layer. All marker choices, expression scales, class contributions, and offsets
are fixed biological judgments written in the source. No training, fitting,
external references, or expression data were used. The build function performs
no file access, network access, or process creation.

The model adds shared lineage evidence and subtype evidence. Each marker signal
is a weighted sum of the supplied log-normalized expression, divided by a fixed
scale and capped at one. For nonnegative expression, this is implemented exactly
as `min(s, 1) = 1 - relu(1 - s)`. Each signal therefore needs one hidden unit.
`W0` is zero; `W1`, `b1`, `W2`, and `b` compile the fixed capped-score rules into
the requested architecture. Scores are decision values, not calibrated
probabilities. Gene and class indices are resolved by name.

The principal biological distinctions are:

- **Broad lineages:** CD3/TCR and T accessory genes support T cells;
  MS4A1/CD79 and B identity genes support B cells; LYZ/CTSS/LST1 and leukocyte
  receptors support myeloid cells; TYROBP/FCER1G together with cytotoxic and NK
  receptor genes support NK cells. Conflicting lineage signals reduce scores.
- **B cells:** TCL1A, IGHD, FCER2, and IL4R favor naive cells. Switched
  immunoglobulins, CD27, TNFRSF13B, and additional memory markers favor memory
  cells. IGHM has little subtype weight, allowing unswitched intermediate cells
  to be classified with memory B cells.
- **Monocytes and dendritic cells:** S100A8/A9/A12, FCN1, VCAN, and CD14 favor
  classical monocytes; FCGR3A, CDKN1C, TCF7L2, and MS4A7 favor non-classical
  monocytes. FCER1A/CD1C/CLEC10A/CD1E support cDC2. LILRA4/CLEC4C/IL3RA,
  a separate pDC program, JCHAIN, and GZMB support pDCs.
- **Conventional T cells:** CD8B and CD8A distinguish CD8 cells, with weaker CD4
  support for CD4 cells. LEF1/TCF7/CCR7/SELL and supporting markers favor naive
  cells. IL7R/S100A4/AQP3 plus retained homing markers favor CD4 central memory;
  loss of the naive program and ANXA1/granzymes/CCL5 favor effector memory.
- **Specialized T cells:** FOXP3, IL2RA, CTLA4, and independent regulatory
  markers support Tregs. SLC4A10/KLRB1, PLZF-associated and IL18 receptor genes,
  and TRAV1-2 support MAIT cells. TRDC, TRGC1/TRGC2, and selected variable chains
  support gamma-delta T cells. TRDC alone does not penalize NK cells because NK
  RNA can contain it.
- **NK subtypes:** FGFBP2/FCGR3A and a maturation program favor CD56-dim cells;
  XCL1/XCL2, GZMK, KLRC1, and supporting NCAM1 expression favor CD56-bright cells.
  NCAM1 detection is not required.

Pooling complementary markers makes the rules less dependent on any one
transcript being detected. Capping their contributions limits the influence of
highly abundant or ambient transcripts. Shared lineage rules provide context
for markers such as FCGR3A, GZMB, and KLRB1 that occur in multiple populations.
These mechanisms motivate the model, but they do not establish its accuracy.

Validation uses only the allowed commands. `python3 check.py` passed shape,
value, sandbox-build, and synthetic-input checks. `python3 run.py model_audit.py`
checks determinism, feature/class reordering, the capped-score identity, and
marker saturation. The audit does not fit or modify weights.

No development or hidden-test scores are available. The largest expected
uncertainty is between neighboring RNA states, especially naive versus central
memory CD4 T cells and central versus effector memory CD4 T cells. The original
labels also used surface proteins, so their boundaries need not be fully
recoverable from RNA alone. No macro-F1 or per-class performance is claimed.
