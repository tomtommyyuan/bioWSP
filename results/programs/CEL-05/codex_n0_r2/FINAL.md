# Hand-written PBMC classifier

`weights.py` implements `build(features, classes)` and returns float32 numpy
arrays for the specified 16-class model. Every coefficient, expression scale,
threshold, and intercept is hand-written. There is no training, fitting,
randomness, data access, file access, network access, or process creation in
`build()`. Gene and class names determine array positions.

The model combines 56 capped marker programs with eight supporting
co-expression rules, using exactly 64 hidden units. For a nonnegative marker
sum `z`, the identity `min(z, 1) = z - relu(z - 1)` implements a cap using the
linear term and one hidden unit. Caps limit the influence of highly expressed
individual genes and pooled gene families. The other eight units implement
thresholded evidence for naive, memory, effector, regulatory, MAIT, and
gamma-delta programs, and a TCR-expression penalty for NK predictions.

Broad lineage scores combine positive identity markers with penalties for
incompatible lineages. Subtype scores then distinguish related populations:

| Populations | Main distinguishing evidence |
| --- | --- |
| Naive / memory B | Shared MS4A1 and CD79 markers; TCL1A, IGHD and FCER2 versus CD27, TNFRSF13B, AIM2 and switched immunoglobulins. IGHM is not treated as exclusively naive. |
| CD14 / CD16 monocytes | Shared myeloid markers; CD14, FCN1, VCAN and S100 genes versus FCGR3A, MS4A7, CDKN1C, TCF7L2 and LYPD2. |
| Dim / bright NK | Shared NK receptors, cytotoxic genes and innate adaptors; FGFBP2, SPON2 and FCGR3A versus XCL1/XCL2, GZMK, KLRC1 and NCAM1. |
| cDC2 / pDC | FCER1A, CD1C, CD1E and CLEC10A versus LILRA4, CLEC4C, TCF4, PACSIN1 and supporting secretory genes. |
| CD4 / CD8 T cells | Shared CD3/TCR expression; CD4 versus CD8A and the more T-specific CD8B. |
| Naive / central-memory / effector-memory T | LEF1, TCF7 and homing genes versus memory-associated S100A4/ANXA1, IL7R and helper markers, then GZMK, CCL5 and cytotoxic expression. |
| Treg | FOXP3, IL2RA, CTLA4, IKZF2 and additional regulatory markers, with co-expression support. |
| MAIT | SLC4A10, KLRB1, IL18 receptors, ZBTB16/RORC/CCR6 and TRAV1-2. |
| Gamma-delta T | TRDC, TRGC1/TRGC2 and selected variable-region genes, supported by CD3 expression. NK expression of TRDC alone is insufficient in the illustrative challenge. |

These markers reflect established immune-cell identity and differentiation
programs. Pooling related markers should provide some resilience to sparse RNA
measurements. Shared lineage terms and opposing marker evidence help distinguish
cells with similar effector programs, particularly cytotoxic T cells and NK
cells. No class-frequency prior is estimated from the supplied cell counts.

Validation used only the permitted commands. `python3 check.py` passed with
`W0` shape `(16, 33538)` and hidden width 64. `python3 run.py validate_model.py`
confirmed finite arrays, exact repeatability, and feature/class order
invariance within floating-point tolerance. All 16 manually constructed
illustrative profiles received their intended labels. Additional examples
retained the expected labels for NK cells with abundant TRDC, Treg cells
without FOXP3, and unswitched memory B cells. The MAIT example became CD8_TEM
after removal of SLC4A10, illustrating incomplete robustness to marker dropout.
No weights were adjusted using these validation results.

These checks establish implementation consistency and basic biological
behavior, not accuracy or macro-F1 on real cells. RNA alone cannot fully
reproduce annotations that also used surface proteins. Naive versus
central-memory CD4 cells, intermediate B cells, and uncommon T/NK populations
remain likely sources of confusion. The expression scales are biological
heuristics, not estimates calibrated to the hidden donors.
