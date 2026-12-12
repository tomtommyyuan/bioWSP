# Hand-written pancreatic cell classifier

`weights.py` defines `build(features, classes)` and returns the five NumPy arrays
for the specified model. It uses 184 named genes and 57 hidden units:

- `W0`: (8, 20125)
- `b`: (8,)
- `W1`: (57, 20125)
- `b1`: (57,)
- `W2`: (8, 57)

Every coefficient, threshold, and cap is a hand-written constant. The function
is deterministic, uses no training data, and performs no file access, network
access, or process execution. Gene and class positions are resolved from the
provided names. No class-frequency priors are applied.

## Biological basis

| Class | Main evidence |
| --- | --- |
| alpha | GCG, supported by ARX, MAFB, IRX2, TTR, and GC |
| beta | INS and IAPP, supported by G6PC2, PCSK1, ERO1B, PDX1, and NKX6-1 |
| delta | SST, supported by HHEX, GHSR, LEPR, and RBP4 |
| gamma | PPY and PYY, with modest support from CARTPT and ETV1 |
| acinar | Multiple digestive enzymes, including PRSS1/2, CPA1/2, CPB1, CTRB1/2, CELA3A/B, and PNLIP; support from RBPJL, BHLHA15, GP2, and SYCN |
| ductal | KRT19, KRT7, CFTR, SPP1, ANXA4, MUC1, SOX9, and ductal transport/junction genes |
| endothelial | VWF, PECAM1, CDH5, CLDN5, PLVAP, KDR, and other vascular endothelial markers |
| stellate | Matrix markers DCN, LUM, and collagens, together with quiescent-state markers RBP1, CFD, and C7 and modest contractile-state support |

The endocrine classes also share a bounded secretory/neuroendocrine score from
chromogranins, secretogranins, transcription factors, and vesicle machinery.
Because this score is shared, it separates endocrine from other lineages
without directly deciding the endocrine subtype.

## Fixed nonlinear rules

Hormones and twelve digestive enzymes contribute through
`gain * (relu(x - floor) - relu(x - ceiling))`. Low expression contributes
nothing, and very high expression has a bounded contribution. This is intended
to reduce sensitivity to ambient RNA and prevent one abundant transcript from
dominating a broader, conflicting lineage signature. INS has the highest
hormone floor because of insulin's abundance; SST and PPY have lower floors
to retain sensitivity to the rarer endocrine populations.

Secondary endocrine marker panels are capped because their genes are less
specific than the primary hormones. A small penalty applies to all endocrine
scores when the shared neuroendocrine program is weak. Several prominent
ductal, endothelial, and stellate markers are individually capped, while
additional markers supply distributed evidence that can survive dropout.
Generic epithelial and mesenchymal markers such as KRT8, KRT18, EPCAM, and VIM
are omitted to avoid relying on expression shared across competing classes.

These choices should work when established lineage programs dominate the
profiles. Covering both activated and quiescent stellate states and using
multiple endothelial markers is particularly relevant to macro-F1, which
weights the smaller populations equally.

## Validation and limits

- `python3 check.py` passed the supplied sandbox, shape, value, and synthetic
  execution checks.
- `python3 run.py smoke_test.py` passed deterministic rebuild and feature/class
  reordering checks. All 23 invented-profile checks selected their intended
  class: nine signatures with and without ambient RNA, plus five nonendocrine
  signatures with a prominent marker removed and elevated INS. The signatures
  include both stellate states.
- No weights were fitted to these examples or changed following the checks.

The checks establish implementation validity and selected qualitative
behaviors, not predictive performance on real cells. No hidden-test score,
macro-F1, accuracy, precision, recall, or confusion matrix is available.
Severe dropout, mixed-lineage cells, and donor-specific expression remain
possible sources of error. The returned logits are decision scores, not
calibrated probabilities.
