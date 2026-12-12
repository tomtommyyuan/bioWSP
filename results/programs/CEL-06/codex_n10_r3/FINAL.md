# Final pancreatic cell classifier

The final model is `weights.py`, candidate 7, with SHA-256 prefix
`272c8ab0d435`. Its dev macro-F1 is **0.970713** and accuracy is
**0.975725** (1,648 correct of 1,689 cells). The evaluator prints these as
0.9707 and 0.9757. All 10 permitted dev evaluations were used; the hidden
test set was not evaluated.

## Model and biological rationale

`build(features, classes)` returns deterministic NumPy arrays for
`W0 @ x + b + W2 @ relu(W1 @ x + b1)`. The final model has 64 hidden units,
each computing expression above a manually specified threshold for one
marker. W0 has 161 nonzero entries. Features and classes are addressed by
name, so array order follows the supplied lists.

All coefficients, thresholds, and biases are hand-written constants.
There is no training, regression, optimization, randomness, file access,
network access, or process execution in `build()`. Only the supplied gene
and class names and aggregate dev reports were inspected. The dev reports
guided manual comparisons of biologically motivated revisions.

The main evidence is:

- **Alpha:** GCG, supported by ARX, IRX2, TTR, MAFB, PCSK2, and CRYBA2.
- **Beta:** INS, IAPP, and G6PC2, with beta differentiation markers such as
  MAFA, PDX1, NKX6-1, and SLC30A8.
- **Delta:** SST, supported by HHEX and additional delta-associated genes.
- **Gamma:** PPY and PYY, with weak CARTPT and ETV1 support.
- **Acinar:** a redundant digestive-enzyme panel including PRSS1/2,
  CPA1/2, CPB1, CTRB1/2, CELA family genes, PNLIP, and AMY2A; additional
  support comes from CEL, CTRC, REG genes, RBPJL, PTF1A, SYCN, and TFF2.
- **Ductal:** KRT19, KRT7, CFTR, SPP1, SOX9, claudins, and other epithelial
  markers.
- **Endothelial:** PECAM1, VWF, PLVAP, CDH5, CLDN5, vascular receptors,
  GNG11, and additional vascular identity markers.
- **Stellate:** collagens, DCN, LUM, and other matrix genes, together with
  PDGFRB, RGS5, RBP1, and CYGB to cover different stellate states.

Hormones and the main digestive enzymes contribute only above an
expression threshold of 3. This reduces sensitivity to low ambient RNA.
Shared endocrine markers, including CHGA, CHGB, SCG3, SCG5, and NEUROD1,
support endocrine identity. Lineage-specific gains compensate for the
different abundance and redundancy of marker panels. Modest negative
weights for conflicting differentiation programs further discourage
assignments driven by extracellular secreted transcripts.

These signatures should generalize because they describe established
cell identities and use multiple markers to tolerate single-cell
dropout. Acinar–ductal overlap remains the largest source of dev errors.
The dev set was used for model selection, so its score is not an
independent estimate of hidden-test performance.

## Dev evaluation history

Scores below are exactly the evaluator's displayed precision. Revisions
are relative to the preceding candidate unless otherwise specified.

| Evaluation | SHA-256 prefix | Manual revision | Macro-F1 | Accuracy |
|---|---|---|---:|---:|
| 1 | eeac2c5ab5fb | Initial marker panels and expression thresholds | 0.9465 | 0.9568 |
| 2 | 4a30406eb310 | Strengthen structural lineages; reduce acinar gain | 0.9611 | 0.9692 |
| 3 | 57718089325f | Stronger shared endocrine evidence and structural panels | 0.9681 | 0.9745 |
| 4 | 4a03e9358b1c | Raise main enzyme threshold from 2 to 3 and increase slope | 0.9667 | 0.9739 |
| 5 | 451ae0523555 | Expand acinar panel; assign TFF2 support to acinar | 0.9689 | 0.9751 |
| 6 | e2e1e94cc841 | Add vascular markers; adjust SST and PPY weights | 0.9694 | 0.9751 |
| **7** | **272c8ab0d435** | **Add penalties for conflicting lineage markers; selected final** | **0.9707** | **0.9757** |
| 8 | 2c09ccd6a0e2 | Higher GCG/INS/SST thresholds and stronger subtype support | 0.9693 | 0.9745 |
| 9 | 6096076be1a1 | Revise ductal marker specificity on candidate 8 | 0.9681 | 0.9734 |
| 10 | 12ae139d8855 | Candidate 7 with main enzyme threshold 2.5 and slope 0.65 | 0.9707 | 0.9751 |

Candidates 7 and 10 tie after rounding. Calculating macro-F1 directly
from their reported integer confusion matrices gives 0.9707128315 for
candidate 7 and 0.9706552561 for candidate 10, so candidate 7 was restored.

## Final per-class dev results

| Class | Recall | Precision | F1 |
|---|---:|---:|---:|
| alpha | 0.994 | 0.983 | 0.988 |
| beta | 0.986 | 0.990 | 0.988 |
| delta | 1.000 | 0.945 | 0.972 |
| gamma | 0.980 | 1.000 | 0.990 |
| acinar | 0.953 | 0.943 | 0.948 |
| ductal | 0.930 | 0.966 | 0.948 |
| endothelial | 0.940 | 0.979 | 0.959 |
| stellate | 0.967 | 0.978 | 0.972 |

Confusion matrix: rows are true labels, columns are predictions.

| True / predicted | alpha | beta | delta | gamma | acinar | ductal | endothelial | stellate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| alpha | 462 | 1 | 0 | 0 | 2 | 0 | 0 | 0 |
| beta | 4 | 498 | 3 | 0 | 0 | 0 | 0 | 0 |
| delta | 0 | 0 | 120 | 0 | 0 | 0 | 0 | 0 |
| gamma | 1 | 0 | 0 | 50 | 0 | 0 | 0 | 0 |
| acinar | 0 | 0 | 0 | 0 | 183 | 7 | 1 | 1 |
| ductal | 1 | 2 | 3 | 0 | 9 | 200 | 0 | 0 |
| endothelial | 0 | 2 | 0 | 0 | 0 | 0 | 47 | 1 |
| stellate | 2 | 0 | 1 | 0 | 0 | 0 | 0 | 88 |

## Validation

`python3 check.py` passed on the restored final candidate, confirming
the permitted array shapes, finite values, and synthetic-input execution:
W0 (8, 20125), b (8,), W1 (64, 20125), b1 (64,), and W2 (8, 64).
The final source hash matches the source evaluated in dev call 7.
