The final model is `weights.py`, selected from evaluation 10: **macro-F1 0.8653,
accuracy 0.9227** on the 6,000 development cells. This was the highest macro-F1
among all ten permitted evaluations. The final source has the evaluator-reported
SHA-256 prefix `cfac25980cbf`; no model changes were made after that evaluation.

`build(features, classes)` returns deterministic NumPy float32 arrays for
`W0 @ x + b + W2 @ relu(W1 @ x + b1)`. The final model has 427 nonzero entries
in W0 and 14 hidden units with 35 nonzero entries in W1. The remaining input
weights are zero. Gene and class names determine placement of the hand-written
constants, so the implementation respects the supplied ordering. It performs
no file access, networking, process creation, random sampling, training, or
fitting inside `build()`.

The linear scores combine shared lineage evidence with subtype markers and
penalties for competing identities:

| Populations | Main biological evidence |
| --- | --- |
| Naive and memory B cells | MS4A1, CD79A/B, CD19 and BANK1 establish B identity. TCL1A, IGHD and FCER2 favor naive cells; CD27, TNFRSF13B, AIM2, FCRL genes and switched immunoglobulins favor memory. |
| CD14 and CD16 monocytes | LYZ, LST1, TYROBP and FCER1G establish myeloid identity. CD14, S100A8/A9/A12, FCN1 and VCAN favor classical cells; FCGR3A, MS4A7 and LILRA1 favor non-classical cells. |
| CD56-dim and CD56-bright NK cells | NKG7, GNLY and KLRD1 support NK identity. FCGR3A, FGFBP2 and cytotoxic granules favor dim cells; XCL1/2, NCAM1, GZMK and TCF7 support bright cells. |
| cDC2 and pDC | CD1C, FCER1A, CLEC10A and CD1E support cDC2 alongside shared myeloid expression. LILRA4, CLEC4C, TCF4, IL3RA and JCHAIN support pDC. |
| Naive CD4 and CD8 T cells | CD3 and TCR transcripts support T identity. CCR7, LEF1, TCF7, MAL and SELL support a naive program. CD4 and CD8A/B distinguish the two lineages. |
| CD4 central and effector memory; CD8 effector memory | IL7R, AQP3, S100A4 and CCR7 support central memory; GZMK, GZMA, CCL5 and ANXA1 support effector memory. CD8A/B and cytotoxic markers strengthen CD8 effector identity. |
| Treg | FOXP3, IL2RA, RTKN2, CTLA4, IKZF2 and additional regulatory markers support the regulatory program; gamma-delta receptor expression is penalized. |
| MAIT | SLC4A10, TRAV1-2, KLRB1, ZBTB16 and IL18RAP support MAIT identity, with penalties for mature NK and gamma-delta programs. |
| Gamma-delta T cells | TRDC, TRGC1/2 and gamma/delta variable genes support identity; alpha-beta receptor expression reduces the score. |

The hidden layer implements explicit marker rules. It penalizes insufficient
T-cell receptor, MAIT-specific, gamma-delta-specific, or regulatory support;
penalizes mature NK markers in the bright-NK score; and rewards strong KLRB1
expression in the MAIT score. Paired-marker rules use
`min(a, b) = a - relu(a - b)` to reward coexpression in MAIT and gamma-delta
cells. Superseded rules are removed and identical hinges merged deterministically.

These rules should work because broad immune lineages have well-established
transcriptional programs, while several complementary markers provide some
robustness to single-cell dropout. Shared lineage programs keep subtype scoring
anchored to cell identity. Marker-support requirements and coexpression help
when cytotoxic or activation genes are shared across populations.

Every coefficient and threshold was manually specified. Revisions used only
the permitted aggregate development reports and biological interpretation;
there were no optimizers, regressions, gradient updates, fitted parameters,
synthetic-data fitting, or access to real expression profiles. Auxiliary scripts
only inspected supplied names or exported local source text for snapshots.

All development evaluations:

| Evaluation | Macro-F1 | Accuracy |
| --- | ---: | ---: |
| 1 | 0.7091 | 0.8663 |
| 2 | 0.8139 | 0.9023 |
| 3 | 0.8360 | 0.9155 |
| 4 | 0.8491 | 0.9138 |
| 5 | 0.8527 | 0.9115 |
| 6 | 0.8550 | 0.9175 |
| 7 | 0.8507 | 0.9148 |
| 8 | 0.8599 | 0.9215 |
| 9 | 0.8555 | 0.9143 |
| **10, final** | **0.8653** | **0.9227** |

Final per-class results, as rounded by the evaluator:

| Class | Recall | Precision | F1 |
| --- | ---: | ---: | ---: |
| B_naive | 0.977 | 0.965 | 0.971 |
| B_memory | 0.934 | 0.962 | 0.948 |
| CD14_monocyte | 0.990 | 0.986 | 0.988 |
| CD16_monocyte | 0.934 | 0.957 | 0.945 |
| NK_CD56dim | 0.958 | 0.983 | 0.970 |
| NK_CD56bright | 0.857 | 0.814 | 0.835 |
| cDC2 | 0.936 | 0.911 | 0.923 |
| pDC | 1.000 | 1.000 | 1.000 |
| CD4_naive_T | 0.846 | 0.864 | 0.854 |
| CD4_TCM | 0.767 | 0.772 | 0.770 |
| CD4_TEM | 0.669 | 0.529 | 0.591 |
| Treg | 0.591 | 0.619 | 0.605 |
| CD8_naive_T | 0.963 | 0.944 | 0.953 |
| CD8_TEM | 0.876 | 0.918 | 0.897 |
| MAIT | 0.778 | 0.700 | 0.737 |
| gamma_delta_T | 0.834 | 0.883 | 0.858 |

`python3 check.py` passed for the final model, including its array shapes,
values and synthetic-input execution. The final confusion matrix is preserved
in [final_confusion.tsv](final_confusion.tsv). The revision notes and earlier
per-class F1 scores are in [dev_history.md](dev_history.md).

The remaining errors concentrate in related T-cell states. In particular,
48 CD4 TCM cells were called CD4 TEM and 41 CD4 TEM cells were called CD4 TCM;
22 MAIT cells were called CD4 TEM. RNA dropout and overlapping memory programs
limit separation of labels originally assigned using both RNA and proteins.
Rare-class estimates are also uncertain: the development set has only 22 Treg,
39 pDC and 56 bright NK cells. Development performance informed manual selection
over ten evaluations and is not an independent estimate of hidden-test
performance. No hidden-test score was observed.
