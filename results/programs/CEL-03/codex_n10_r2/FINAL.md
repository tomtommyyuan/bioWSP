# Final hand-written immune-cell classifier

The final model is in `weights.py`. Development evaluation 10 was the best observed candidate: **macro-F1 0.9201**, **accuracy 0.9700** (5,821 of 6,001 cells correct). Its SHA-256 prefix, as reported by the checker and evaluator, is `3089cff0b4e4`. The hidden test set was not evaluated.

`build(features, classes)` returns deterministic NumPy float32 arrays for the specified model. `W0` has shape `(7, 33538)`, `b` has shape `(7,)`, and the hidden layer has **61 units**, with `W1`, `b1`, and `W2` shaped `(61, 33538)`, `(61,)`, and `(7, 61)`. Genes and classes are located by name. The function performs no file access, network access, or process creation. All coefficients and thresholds are explicit hand-set constants; there is no training, optimizer, regression, or estimation of expression statistics. Aggregate dev reports guided manual revisions and candidate selection.

The scores combine the following biological evidence:

- **B cells:** MS4A1, CD79A/B, CD19, CD22, BANK1 and supporting B-lineage genes, opposed by T-cell, myeloid and cytotoxic markers.
- **CD14 monocytes:** LYZ, LST1, S100A8/A9/A12, CD14, FCN1 and VCAN, with penalties for T-cell receptor expression.
- **NK cells:** NKG7, GNLY, KLRD1, PRF1, GZMB, KLRF1, FCGR3A, FCER1G and TYROBP, with penalties for CD3, TRAC and CD8B.
- **T cells:** all four T-cell classes share CD3D/E/G, TRAC, TRBC1/2 and CD2 support and opposing B/myeloid evidence. CD4 and CD8A/B then help separate the branches.
- **Naive versus memory CD4 T cells:** CCR7, LEF1, TCF7, SELL, MAL and supporting resting-cell genes favor naive cells; S100A4/A6, IL7R, AQP3, GPR183, ANXA1, KLRB1 and RORA favor memory cells.
- **CD8 naive T cells:** CD8A/B dominate, with additional naive-program support. Cytotoxic expression is allowed because a CD45RA-positive protein definition can also include effector cells that re-express CD45RA.
- **Tregs:** FOXP3, IL2RA, CTLA4, IKZF2, RTKN2, TIGIT and supporting regulatory markers, together with lower IL7R expression. A modest naive program accommodates resting Tregs.

The hidden layer implements explicit scoring rules. Fifty-eight units cap individual marker contributions using `x - relu(x - cap)`. The cap is 3 for most markers and 5 for S100A4/A6, whose abundance helps distinguish naive and memory cells. One unit penalizes Treg predictions without regulatory-marker evidence. Two units softly penalize disagreement between an IL2RA/CTLA4/TIGIT program and a FOXP3/RTKN2/IKZF2 program, allowing a one-unit tolerance for dropout. Receptor-only evidence receives the stronger penalty because activated conventional T cells can express those receptors.

Redundant lineage markers should make these rules more robust to transcript dropout than any single-marker rule. Capping limits the influence of unusually abundant transcripts. The main remaining uncertainty is the imperfect relationship between RNA and the protein-defined labels, particularly CD45RA/RO state and rare Tregs.

All **10 of 10** permitted development scoring calls were used:

| Evaluation | Macro-F1 | Accuracy |
| --- | ---: | ---: |
| 1 | 0.8291 | 0.9637 |
| 2 | 0.9093 | 0.9657 |
| 3 | 0.9094 | 0.9667 |
| 4 | 0.9136 | 0.9665 |
| 5 | 0.9097 | 0.9680 |
| 6 | 0.9182 | 0.9698 |
| 7 | 0.9109 | 0.9690 |
| 8 | 0.9110 | 0.9682 |
| 9 | 0.9129 | 0.9693 |
| **10 (final)** | **0.9201** | **0.9700** |

Final per-class development results:

| Class | Recall | Precision | F1 |
| --- | ---: | ---: | ---: |
| B_cell | 0.986 | 1.000 | 0.993 |
| CD14_monocyte | 1.000 | 0.991 | 0.995 |
| NK_cell | 0.974 | 0.996 | 0.985 |
| CD4_memory_T | 0.913 | 0.929 | 0.921 |
| CD8_naive_T | 0.951 | 0.969 | 0.960 |
| CD4_naive_T | 0.916 | 0.833 | 0.872 |
| Treg | 0.690 | 0.741 | 0.714 |

[DEV_RESULTS.md](DEV_RESULTS.md) records every evaluation's per-class metrics, confusion matrix, source hash prefix and rationale for the change. Final Treg recall is 20 of 29 cells, so that estimate is particularly sensitive to individual cells. These are development results after model selection, not an independent estimate of hidden-test performance.

Validation passed:

- `python3 check.py`: valid shapes and finite values; 184 nonzero entries in `W0`; 61 hidden units and 76 nonzero entries in `W1`; successful synthetic inference.
- `python3 run.py validate_model.py`: seven fixed illustrative marker profiles classified as intended, identical arrays on repeated construction, and equivalent predictions after reversing feature and class order. These examples were not used to fit any weights and are not performance estimates.
