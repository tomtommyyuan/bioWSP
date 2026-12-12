The final model is `weights.py`, implementing `build(features, classes)` with deterministic NumPy arrays. The selected model is evaluation 10, the highest macro-F1 among the ten permitted development evaluations: **macro-F1 0.8728; accuracy 0.9302 (5,581/6,000 cells)**. Its SHA-256 prefix reported by the checker and evaluator is `fee747d1f6b7`. Hidden-test performance was not measured.

The model uses the specified equation, `W0 @ x + b + W2 @ relu(W1 @ x + b1)`, with 16 outputs and 53 hidden units. There are 514 nonzero entries in `W0` and 68 in `W1`. All numerical coefficients are handwritten constants or sums of those constants. The function does not read files, start processes, use the network, or sample randomness.

Shared marker scores establish B, myeloid, NK, and T lineages. Subtype scores then add positive markers and counter-evidence:

| Population distinction | Main biological evidence |
| --- | --- |
| Naive versus memory B | MS4A1/CD79 establish B identity; TCL1A, IGHD and FCER2 support naive cells; CD27, TNFRSF13B, AIM2, FCRL2 and switched immunoglobulins support memory. |
| Classical versus non-classical monocytes | LYZ, LST1 and myeloid genes establish lineage; CD14, FCN1, VCAN and S100A genes favor classical cells; FCGR3A, MS4A7, CDKN1C and TCF7L2 favor non-classical cells. |
| cDC2 and pDC | CD1C, FCER1A, CLEC10A and CD1E support cDC2; LILRA4, CLEC4C, IL3RA, TCF4, JCHAIN and other pDC markers support pDC. |
| NK subtypes | NKG7, GNLY and KLR genes support NK identity; FCGR3A, FGFBP2 and mature cytotoxic markers favor CD56-dim cells; XCL genes, GZMK, NCAM1, KIT and TCF7 support CD56-bright cells. |
| CD4/CD8 and naive/memory T states | CD3 and TCR genes establish T identity; CD4 versus CD8A/CD8B separates coreceptor programs. CCR7, LEF1, TCF7, MAL and related markers support naive cells; IL7R, S100A4, ANXA1, GZMK, CCL5 and other memory/effector markers distinguish memory states. |
| Treg | FOXP3, IL2RA, CTLA4, IKZF2 and RTKN2 support regulatory identity, with additional supporting markers and negative IL7R evidence. |
| MAIT | SLC4A10, TRAV1-2, ZBTB16, KLRB1, IL18R1/IL18RAP and NCR3 support MAIT identity; CD4, naive-state, NK-lineage and gamma/delta transcripts provide counter-evidence. |
| Gamma-delta T | TRDC, TRGC1/TRGC2 and variable gamma/delta TCR genes support identity, together with T-lineage evidence and penalties for incompatible NK or conventional CD8 programs. |

Forty-eight hidden units cap selected linear marker contributions using `x - relu(x - cap)`. This limits domination by abundant transcripts and ambient RNA. Three units penalize missing subtype evidence for MAIT, Treg and gamma-delta T cells. Two further units reward stronger CTLA4 expression for Tregs and penalize NK-like expression in gamma-delta calls. The multiple-marker design provides redundancy when individual transcripts are not detected.

Only the supplied feature/class names and aggregate development reports were inspected. Revisions were made manually from biological marker knowledge and the reported confusions; no optimizer, gradient updates, regression, synthetic-data fitting, or automated parameter search was used.

| Evaluation | Macro-F1 | Accuracy |
| --- | ---: | ---: |
| 1 | 0.7118 | 0.8523 |
| 2 | 0.7768 | 0.8808 |
| 3 | 0.8372 | 0.9153 |
| 4 | 0.8628 | 0.9250 |
| 5 | 0.8662 | 0.9280 |
| 6 | 0.8606 | 0.9243 |
| 7 | 0.8680 | 0.9270 |
| 8 | 0.8656 | 0.9282 |
| 9 | 0.8678 | 0.9278 |
| **10 (selected)** | **0.8728** | **0.9302** |

The final per-class development results are:

| Class | Recall | Precision | F1 |
| --- | ---: | ---: | ---: |
| B_naive | 0.981 | 0.965 | 0.973 |
| B_memory | 0.934 | 0.969 | 0.951 |
| CD14_monocyte | 0.993 | 0.983 | 0.988 |
| CD16_monocyte | 0.927 | 0.964 | 0.945 |
| NK_CD56dim | 0.963 | 0.986 | 0.974 |
| NK_CD56bright | 0.857 | 0.857 | 0.857 |
| cDC2 | 0.890 | 0.960 | 0.924 |
| pDC | 1.000 | 1.000 | 1.000 |
| CD4_naive_T | 0.857 | 0.894 | 0.875 |
| CD4_TCM | 0.796 | 0.793 | 0.794 |
| CD4_TEM | 0.623 | 0.603 | 0.612 |
| Treg | 0.636 | 0.519 | 0.571 |
| CD8_naive_T | 0.973 | 0.938 | 0.955 |
| CD8_TEM | 0.909 | 0.929 | 0.918 |
| MAIT | 0.818 | 0.750 | 0.783 |
| gamma_delta_T | 0.883 | 0.804 | 0.842 |

[dev_results.md](dev_results.md) contains all ten complete evaluator outputs, including every confusion matrix.

`python3 check.py` passed for the final model, including its shapes, finite values and synthetic-input execution. `python3 run.py validate_model.py` also passed: all 165 marker names referenced by the source exist in the feature list, repeated builds are identical, and reversing both gene and class orders preserves the corresponding weights exactly.

The main remaining weaknesses are Treg identification and the CD4 central-memory versus effector-memory distinction. The authors used protein as well as RNA to define these populations, so some label distinctions may be weak in gene-level RNA measurements. Development estimates for rare classes are uncertain, especially Treg (22 cells), pDC (39) and CD56-bright NK (56). Selecting among manual revisions can also favor the development donors; these scores do not establish performance on the unseen test donors.

