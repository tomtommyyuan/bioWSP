The final classifier is `weights.py`, restored exactly to the model from dev evaluation 9. Its reported dev macro-F1 is **0.8738**, with **0.9268 accuracy** on 6,000 cells. The source SHA-256 prefix is `7ae8d68ef5a8`. Evaluation 10 was slightly worse and was not retained.

`build(features, classes)` returns deterministic NumPy float32 arrays for the specified model. It looks up genes and class rows by name, reads no files, starts no processes, and uses no network or randomness. All coefficients, biases, thresholds and caps are handwritten constants. There was no optimizer, regression, gradient calculation, or fitting on synthetic inputs. Revisions were made manually using biological marker knowledge and the aggregate dev reports; no individual real expression profiles were inspected.

The model combines shared lineage scores with subtype-specific positive and negative markers:

| Populations | Main biological evidence |
| --- | --- |
| B cells | MS4A1, CD79A and CD79B establish B-cell identity. TCL1A, IGHD, IGHM and FCER2 support naive cells; CD27, TNFRSF13B, AIM2, COCH and switched immunoglobulins support memory cells. |
| Monocytes | LYZ, LST1, TYROBP, CTSS and AIF1 establish myeloid identity. S100A8/A9/A12, VCAN, CD14 and FCN1 favor classical monocytes; FCGR3A, MS4A7 and CDKN1C favor non-classical monocytes. |
| Dendritic cells | CD1C, CLEC10A, FCER1A and CD1E favor cDC2. LILRA4, CLEC4C, TCF4, IL3RA, JCHAIN and GZMB favor pDC. Competing lineage markers reduce false assignments. |
| NK cells | NKG7, GNLY, KLRD1, PRF1, FCER1G and TYROBP support NK identity, with penalties for T-cell receptor transcripts. FCGR3A, FGFBP2 and cytotoxic granules favor CD56dim; XCL1/2, GZMK and NCAM1 favor CD56bright. |
| Conventional T cells | CD3 genes and T-cell receptor transcripts establish T-cell identity. CD4 versus CD8A/B separates helper and cytotoxic lineages. CCR7, LEF1, TCF7, SELL and MAL support naive/resting programs; IL7R, AQP3 and S100A4 support CD4 memory; GZMK, CCL5, GZMA and other cytotoxic genes support effector programs. |
| Tregs | FOXP3, IL2RA, CTLA4, IKZF2, TIGIT and RTKN2 provide regulatory evidence. IL7R and cytotoxic-lineage penalties improve specificity. A separate requirement for core regulatory markers prevents generic resting-cell evidence from being sufficient. |
| MAIT and gamma-delta T cells | SLC4A10, KLRB1, ZBTB16, TRAV1-2 and IL18R1 support MAIT identity, together with an effector program. TRDC, TRGC1/2, TRDV2 and TRGV9 support gamma-delta identity. Additional CD3 evidence requirements limit NK confusion. |

The 63 hidden units have two interpretable roles. Fifty-two units cap individual marker contributions using `min(x, cap) = x - relu(x - cap)`. Most caps are 3; KLRB1 uses 5, and SLC4A10, TRDC and GZMK use 4. This limits domination by abundant transcripts while retaining higher expression ranges for selected discriminating markers. Eleven units impose soft penalties when a lineage or subtype marker program is weak. These requirements combine several genes, allowing individual markers to drop out.

The returned shapes are `W0=(16,33538)`, `b=(16,)`, `W1=(63,33538)`, `b1=(63,)`, and `W2=(16,63)`. The final check reported 468 nonzero entries in W0 and 93 in W1. `python3 check.py` passed after restoration and confirmed the same source hash as evaluation 9. Its synthetic predictions are a structural check, not an estimate of biological performance.

All ten permitted dev evaluations were used. Scores below are the evaluator's rounded reports.

| Evaluation | Macro-F1 | Accuracy | Source SHA-256 prefix |
| --- | ---: | ---: | --- |
| 1 | 0.7539 | 0.8755 | `55711696e1e0` |
| 2 | 0.8201 | 0.8952 | `1becdfe11371` |
| 3 | 0.8324 | 0.9108 | `025024a48155` |
| 4 | 0.8504 | 0.9225 | `595b99507432` |
| 5 | 0.8543 | 0.9233 | `57d08a4103f0` |
| 6 | 0.8676 | 0.9253 | `5ad9ff9af216` |
| 7 | 0.8695 | 0.9257 | `60560dada544` |
| 8 | 0.8648 | 0.9240 | `855a6ff7dc11` |
| **9, retained** | **0.8738** | **0.9268** | **`7ae8d68ef5a8`** |
| 10 | 0.8728 | 0.9267 | `b9c6310115e2` |

The largest early improvements came from correcting weak cDC2, MAIT and Treg scores and balancing CD4 versus CD8 naive cells. Later changes refined regulatory-marker requirements, MAIT effector evidence and gamma-delta versus NK/CD8 discrimination. Evaluation 8 tested additional resting/effector-memory markers and stronger IL7R penalties; that combination reduced performance and was reverted before evaluation 9. Evaluation 10 tested stronger dendritic and gamma-delta markers, greater IKZF2 support, and a lower NK-bright bias; the overall result did not improve on evaluation 9.

The retained model's per-class results are:

| Class | Recall | Precision | F1 |
| --- | ---: | ---: | ---: |
| B_naive | 0.981 | 0.971 | 0.976 |
| B_memory | 0.945 | 0.966 | 0.955 |
| CD14_monocyte | 0.991 | 0.982 | 0.987 |
| CD16_monocyte | 0.930 | 0.957 | 0.943 |
| NK_CD56dim | 0.955 | 0.986 | 0.971 |
| NK_CD56bright | 0.839 | 0.810 | 0.825 |
| cDC2 | 0.872 | 0.941 | 0.905 |
| pDC | 1.000 | 1.000 | 1.000 |
| CD4_naive_T | 0.864 | 0.850 | 0.857 |
| CD4_TCM | 0.778 | 0.786 | 0.782 |
| CD4_TEM | 0.649 | 0.587 | 0.616 |
| Treg | 0.636 | 0.700 | 0.667 |
| CD8_naive_T | 0.943 | 0.969 | 0.956 |
| CD8_TEM | 0.901 | 0.925 | 0.913 |
| MAIT | 0.859 | 0.675 | 0.756 |
| gamma_delta_T | 0.871 | 0.877 | 0.874 |

The complete retained evaluation, including the confusion matrix, is in [dev09.txt](dev09.txt). Snapshots of evaluations 3 through 10 are retained as `weights_devNN.py`; the submission entry point is `weights.py`.

I expect the shared lineage programs, redundant markers and limited contribution of abundant transcripts to transfer better across donors than dependence on a single marker. However, the hidden test set was not evaluated. Dev selection can overstate performance on new donors, and the RNA-only model cannot fully reproduce labels defined jointly by RNA and surface proteins. CD4 memory distinctions remain the main weakness: 40 true TCM cells were assigned TEM and 39 true TEM cells were assigned TCM. Rare-class estimates are also uncertain: the dev set contains only 22 Tregs and 39 pDCs, so perfect dev pDC performance does not establish perfect generalization.
