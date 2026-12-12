# Final hand-written compartment classifier

`weights.py` defines `build(features, classes)` and returns NumPy arrays for the specified model. The final model has 15 ReLU units, 119 nonzero entries in W0, and 27 nonzero entries in W1. The evaluated file's SHA-256 prefix is `52bcad106300`.

All coefficients, marker panels, and thresholds were written manually. There was no training, regression, optimizer, or fitting to synthetic inputs. The only real-data feedback was the aggregate output of the ten permitted dev evaluations. `build()` is deterministic and does not read files, use the network, or start processes.

## Biological rationale

- **Invasive cancer:** a shared epithelial panel includes EPCAM, keratins, claudins, MUC1, TACSTD2, CDH1, and DSP. Luminal and basal panels support both major breast-cancer phenotypes, and MAL2/FXYD3/S100A14/KRTCAP3/TSPAN1 provide additional epithelial evidence. Thirteen hidden units replace each core epithelial gene's contribution with `max(x[g] - 1, 0)`, discounting weak expression. Two more units add support when a luminal or basal panel mean exceeds 1.5.
- **Stroma:** collagen and extracellular-matrix genes are combined with resident fibroblast markers such as DCN, LUM, DPT, FBLN1, and complement genes, plus a smaller activated-fibroblast component. This covers multiple stromal states and reduces dependence on collagen alone. Epithelial evidence subtracts from the stromal logit.
- **Lymphocytes:** pan-leukocyte markers are combined with T-cell, B-cell, and plasma-cell panels. Immunoglobulins receive only a small weight. A myeloid panel subtracts evidence because macrophages also express some broad leukocyte markers. Epithelial evidence also subtracts from this logit, reflecting the invasive-cancer label for cancer mixed with lymphocytes.

Panel scores are means over available named genes. A small cancer intercept represents the predominant compartment and resolves profiles without informative marker expression. The model uses relative lineage evidence across genes rather than a single marker. This should help with mixed spots and patient differences, but expression cannot fully reproduce morphological annotation boundaries.

## Final dev result

The final model was evaluation 10, with the highest observed dev macro-F1: **0.6270**. Accuracy was **0.7716** on 1,020 spots.

| Class | Recall | Precision | F1 |
| --- | ---: | ---: | ---: |
| invasive_cancer | 0.826 | 0.893 | 0.858 |
| stroma | 0.627 | 0.484 | 0.546 |
| lymphocytes | 0.507 | 0.449 | 0.476 |

Confusion matrix, rows true and columns predicted, in the specified class order:

| True / predicted | invasive_cancer | stroma | lymphocytes |
| --- | ---: | ---: | ---: |
| invasive_cancer | 646 | 100 | 36 |
| stroma | 56 | 106 | 7 |
| lymphocytes | 21 | 13 | 35 |

## All dev evaluations

Each change was a manually specified biological rule or weighting choice. No per-spot predictions, expression profiles, or hidden-test data were inspected.

| Call | SHA-256 prefix | Change | Macro-F1 | Accuracy |
| --- | --- | --- | ---: | ---: |
| 1 | a1f9312a1dbe | Initial epithelial, fibroblast, and lymphoid panels; subtype hinges | 0.5086 | 0.7716 |
| 2 | 8be1346b46a2 | More stromal evidence; emphasize specific T/B markers | 0.5950 | 0.7794 |
| 3 | dd9258c18774 | Discount weak epithelial signals; revise luminal and immune panels | 0.5732 | 0.7010 |
| 4 | 6f689d0fb1d4 | Require stronger relative lymphoid evidence | 0.6173 | 0.7490 |
| 5 | 6846654e1d9c | Stronger subtype evidence, smaller stromal weight, narrower immune panels | 0.5955 | 0.7676 |
| 6 | a670cef44ba0 | Return to call 4; add a strong epithelial-program hinge | 0.6173 | 0.7490 |
| 7 | 85ca1031a089 | Remove that hinge; emphasize resident fibroblast identity | 0.6186 | 0.7608 |
| 8 | d8cb2ca4cdc6 | Add epithelial support genes and subtract myeloid evidence | 0.6225 | 0.7804 |
| 9 | a5819c9365cf | Emphasize B-cell over T-cell evidence | 0.6221 | 0.7804 |
| 10 | 52bcad106300 | Restore call 8 immune balance; blend matrix, resident, and activated stroma | **0.6270** | 0.7716 |

Full per-class results below use **recall / precision / F1**. Confusion matrices are represented as three rows in class order.

| Call | invasive_cancer | stroma | lymphocytes | Confusion matrix rows |
| --- | --- | --- | --- | --- |
| 1 | .932 / .812 / .868 | .166 / .824 / .276 | .435 / .341 / .382 | [729,5,48]; [131,28,10]; [38,1,30] |
| 2 | .870 / .861 / .865 | .527 / .543 / .535 | .377 / .394 / .385 | [680,67,35]; [75,89,5]; [35,8,26] |
| 3 | .724 / .945 / .820 | .544 / .548 / .546 | .826 / .225 / .354 | [566,72,144]; [25,92,52]; [8,4,57] |
| 4 | .772 / .922 / .841 | .716 / .467 / .565 | .565 / .368 / .446 | [604,123,55]; [36,121,12]; [15,15,39] |
| 5 | .848 / .867 / .857 | .521 / .533 / .527 | .464 / .356 / .403 | [663,69,50]; [73,88,8]; [29,8,32] |
| 6 | .772 / .922 / .841 | .716 / .467 / .565 | .565 / .368 / .446 | [604,123,55]; [36,121,12]; [15,15,39] |
| 7 | .809 / .897 / .851 | .580 / .544 / .562 | .652 / .336 / .443 | [633,76,73]; [55,98,16]; [18,6,45] |
| 8 | .850 / .884 / .867 | .562 / .534 / .548 | .522 / .400 / .453 | [665,73,44]; [64,95,10]; [23,10,36] |
| 9 | .852 / .881 / .866 | .568 / .522 / .544 | .493 / .425 / .456 | [666,77,39]; [66,96,7]; [24,11,34] |
| 10 | .826 / .893 / .858 | .627 / .484 / .546 | .507 / .449 / .476 | [646,100,36]; [56,106,7]; [21,13,35] |

## Validation and limitations

`python3 check.py` passed for the final model. `python3 run.py validate_model.py` also passed: all six invented profiles (luminal cancer, basal cancer, fibroblast-rich stroma, T-cell aggregates, B-cell aggregates, and cancer mixed with stroma) received their expected classes. Determinism, finite logits, input preservation, and invariance to feature/class order passed as well. These profiles are sanity checks, not training examples.

The dev set contains only one patient and was used to compare manual designs. Its scores are therefore model-selection results, not an unbiased estimate of hidden-test performance. Stromal and lymphocyte predictions remain imperfect, and clinical subtype, spatial information, and histology are unavailable.
