The final classifier is `weights.py`, exposing `build(features, classes)`.
Its SHA-256 prefix is `9eeac34fd021`. It returns NumPy arrays for the requested
model, with 64 ReLU units and a zero-valued linear skip matrix. All coefficients
are handwritten constants. The build function is deterministic and does not
read files, access a network, start processes, train, or fit parameters.

Each pair of hidden units implements a bounded marker ramp:
`(relu(x-low) - relu(x-high)) / (high-low)`. Class scores combine weighted
penalties for missing expected markers and expressing conflicting markers.
Marker and class indices are resolved from the supplied names.

The main rules use CD3, CD4, CD8, and CD45RA for T-cell subsets; CD19, CD20,
CD34, and CD38 for B-cell maturation; CD34, CD38, CD90, CD45RA, and CD123
for progenitors; CD123 and CD4 for plasmacytoid dendritic cells; and CD33,
CD4, CD45, and CD11b for myeloid populations. Plasma cells require very high
CD38 and positive CD19 evidence. NK cells use the absence of T-, B-, and
progenitor-lineage markers together with CD45 and CD45RA.

Erythroblasts and megakaryocytes share low CD45 and exclusion of other
lineages. A bounded sum of the 13 input signals distinguishes these two
classes. This is a pragmatic signal-intensity heuristic, not a claim that
total signal is a specific biological marker. CD123 orientation for CMP
versus MEP was manually reversed after the first development confusion matrix;
the resulting rules follow the supplied benchmark labels and should not be
read as a universal textbook gating scheme.

These rules should work because population annotations depend strongly on
surface-marker combinations. Saturating evidence limits the effect of extreme
values and permits different thresholds for marker detection, exclusion, and
maturation. The observed T-cell, mature-B, progenitor, and CD11b-high monocyte
results support that approach. GMP, immature-B, and megakaryocyte separation
remains less reliable.

Exactly ten development evaluations were used, each on 16,350 cells. Only the
reported metrics and confusion matrices were available; no individual cells,
hidden test data, or numerical optimization were used. Development feedback
guided manual changes, so these are development-selection results, not an
independent estimate of test performance.

| Evaluation | Model SHA-256 prefix | Macro-F1 | Accuracy |
| --- | --- | ---: | ---: |
| 1 | b11edf931f04 | 0.4028 | 0.6665 |
| 2 | 6f801deb4419 | 0.4623 | 0.6869 |
| 3 | 9a0664c124a7 | 0.5833 | 0.8284 |
| 4 | ac1d79515b44 | 0.6838 | 0.8140 |
| 5 | 9f77f6e13b49 | 0.6948 | 0.8136 |
| 6 | 2675e6e2f109 | 0.7359 | 0.8858 |
| 7 | 966f3f696d2a | 0.7646 | 0.8867 |
| 8 | 62c9b82d6493 | 0.7542 | 0.8963 |
| 9 | cb08862ea4c7 | 0.7689 | 0.9083 |
| 10 | 7088a3d84578 | 0.7707 | 0.9103 |

The best fully evaluated model is preserved as `weights_7088a3d84578.py`.
The final `weights.py` retains its stricter plasma-cell CD38 threshold and
additional bright-CD123 dendritic-cell gate, but restores the immature-B and
GMP rules from evaluation 9 (`weights_cb08862ea4c7.py`). Evaluation 10 reduced
immature-B F1 from 0.518 to 0.227 and GMP F1 from 0.214 to 0.170, while improving
plasma-cell F1 from 0.494 to 0.681 and mature-CD38-mid B-cell F1 from 0.723 to
0.815. Restoring the two weakened rules is a manual final selection.

**The final combination has not been development-scored: the ten-call budget
is exhausted. The 0.7707 macro-F1 and 0.9103 accuracy belong to evaluation 10,
not to the final combination.** Interactions between class scores mean the
final metrics cannot be obtained by combining earlier per-class scores.

`python3 check.py` passes for the final model. A permitted synthetic-only check
also verified snapshot hashes, determinism, feature/class permutation handling,
and that the final GMP/immature-B logits match evaluation 9 while all other
logits match evaluation 10. No fitting was performed on synthetic inputs.

For reference, the complete per-class metrics from the best fully evaluated
model (evaluation 10) are:

| Class | Recall | Precision | F1 |
| --- | ---: | ---: | ---: |
| HSC | 0.885 | 0.742 | 0.807 |
| MPP | 0.767 | 0.622 | 0.687 |
| CMP | 0.980 | 0.820 | 0.893 |
| GMP | 0.267 | 0.125 | 0.170 |
| MEP | 0.821 | 0.889 | 0.853 |
| Pre-B_I | 0.917 | 0.759 | 0.830 |
| Pre-B_II | 0.789 | 0.734 | 0.760 |
| Immature_B | 0.160 | 0.390 | 0.227 |
| Mature_CD38mid_B | 0.869 | 0.768 | 0.815 |
| Mature_CD38lo_B | 0.926 | 0.989 | 0.956 |
| Plasma_cell | 0.691 | 0.670 | 0.681 |
| Naive_CD4+_T | 0.987 | 0.999 | 0.993 |
| Mature_CD4+_T | 0.984 | 0.982 | 0.983 |
| Naive_CD8+_T | 0.994 | 1.000 | 0.997 |
| Mature_CD8+_T | 0.995 | 0.987 | 0.991 |
| NK | 0.816 | 0.931 | 0.870 |
| Plasmacytoid_DC | 0.712 | 0.560 | 0.627 |
| Myelocyte | 0.860 | 0.815 | 0.837 |
| CD11b-_Monocyte | 0.659 | 0.541 | 0.594 |
| CD11bmid_Monocyte | 0.961 | 0.615 | 0.750 |
| CD11bhi_Monocyte | 0.965 | 0.983 | 0.974 |
| Erythroblast | 0.825 | 0.873 | 0.848 |
| Megakaryocyte | 0.624 | 0.548 | 0.584 |
