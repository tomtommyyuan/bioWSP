# Final hand-written immune-cell classifier

The final model is in `weights.py`. It is the model from dev evaluation **7**, which
had the highest observed macro-F1: **0.8267**, with **0.8284 accuracy** (2,651 of
3,200 dev cells correct). The restored file's SHA-256 prefix is `bcc740ea2dd7`,
matching evaluation 7. All 10 permitted dev evaluations were used.

## Model and rationale

`build(features, classes)` returns deterministic NumPy arrays for the specified
model: `W0` of shape `(8, 32738)`, `b` of shape `(8,)`, and a 44-unit ReLU layer.
Gene and class names determine their indices. Unused genes have zero weights;
`W0` has 329 nonzero entries. The function performs no file access, networking,
process execution, training, or fitting. All coefficients and offsets were
specified manually; aggregate dev reports informed manual revisions and model
selection. No cell-level dev data or hidden test data were inspected.

The scores combine complementary markers to tolerate missing transcripts:

| Population | Main biological evidence |
| --- | --- |
| B cell | CD19, MS4A1, CD79A/B, CD22, BANK1, and B-lineage transcription factors; modest antigen-presentation support. |
| CD14 monocyte | CD14, LYZ, FCN1, S100A8/A9/A12, LST1, and other myeloid markers; negative evidence from primitive progenitor markers. |
| CD34 progenitor | CD34, SPINK2, GATA2, KIT, SOX4, PRSS57, and MYB; additional early lymphoid, granulocytic, erythroid, and megakaryocytic programs cover heterogeneous progenitors. |
| NK cell | NKG7, GNLY, PRF1, KLRD1, other NK receptors, and cytotoxic genes; CD3 and CD8B oppose this score. |
| CD4 memory T | Shared T-lineage evidence plus IL7R, S100A4, ANXA1, KLRB1, and other memory-associated genes. |
| CD8 naive T | Shared T and naive programs plus CD8A/B, NELL2, and CTSW; less dependence on MAL and IL7R. |
| CD4 naive T | CCR7, LEF1, TCF7, MAL, PIK3IP1, and additional quiescent/naive markers; CD8 and regulatory markers oppose the score. |
| Treg | FOXP3, IL2RA, CTLA4, TIGIT, IKZF2, TNFRSF18, and supporting regulatory/activation markers; IL7R and CD8 oppose the score. |

All four T-cell scores share CD3D/E/G, LCK, TRAT1, and related T-lineage evidence.
Negative cross-lineage weights help prevent shared activation or cytotoxic genes
from dominating lineage identity. Progenitor weights receive a fixed factor of
1.5 to allow primitive programs to compete with abundant differentiation-related
transcripts.

The hidden layer caps 44 individual marker contributions using
`min(x, threshold) = x - relu(x - threshold)`. The threshold is 4 for most capped
genes and 6 for IL7R and IL32. This limits domination by one highly abundant
transcript while preserving broader marker evidence. Other selected markers
remain linear. These are hand-written nonlinearities, not learned features.

## Dev evaluations

Each row is one scored invocation of `python3 eval_dev.py`. Results are the
reported, rounded values; the final file was restored after evaluation 10.

| Evaluation | Weights SHA-256 prefix | Macro-F1 | Accuracy | Main revision |
| ---: | --- | ---: | ---: | --- |
| 1 | `95b74ee4ebbf` | 0.8021 | 0.8059 | Initial lineage and T-state marker panels with expression caps. |
| 2 | `e1d4e5271f73` | 0.7600 | 0.7691 | Expanded progenitor markers and stronger broad Treg support. |
| 3 | `edab31a9dd8f` | 0.8263 | 0.8266 | Reduced broad Treg support; revised CD8 and progenitor competition. |
| 4 | `56fe1e91e334` | 0.8060 | 0.8031 | Added erythroid/megakaryocytic markers and changed IL7R/IL32 handling. |
| 5 | `f715ad3d0825` | 0.8203 | 0.8184 | Added immature-cell markers and strengthened specific Treg markers. |
| 6 | `c56b4be4a9c2` | 0.8217 | 0.8244 | Expanded naive markers and tested a mature-monocyte evidence rule. |
| **7** | **`bcc740ea2dd7`** | **0.8267** | **0.8284** | **Removed the monocyte rule; strengthened progenitor evidence and revised T-state support. Selected.** |
| 8 | `73e0a1ec260b` | 0.8219 | 0.8206 | Altered specific Treg marker weights and background support. |
| 9 | `4a241f6a33e4` | 0.8238 | 0.8250 | Tested HLA/activation-associated Treg support. |
| 10 | `e7a7943d10bc` | 0.8240 | 0.8244 | Combined expanded progenitor scoring with simpler T-state panels and revised offsets. |

Final selected model, evaluation 7:

| Class | Recall | Precision | F1 |
| --- | ---: | ---: | ---: |
| B_cell | 0.998 | 0.968 | 0.983 |
| CD14_monocyte | 0.983 | 0.903 | 0.941 |
| CD34_progenitor | 0.858 | 0.972 | 0.911 |
| NK_cell | 0.998 | 0.995 | 0.996 |
| CD4_memory_T | 0.680 | 0.579 | 0.625 |
| CD8_naive_T | 0.858 | 0.903 | 0.879 |
| CD4_naive_T | 0.787 | 0.713 | 0.748 |
| Treg | 0.468 | 0.609 | 0.529 |

Confusion matrix, with true classes in rows and predictions in columns. Column
order is B cell, monocyte, progenitor, NK, CD4 memory, CD8 naive, CD4 naive, Treg.

```text
                       0    1    2    3    4    5    6    7
0 B_cell             399    0    0    0    0    0    1    0
1 CD14_monocyte        1  393    2    1    1    0    0    2
2 CD34_progenitor     12   42  343    1    1    0    1    0
3 NK_cell             0    0    0  399    1    0    0    0
4 CD4_memory_T        0    0    3    0  272    9   26   90
5 CD8_naive_T         0    0    1    0   13  343   36    7
6 CD4_naive_T         0    0    3    0   44   17  315   21
7 Treg                0    0    1    0  138   11   63  187
```

## Validation and limitations

`python3 check.py` passed on the restored final file and confirmed the matching
evaluation-7 hash, array shapes, finite values, and synthetic-input execution.

The main remaining limitation is separating Treg from conventional CD4 memory
and naive populations: they share many transcripts, and specific regulatory
markers may be undetected in sparse profiles. Progenitors are sometimes assigned
to monocyte or B-cell populations. Labels describe purification samples rather
than a guaranteed transcriptomic identity for every cell. The hidden test set
was not evaluated; selecting among 10 dev candidates can make the observed dev
score optimistic.
