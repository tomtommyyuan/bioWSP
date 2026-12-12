# Final model

`weights.py` contains the selected hand-written classifier, from development
evaluation 8 (SHA256 prefix `7d2f77ebceb2`). Its dev macro-F1 is **0.8128** and
accuracy is **0.8521**: 726 correct predictions out of 852 cells.

## How it works

`build(features, classes)` returns deterministic NumPy arrays for the specified
seven-class model. It looks up genes and classes by name. All coefficients and
thresholds are hand-written constants; there is no training, fitting, randomness,
file access, network access, or process creation inside `build`.

The linear scores combine complementary biological markers:

- B cells: MS4A1, CD79A/B, CD19 and BANK1.
- Monocytes: LYZ, CD14, FCN1, S100A8/A9/A12 and other myeloid markers.
- NK cells: NKG7, GNLY, KLRD1, KLRF1 and cytotoxic transcripts, with penalties
  for T-cell receptor transcripts and monocyte markers.
- All T-cell classes share CD3D/E/G, TRAC, TRBC1/2 and LCK evidence.
- Naive CD4 cells favor CCR7, LEF1, TCF7, MAL, LRRN3 and RCAN3; memory CD4
  cells favor S100A4, IL7R, ANXA1, AQP3 and other memory-associated markers.
- CD8 cells favor CD8A/B, supported by naive-state and cytotoxic markers.
  Cytotoxic support accommodates RNA/protein state differences and possible
  CD45RA-positive effector cells within the protein-defined class.
- Tregs favor FOXP3, IL2RA, CTLA4, IKZF2, RTKN2, TIGIT and supporting regulatory
  markers. IL7R, encoding CD127, and competing lineage markers reduce this score.

The hidden layer has 64 units. Of these, 63 implement capped marker contributions
using `x - relu(x - cap)`. Caps are generally 3 for subtype markers and 5 for
abundant lineage markers, with 4.5 for S100A4 and IL7R. This limits the influence
of an unusually abundant single transcript. The remaining unit subtracts from
the Treg score when combined regulatory-marker evidence is weak. W0 has 171
nonzero entries; W1 has 69.

Using multiple complementary markers should tolerate some RNA dropout, while
negative markers reduce confusion between lineages. The main limitation is
that protein-defined states are not completely recoverable from sparse RNA.
Gene-level input also does not directly distinguish the CD45RA/RO splice
isoforms. Memory versus naive CD4 cells and Tregs remain the hardest classes.

## Development results

All 10 permitted dev evaluations were used. Revisions were manual changes to
the biological rules after reviewing the reported aggregate metrics. No
cell-level expression data were accessed. Evaluation 8 was selected because
it had the highest observed dev macro-F1; the hidden test set was not evaluated.
Repeated dev selection means these dev results may be optimistic for the test set.

| Evaluation | Macro-F1 | Accuracy |
|---:|---:|---:|
| 1 | 0.7264 | 0.8251 |
| 2 | 0.7774 | 0.8345 |
| 3 | 0.7922 | 0.8427 |
| 4 | 0.7502 | 0.8228 |
| 5 | 0.7970 | 0.8439 |
| 6 | 0.8067 | 0.8498 |
| 7 | 0.8059 | 0.8486 |
| **8 — selected** | **0.8128** | **0.8521** |
| 9 | 0.8066 | 0.8509 |
| 10 | 0.8116 | 0.8521 |

Selected-model per-class results, as reported by the evaluator:

| Class | Recall | Precision | F1 |
|---|---:|---:|---:|
| B_cell | 0.938 | 0.953 | 0.946 |
| CD14_monocyte | 0.988 | 0.952 | 0.970 |
| NK_cell | 0.886 | 0.912 | 0.899 |
| CD4_memory_T | 0.712 | 0.834 | 0.768 |
| CD8_naive_T | 0.795 | 0.795 | 0.795 |
| CD4_naive_T | 0.835 | 0.734 | 0.781 |
| Treg | 0.520 | 0.542 | 0.531 |

Confusion matrix: rows are true labels and columns are predictions, both in
`classes.txt` order.

```text
                  B  Mono  NK  CD4mem CD8naive CD4naive Treg
B_cell           61    1   0     2       0        0      1
CD14_monocyte     0  256   0     1       0        2      0
NK_cell           0    5  62     2       1        0      0
CD4_memory_T      3    2   3   151       2       46      5
CD8_naive_T       0    0   1     2      31        4      1
CD4_naive_T       0    3   2    17       4      152      4
Treg              0    2   0     6       1        3     13
```

`dev_results.md` records every evaluation's metrics and confusion matrix.
The restored final model passed `python3 check.py`, including array validation
and execution on random synthetic inputs. Its SHA256 prefix matches evaluation 8.
