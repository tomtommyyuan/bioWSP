# Final hand-written immune-cell classifier

`weights.py` defines `build(features, classes)` and returns deterministic NumPy
arrays for the specified seven-class model. The final model is the exact
candidate from dev evaluation 8, identified by SHA-256 prefix `bc9b304ea155`.
It has 38 ReLU units. Every coefficient is a manually chosen constant; there
is no training, optimization, regression, data access, or process/network
access inside `build()`.

## Biological rules

- B cells: CD79A/B, MS4A1, CD19, BANK1 and other B-lineage markers.
- CD14 monocytes: LYZ, CD14, FCN1, S100A8/A9/A12 and supporting myeloid genes.
- NK cells: NKG7, GNLY, KLRD1, NK receptors and cytotoxic genes, with CD3/TRAC
  evidence opposing this assignment. NCAM1 and IL2RB support less-cytotoxic NKs.
- T cells: CD3D/E/G, TRAC, TRBC1/2 and other T-lineage genes. CD4/CD40LG and
  CD8A/B help distinguish helper and CD8 cells.
- Naive versus memory: a signed program balances CCR7, LEF1, TCF7, MAL and
  other naive-associated genes against S100A4, ANXA1, AQP3, GPR183, KLRB1
  and other memory-associated genes. Total PTPRC cannot identify the
  CD45RA/RO splice isoforms, so these are indirect RNA proxies.
- Tregs: FOXP3, IL2RA, CTLA4, IKZF2, RTKN2 and supporting regulatory markers;
  IL7R opposes the regulatory score, reflecting the CD127-low protein gate.
  The Treg logit equals the larger of the CD4 naive and memory logits, plus
  regulatory evidence minus 1.8. This accommodates both naive and memory Tregs.

Individual marker contributions are capped using `x - relu(x - cap)` where
specified, to limit domination by one abundant transcript. The differentiation
axis stays linear; an additional ReLU implements the exact naive/memory
maximum for Tregs. Opposing lineage markers help reject incompatible classes.

## Dev results

All ten permitted evaluations were used. Candidate selection used only the
reported aggregate metrics; no cell profiles or labels were inspected.

| Evaluation | Macro-F1 | Accuracy |
|---|---:|---:|
| 1 | 0.7425 | 0.8392 |
| 2 | 0.7758 | 0.8251 |
| 3 | 0.8195 | 0.8603 |
| 4 | 0.8246 | 0.8638 |
| 5 | 0.8200 | 0.8638 |
| 6 | 0.8194 | 0.8638 |
| 7 | 0.8186 | 0.8650 |
| **8 (final)** | **0.8382** | **0.8697** |
| 9 | 0.8274 | 0.8603 |
| 10 | 0.8213 | 0.8615 |

Final candidate, 852 dev cells:

| Class | Recall | Precision | F1 |
|---|---:|---:|---:|
| B_cell | 0.954 | 1.000 | 0.976 |
| CD14_monocyte | 0.988 | 0.973 | 0.981 |
| NK_cell | 0.914 | 0.889 | 0.901 |
| CD4_memory_T | 0.759 | 0.817 | 0.787 |
| CD8_naive_T | 0.769 | 0.938 | 0.845 |
| CD4_naive_T | 0.852 | 0.752 | 0.799 |
| Treg | 0.520 | 0.650 | 0.578 |

Final confusion matrix; rows are true classes and columns are predictions,
both in `classes.txt` order:

```
                     B   Mono  NK  CD4mem CD8nv CD4nv Treg
B_cell              62     0   0      3     0     0    0
CD14_monocyte        0   256   0      2     0     1    0
NK_cell              0     5  64      1     0     0    0
CD4_memory_T         0     1   4    161     0    43    3
CD8_naive_T          0     0   2      4    30     2    1
CD4_naive_T          0     1   2     19     2   155    3
Treg                 0     0   0      7     0     5   13
```

`dev_results.md` records all reported per-class metrics and confusion matrices,
along with the rationale for each manual revision.

## Validation and limits

Both final validation commands passed: `python3 check.py` and
`python3 run.py verify_model.py`. The latter verifies the evaluated candidate's
SHA-256 prefix, determinism, feature/class ordering, constructed marker
profiles, and the Treg maximum rule. Synthetic checks do not estimate accuracy.

The model should transfer best on the distinct B, myeloid and NK expression
programs. Sparse regulatory transcripts, RNA/protein mismatch and overlap
between naive and central-memory programs limit the T-cell distinctions.
Only 25 dev cells are Tregs, so that class's estimate is especially uncertain.
The dev-selected score is not an independent estimate of hidden-test accuracy;
the hidden test set was not evaluated.
