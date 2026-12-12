The final model is in [weights.py](weights.py). It is the exact version scored
in development evaluation 9, with SHA-256 prefix `7ccea482c09c`. It achieved
**macro-F1 0.8267 and accuracy 0.8638** (736 correct predictions out of 852).
All 10 permitted development evaluations were used; no test-set results were
available.

`build(features, classes)` constructs deterministic NumPy float32 arrays using
gene and class names. Every coefficient, bias, and threshold is a handwritten
constant. The function performs no file access, network access, process
creation, random sampling, training, or numerical weight fitting. Manual
revisions used biological marker knowledge and the evaluator's aggregate
scores and confusion matrices; no individual development profiles were seen.

The model combines sparse linear marker scores with bounded expression
contributions. Its W0 has 223 nonzero entries. There are 58 ReLU units: 56
implement expression caps, one adds a regulatory-cell interaction, and one has
zero output weights and does not affect predictions. For a marker coefficient
`a`, the cap is implemented as `a*x - a*relu(x-c) = a*min(x,c)` on nonnegative
inputs. Most caps are 3; S100A4, CCR7, LEF1, TCF7, MAL, and IL7R use 4.5, and
IL32 uses 5. These caps limit the influence of abundant transcripts while
retaining expression-level information for T-cell state markers.

The biological rationale is:

- B-cell scores emphasize CD79A/B, MS4A1, CD19, CD22, BANK1, and supporting
  B-lineage transcripts, with penalties for T-cell and myeloid markers.
- Monocyte scores combine CD14, LYZ, FCN1, S100A8/A9/A12, and other myeloid
  transcripts. NK markers provide counterevidence.
- NK scores combine GNLY, NKG7, KLRD1, PRF1, other cytotoxic genes, and NK
  receptors. CD3 and TRAC expression provide counterevidence.
- All T-cell classes share positive T-cell receptor machinery and negative
  B-cell/myeloid evidence. Missing receptor transcripts do not impose a hard
  requirement: an attempted absence penalty performed poorly with sparse RNA.
- Naive T-cell scores use LEF1, CCR7, TCF7, MAL, SELL, and supporting genes.
  Memory CD4 scores use S100A4, ANXA1, IL7R, AQP3, KLRB1, and other memory
  markers. CD8A/B distinguish CD8 cells; cytotoxic evidence also contributes
  because the CD45RA-positive protein definition can include effector cells.
- Treg scores emphasize FOXP3, IL2RA, CTLA4, IKZF2, RTKN2, and supporting
  regulatory markers, together with IL32/LGALS1 expression and negative IL7R
  evidence. An extra `3*relu(IL2RA - 0.75*IL7R - 0.25)` term approximates
  the CD25-high/CD127-low protein phenotype using RNA.

Development results for all evaluated versions are below. The final version
was selected by the requested macro-F1 objective. Complete per-class recall,
precision, F1, source hash prefixes, and confusion matrices for all ten calls
are preserved in [dev_results.json](dev_results.json).

| Evaluation | Macro-F1 | Accuracy | Main revision |
| --- | ---: | ---: | --- |
| 1 | 0.7417 | 0.8322 | Initial bounded marker panels |
| 2 | 0.8118 | 0.8392 | Stronger Treg, CD8, NK, and memory scores |
| 3 | 0.8156 | 0.8568 | Broader naive/CD8 markers; revised expression caps |
| 4 | 0.8180 | 0.8427 | Additional regulatory and NK markers |
| 5 | 0.8243 | 0.8615 | Broader memory markers and stronger naive-state evidence |
| 6 | 0.7715 | 0.8298 | T-receptor absence penalty and broader lineage scores |
| 7 | 0.8242 | 0.8615 | Removed T-receptor penalty; added IL2RA/IL7R interaction |
| 8 | 0.8196 | 0.8615 | Stronger canonical Treg markers |
| **9, retained** | **0.8267** | **0.8638** | Broader Treg expression evidence; revised CD8 scores |
| 10 | 0.8220 | 0.8603 | Increased NK/Treg scores; reduced CD8 memory penalty |

The retained model's per-class development results are:

| Class | Cells | Recall | Precision | F1 |
| --- | ---: | ---: | ---: | ---: |
| B_cell | 65 | 0.954 | 1.000 | 0.976 |
| CD14_monocyte | 259 | 0.988 | 0.959 | 0.973 |
| NK_cell | 70 | 0.857 | 0.938 | 0.896 |
| CD4_memory_T | 212 | 0.792 | 0.804 | 0.798 |
| CD8_naive_T | 39 | 0.795 | 0.816 | 0.805 |
| CD4_naive_T | 182 | 0.802 | 0.768 | 0.785 |
| Treg | 25 | 0.520 | 0.591 | 0.553 |

Its confusion matrix has true classes in rows and predicted classes in
columns, using the order in `classes.txt`:

```text
                    B  Mono  NK  CD4mem CD8naive CD4naive Treg
B_cell             62     1   0       1        0        0    1
CD14_monocyte       0   256   0       2        0        1    0
NK_cell             0     5  60       4        1        0    0
CD4_memory_T        0     1   1     168        0       37    5
CD8_naive_T         0     0   1       4       31        3    0
CD4_naive_T         0     3   2      22        6      146    3
Treg                0     1   0       8        0        3   13
```

`python3 check.py` passed on the restored final source and confirmed its hash,
shapes, and finite values. `python3 run.py verify_model.py` also passed:
repeated builds were identical, reversing feature/class order preserved the
model after the corresponding permutation, and seven illustrative synthetic
marker profiles received their intended labels. These synthetic checks were
not used for fitting or choosing coefficients.

The strongest results are for B cells and monocytes. Treg recall remains the
main weakness, and memory/naive CD4 overlap accounts for many other errors.
Sparse RNA cannot perfectly reproduce surface-protein gates, and gene-level
expression does not directly resolve CD45RA versus CD45RO isoforms. The
reported scores are development estimates selected from ten manual versions;
hidden-test performance is unknown, and the Treg development estimate rests
on only 25 cells.
