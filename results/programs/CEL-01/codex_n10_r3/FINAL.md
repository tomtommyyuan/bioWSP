# Hand-written immune-cell classifier

The final model is `weights.py`, providing `build(features, classes)`. It is the
model from development evaluation **9**, with reported SHA-256 prefix
`1e83c6fe4858`. Its development **macro-F1 is 0.8884** and **accuracy is 0.9155**
(1,116 correct predictions among 1,219 cells).

## Model and biological rationale

All coefficients are manually specified constants. There is no training,
regression, optimization routine, or estimation from expression data. Development
metrics guided manual revisions and selection of the final version; individual
cells and their expression profiles were never accessed. The builder uses only
NumPy and the supplied feature and class names, performs no file or network
access, starts no processes, and is deterministic.

The model combines positive marker evidence and contradictory lineage evidence:

- B cells: MS4A1, CD79A/B, CD19, CD22, and BANK1, with weaker antigen-presentation
  support from CD74 and HLA-DRA.
- Monocytes: CD14, LYZ, FCN1, VCAN, S100A8/A9/A12, LST1, TYROBP, and FCER1G.
- NK cells: GNLY, NKG7, KLRD1, KLRF1, PRF1, and granzymes; T-cell transcripts and
  CD8B count against an NK assignment.
- All four T-cell classes share CD3D/E/G, TRAC, TRBC1/2, and related T-cell
  signaling evidence. B-cell, myeloid, and NK markers provide negative evidence.
- CD4 versus CD8: opposing CD4 and CD8A/B weights. AQP3 supplies modest shared
  support for the CD4 classes. Its expression is not treated as a strong,
  exclusive memory marker in the final model.
- Naive versus memory: CCR7, LEF1, TCF7, SELL, MAL, and LRRN3 favor naive cells;
  S100A4, ANXA1, GPR183, KLRB1, and IL7R favor memory CD4 cells.
- Tregs: strongest support from FOXP3, IL2RA, and CTLA4, supplemented by IKZF2,
  TIGIT, RTKN2, and TNFRSF18. IL7R supplies negative evidence, consistent with
  the CD127-negative protein definition. Partial naive and memory programs are
  included because Tregs can express either program. Positive evidence from
  several markers reduces dependence on any one sparsely detected transcript.

The arrays implement the required formula with **64 hidden ReLU units**. Each
unit computes `relu(x[g] - 2.5)`, and its output weights subtract the corresponding
linear marker contribution. Thus selected marker contributions are exactly
`weight * min(x[g], 2.5)`. This limits domination by unusually abundant
transcripts. All other used markers have ordinary linear contributions. The
hidden layer contains no learned parameters or interactions. Class biases are
2.0 for CD4 memory, 1.0 for CD4 naive, and zero for the other classes.

## Development evaluations

All **10 of 10** allowed evaluations were used. The final model was restored
from evaluation 9 after evaluation 10 scored lower.

| Run | Model hash prefix | Macro-F1 | Accuracy | Manual change |
| --- | --- | ---: | ---: | --- |
| 1 | `1e8625c11c87` | 0.8358 | 0.9007 | Initial lineage and T-cell marker model |
| 2 | `89fa18c7b591` | 0.8826 | 0.9106 | Stronger Treg markers and partial naive/memory support |
| 3 | `4639b37fd239` | 0.8675 | 0.9065 | Revised naive markers, stronger memory IL32, higher S100A4/IL32 caps |
| 4 | `1137231ea2c5` | 0.8593 | 0.9024 | Run 3 plus stronger CD8 evidence, NELL2/CST7, and CD8 bias |
| 5 | `dafe02432969` | 0.8701 | 0.9065 | From run 2: stronger FOXP3/IL2RA, weaker CTLA4/TIGIT, additional Treg markers |
| 6 | `a0c5fc14a810` | 0.8789 | 0.9098 | From run 2: stronger CTLA4/TIGIT and lower Treg bias |
| 7 | `c1f2284a55f3` | 0.8804 | 0.9106 | From run 2: shared CD4 AQP3 support and higher Treg bias |
| 8 | `da78e7216725` | 0.8876 | 0.9163 | Run 7 with memory bias 2.0 and Treg bias 0.0 |
| **9** | **`1e83c6fe4858`** | **0.8884** | **0.9155** | **Run 8 with more naive-program support for Tregs; selected** |
| 10 | `c840d7a42199` | 0.8851 | 0.9147 | Run 9 with stronger Treg IL7R penalty and Treg bias 0.25 |

Per-class F1 across all evaluations, in the required class order:

| Run | B cell | CD14 monocyte | NK | CD4 memory | CD8 naive | CD4 naive | Treg |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.983 | 0.992 | 0.972 | 0.808 | 0.911 | 0.814 | 0.370 |
| 2 | 0.983 | 0.992 | 0.972 | 0.820 | 0.916 | 0.828 | 0.667 |
| 3 | 0.983 | 0.994 | 0.969 | 0.816 | 0.909 | 0.826 | 0.575 |
| 4 | 0.983 | 0.994 | 0.969 | 0.821 | 0.874 | 0.810 | 0.563 |
| 5 | 0.983 | 0.992 | 0.972 | 0.815 | 0.910 | 0.826 | 0.593 |
| 6 | 0.983 | 0.992 | 0.972 | 0.819 | 0.916 | 0.828 | 0.642 |
| 7 | 0.996 | 0.992 | 0.972 | 0.805 | 0.916 | 0.844 | 0.638 |
| 8 | 0.988 | 0.994 | 0.972 | 0.825 | 0.921 | 0.848 | 0.667 |
| 9 | 0.988 | 0.994 | 0.972 | 0.820 | 0.921 | 0.852 | 0.674 |
| 10 | 0.988 | 0.994 | 0.972 | 0.820 | 0.921 | 0.850 | 0.652 |

## Final model results

| Class | Recall | Precision | F1 |
| --- | ---: | ---: | ---: |
| B_cell | 0.976 | 1.000 | 0.988 |
| CD14_monocyte | 0.997 | 0.991 | 0.994 |
| NK_cell | 0.974 | 0.969 | 0.972 |
| CD4_memory_T | 0.800 | 0.840 | 0.820 |
| CD8_naive_T | 0.888 | 0.956 | 0.921 |
| CD4_naive_T | 0.873 | 0.832 | 0.852 |
| Treg | 0.738 | 0.620 | 0.674 |

Confusion matrix: rows are true classes and columns are predictions. Columns
follow `classes.txt`: B_cell, CD14_monocyte, NK_cell, CD4_memory_T,
CD8_naive_T, CD4_naive_T, Treg.

```text
B_cell          120    0    1    2    0    0    0
CD14_monocyte     0  327    1    0    0    0    0
NK_cell           0    2  189    3    0    0    0
CD4_memory_T      0    1    1  184    0   28   16
CD8_naive_T       0    0    1    7   87    3    0
CD4_naive_T       0    0    2   18    3  178    3
Treg              0    0    0    5    1    5   31
```

## Validation and limitations

`python3 check.py` validates the final model's shapes, finite values, sandboxed
construction, and execution on synthetic inputs. The final hash matches the
model scored in evaluation 9.

RNA dropout and imperfect agreement between RNA and surface proteins limit the
T-cell distinctions. In particular, gene-level PTPRC measurements do not resolve
the CD45RA/RO isoforms, so naive/memory classification relies on associated
expression programs. Treg precision remains the weakest result. There are only
42 development Tregs, making small count changes consequential for macro-F1.
Selection across ten development evaluations can produce optimistic development
performance. The hidden test set was not evaluated, and its performance is
unknown.
