# Final model

`weights.py` contains the selected, hand-written `build(features, classes)`.
It returns deterministic NumPy float32 arrays for the specified architecture:
`W0` (7, 33538), `b` (7,), `W1` (60, 33538), `b1` (60,), and `W2` (7, 60).
It uses 62 genes and 152 nonzero direct coefficients. The function reads no
files, accesses no network, and starts no processes. There was no training,
regression, optimizer, or fitting to synthetic inputs.

The selected source is exactly the model scored in development evaluation 8.
SHA256: `2357905c0b8b15b78e92b3ecb982c91611f1b081f736da6fe6beb84b7dc90b86`.

## Biological rationale

Each class receives a manually weighted marker score. Shared T-cell evidence
comes from CD3D, CD3E, TRAC, TRBC1/2, LCK and CD2. Negative coefficients on
incompatible lineage markers help distinguish T cells from B cells, myeloid
cells, and NK cells.

| Class | Main positive evidence |
|---|---|
| B_cell | CD79A/B, MS4A1, CD19, BANK1, CD22, CD74, HLA-DRA |
| CD14_monocyte | LYZ, S100A8/A9, FCN1, CD14, LST1, CTSS, TYROBP, VCAN |
| NK_cell | NKG7, GNLY, PRF1, KLRD1, GZMB, CTSW, FCGR3A, with penalties for T-cell transcripts |
| CD4_memory_T | T-cell markers plus IL7R, S100A4/A6, ANXA1, AQP3, GZMK, KLRB1; penalties for naive and CD8 markers |
| CD8_naive_T | CCR7, LEF1, TCF7, SELL, MAL, NOSIP, PIK3IP1 plus CD8A/B |
| CD4_naive_T | The naive program plus CD4 and IL7R, with penalties for CD8A/B |
| Treg | FOXP3, IL2RA, CTLA4, IKZF2, RTKN2, TIGIT and supporting regulatory markers; penalties for IL7R and CD8A/B |

The 60 hidden units implement marker saturation: each contributes
`-coefficient * relu(x_gene - 3)` to its class scores. Together with the direct
term, this replaces each of those 60 gene values by `min(x_gene, 3)`.
This limits domination by a single abundant transcript while retaining
evidence across independent markers. LCK and CD2 remain uncapped and have
small weights. The final model has no additional interaction gates.

These marker programs should transfer to the disjoint test cells from the
same donor and sequencing run. RNA dropout and imperfect RNA/protein agreement
remain limitations, particularly for Tregs and the CD4 memory/naive boundary.
Gene-level 3-prime RNA counts do not directly distinguish the CD45RA/RO protein
isoforms; the model uses correlated naive/memory expression programs instead.

## Development results

All 10 permitted evaluations were used. Coefficients were revised by hand
using only the evaluator's aggregate metrics and confusion matrices. The
highest observed macro-F1 determined the final selection.

| Evaluation | Macro-F1 | Accuracy |
|---|---:|---:|
| 1 | 0.8408 | 0.9065 |
| 2 | 0.8624 | 0.9081 |
| 3 | 0.8849 | 0.9139 |
| 4 | 0.8645 | 0.9032 |
| 5 | 0.8830 | 0.9130 |
| 6 | 0.8569 | 0.9106 |
| 7 | 0.8736 | 0.9122 |
| **8 — selected** | **0.8881** | **0.9171** |
| 9 | 0.8879 | 0.9171 |
| 10 | 0.8844 | 0.9155 |

The selected model correctly classified 1,118 of 1,219 development cells.
Per-class metrics, rounded as reported by the evaluator:

| Class | Recall | Precision | F1 |
|---|---:|---:|---:|
| B_cell | 0.984 | 1.000 | 0.992 |
| CD14_monocyte | 0.997 | 0.985 | 0.991 |
| NK_cell | 0.974 | 0.969 | 0.972 |
| CD4_memory_T | 0.791 | 0.871 | 0.829 |
| CD8_naive_T | 0.888 | 0.926 | 0.906 |
| CD4_naive_T | 0.887 | 0.834 | 0.860 |
| Treg | 0.738 | 0.608 | 0.667 |

Selected confusion matrix: rows are true labels, columns are predictions;
both follow `classes.txt` order.

```text
                   B  Mono   NK  CD4mem CD8naive CD4naive Treg
B_cell           121     0    1       1        0        0    0
CD14_monocyte      0   327    1       0        0        0    0
NK_cell            0     2  189       2        1        0    0
CD4_memory_T       0     2    1     182        1       29   15
CD8_naive_T        0     0    1       8       87        2    0
CD4_naive_T        0     1    2      11        4      181    5
Treg               0     0    0       5        1        5   31
```

`dev_results.md` records the per-class F1 results and rationale for every
revision, including rejected changes. These are development results after
manual model selection; hidden-test performance is unknown. The development
set contains only 42 Tregs, so small count changes noticeably affect macro-F1.

## Validation

- `python3 check.py`: passed for the restored final model; its source hash
  matches evaluation 8.
- `python3 run.py verify_final.py`: passed deterministic-build checks,
  seven manually constructed marker-profile checks, and feature/class-order
  invariance checks. These are synthetic sanity checks, not accuracy estimates.
