Final model: `weights.py`, identical to `candidate_09.py` (SHA-256 prefix
`94de3da3ae6a`). Its development macro-F1 is **0.9060**, with **0.9650 accuracy**
on 6,001 cells. All 10 permitted development evaluations were used; the highest
scoring candidate was restored after the last evaluation.

The model implements `build(features, classes)` using only NumPy and the supplied
gene and class names. It returns float32 arrays with shapes `W0=(7, 33538)`,
`b=(7,)`, `W1=(58, 33538)`, `b1=(58,)`, and `W2=(7, 58)`. The direct weight matrix
has 172 nonzero entries. All coefficients are hand-written constants. There is no
training, optimizer, regression, network access, file access, or process creation
inside `build()`. No real expression vectors or individual cell labels were
inspected; development feedback consisted of the permitted aggregate scores.

The biological rules combine redundant markers to tolerate RNA dropout:

- B cells receive evidence from MS4A1, CD79A/B, CD19, BANK1, CD22, and VPREB3.
- Monocytes receive evidence from LYZ, S100A8/A9, LST1, FCN1, CD14, and related
  myeloid markers.
- NK cells receive evidence from GNLY, NKG7, KLRD1, PRF1, KLRF1, and FCER1G.
  T-cell receptor expression reduces the NK score to help distinguish cytotoxic T
  cells from NK cells.
- All T-cell scores share CD3/T-cell receptor evidence. CD8A/B favor the CD8 class;
  CD4 and CD40LG favor CD4 classes. The CD8 rule allows cytotoxic expression,
  since a CD45RA-positive protein gate can also contain differentiated CD8 cells.
- CD4 naive/memory separation contrasts LEF1, TCF7, CCR7, SELL, and MAL against
  S100A4, ANXA1, IL32, GZMK, and other memory-associated expression.
- Treg evidence emphasizes FOXP3, IL2RA, RTKN2, and IKZF2, with smaller
  contributions from additional regulatory markers. IL7R and CD40LG oppose this
  score. Both naive and memory programs can support Tregs. A soft penalty applies
  when combined FOXP3, IL2RA, CTLA4, and RTKN2 evidence is low.

Of the 58 hidden units, 57 implement marker saturation using
`x - relu(x - 3) = min(x, 3)` for the nonnegative input values. This limits the
influence of isolated abundant transcripts. The remaining unit implements the
low-regulatory-evidence penalty. The model should transfer reasonably across
donors because its main decisions use established lineage programs and redundant
markers, rather than donor-specific expression patterns.

Development results for the selected model, in the required class order:

| Class | Recall | Precision | F1 |
|---|---:|---:|---:|
| B_cell | 0.995 | 1.000 | 0.997 |
| CD14_monocyte | 1.000 | 0.994 | 0.997 |
| NK_cell | 0.979 | 0.997 | 0.988 |
| CD4_memory_T | 0.899 | 0.891 | 0.895 |
| CD8_naive_T | 0.956 | 0.950 | 0.953 |
| CD4_naive_T | 0.837 | 0.827 | 0.832 |
| Treg | 0.621 | 0.750 | 0.679 |

All development evaluations are summarized below. Full per-class metrics and
confusion matrices are recorded in `dev_results.md`; `candidate_01.py` through
`candidate_10.py` preserve the evaluated sources.

| Evaluation | Macro-F1 | Accuracy | Main rule revision |
|---|---:|---:|---|
| 1 | 0.8471 | 0.9603 | Initial capped lineage and subtype signatures |
| 2 | 0.8983 | 0.9638 | Naive Treg support, memory/CD8 evidence |
| 3 | 0.8987 | 0.9642 | Less conservative Treg and memory thresholds |
| 4 | 0.9033 | 0.9653 | More regulatory-identity evidence |
| 5 | 0.9040 | 0.9648 | Revised naive/memory marker balance |
| 6 | 0.8975 | 0.9642 | IL32, IL7R, and IKZF2 support for Tregs |
| 7 | 0.8977 | 0.9640 | Alternative naive/memory background for Tregs |
| 8 | 0.8991 | 0.9643 | Bounded memory bonus and extra NK markers |
| **9 (selected)** | **0.9060** | **0.9650** | Simpler background; stronger specific Treg evidence |
| 10 | 0.9002 | 0.9648 | Earlier state signature and relaxed Treg threshold |

The final restored model passed `python3 check.py`. It also passed
`python3 run.py verify_model.py`, which checks shapes, finite values, deterministic
construction, feature/class reordering, and exact source equality with candidate
9. No additional development evaluations were run for these checks.

The main uncertainty is the mapping from RNA to protein-defined T-cell states:
3-prime gene-level RNA does not directly distinguish CD45RA and CD45RO isoforms,
and regulatory markers can be sparse or shared with activated conventional T
cells. Only 29 development cells are Tregs, so small changes in that class have
a large effect on macro-F1. These results describe development performance;
hidden-test performance was not observed.
