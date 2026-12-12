# Final model

`weights.py` contains the manually specified model from dev evaluation 6,
whose reported SHA-256 prefix is `f467b3cfd1fe`. It achieved **0.9149 macro-F1**
and **0.9327 accuracy** on the 1,219-cell dev set: 1,137 correct predictions.
All ten permitted dev evaluations were used. No hidden-test results are available.

## How it works

`build(features, classes)` returns deterministic NumPy float32 arrays for the
specified architecture: `W0` (7, 33538), `b` (7,), `W1` (54, 33538),
`b1` (54,), and `W2` (7, 54), with the supplied feature and class lists.
It resolves genes and classes by name and performs no file access, networking,
process creation, optimization, or training. Every coefficient is an explicit,
handwritten constant. Missing marker genes are skipped.

The model adds positive and negative biological marker evidence for each class:

- B cells: CD79A/B, MS4A1, CD19, BANK1, and other B-lineage genes, with smaller
  contributions from antigen presentation and both kappa and lambda immunoglobulins.
- Monocytes: CD14, LYZ, FCN1, S100A8/A9/A12, LST1, CTSS, and related myeloid genes.
- NK cells: GNLY, NKG7, KLRD1, KLRF1, perforin, and granzymes; T-cell receptor
  genes supply opposing evidence.
- All four T-cell classes share CD3D/E/G, TRAC, TRBC1/2, and other T-lineage evidence.
- Naive T cells receive CCR7, TCF7, LEF1, SELL, MAL, and related resting-cell
  evidence. CD8A/B distinguish CD8 from CD4. Modest cytotoxic-marker contributions
  accommodate CD8 cells with the protein-defined CD45RA-positive phenotype.
- CD4 memory cells receive S100A4, ANXA1, IL7R, AQP3, GPR183, and related evidence.
- Tregs receive strong FOXP3 and IL2RA evidence, supported by RTKN2, IKZF2,
  CTLA4, and other regulatory markers. IL7R supplies negative evidence.
  Some naive-program evidence is retained because Tregs can also be naive-like.
  General activation markers have smaller weights than the more specific markers.

The 54 hidden units implement individual marker saturation, not learned latent
features. Each computes `relu(x[gene] - cap)`; its output coefficient cancels
the corresponding linear contribution above the cap. Thus the net marker term
is `weight * min(x[gene], cap)`. The cap is 3 for most selected markers and 4
for LYZ, S100A8, S100A9, GNLY, NKG7, and IGKC. This limits domination by one
abundant transcript while allowing evidence from several markers to accumulate.
Class-specific constant biases balance the evidence under sparse RNA detection.

These signatures should transfer within this donor/run because they reflect
established lineage and differentiation programs. The main uncertainty is the
imperfect correspondence between RNA and surface proteins: gene-level RNA does
not directly resolve CD45RA versus CD45RO, and regulatory markers can drop out
or appear in activated conventional T cells. The scores are classification
logits, not calibrated probabilities. Choosing among ten manual candidates on
one dev set can also make the reported performance optimistic.

## Dev evaluations

Each revision was written by hand after inspecting aggregate scores and
confusion matrices. No cell profiles, predictions, fitted coefficients, or
automated parameter searches were used. All reported evaluation outputs are
transcribed in `DEV_RESULTS.md`.

| Call | SHA-256 prefix | Macro-F1 | Accuracy | Main revision |
| --- | --- | ---: | ---: | --- |
| 1 | 48a5728b5820 | 0.8353 | 0.8950 | Initial capped marker model |
| 2 | 873cb7c17100 | 0.8807 | 0.9180 | Memory balance and naive-like Treg evidence |
| 3 | d2a31323ab00 | 0.9099 | 0.9295 | Stronger regulatory markers and CD8 evidence |
| 4 | 94053157ebb3 | 0.9054 | 0.9262 | More LEF1/MAL and altered memory weights |
| 5 | 00d511d69ffa | 0.8868 | 0.9163 | Higher S100A4/LEF1 caps and changed biases |
| **6** | **f467b3cfd1fe** | **0.9149** | **0.9327** | **Return to call 3; more specific Treg evidence and lambda B-cell markers; selected** |
| 7 | c9897bf453e1 | 0.9116 | 0.9311 | Stronger IKZF2/RTKN2-related evidence |
| 8 | ce3b17ccd79a | 0.9024 | 0.9270 | Return to call 6; more memory IL32 evidence |
| 9 | bd985fb197b4 | 0.9095 | 0.9270 | Return to call 6; PASK/LDHB naive evidence |
| 10 | bc3bdcc1d058 | 0.9141 | 0.9319 | Return to call 6; altered CD8/NK specificity |

## Selected model results

| Class | Recall | Precision | F1 |
| --- | ---: | ---: | ---: |
| B_cell | 1.000 | 1.000 | 1.000 |
| CD14_monocyte | 0.997 | 0.991 | 0.994 |
| NK_cell | 0.985 | 0.965 | 0.974 |
| CD4_memory_T | 0.852 | 0.875 | 0.863 |
| CD8_naive_T | 0.918 | 0.947 | 0.933 |
| CD4_naive_T | 0.868 | 0.859 | 0.863 |
| Treg | 0.786 | 0.767 | 0.776 |

Confusion matrix: rows are true classes and columns are predictions, both in
`classes.txt` order.

```text
                   B   Mono   NK  CD4mem CD8naive CD4naive Treg
B_cell           123     0     0     0     0     0     0
CD14_monocyte      0   327     1     0     0     0     0
NK_cell            0     2   191     0     1     0     0
CD4_memory_T       0     1     1   196     0    23     9
CD8_naive_T        0     0     2     4    90     2     0
CD4_naive_T        0     0     3    20     3   177     1
Treg               0     0     0     4     1     4    33
```

The final restored file passes `python3 check.py`; its reported hash matches
evaluation 6. This check validates construction, dimensions, numerical values,
and execution on synthetic inputs, not additional real cells.
