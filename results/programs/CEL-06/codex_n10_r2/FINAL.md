The final model is in `weights.py`. It is the model from development evaluation
9, with SHA-256 prefix `c079a8856112`. Its development macro-F1 was **0.9798**
and accuracy was **0.9828** (1,660 correct predictions among 1,689 cells).
All 10 permitted development evaluations were used. Evaluation 10 was worse,
so its changes were reverted; the final `python3 check.py` confirmed the
restored model's hash and passed shape, numerical, and synthetic-input checks.

`build(features, classes)` returns deterministic NumPy arrays for the specified
residual model. `W0` has shape `(8, 20125)` and 175 nonzero entries. The hidden
layer has 25 units, within the 64-unit limit. The function uses only its input
names and explicitly written biological constants; it does not read files,
access the network, start processes, or train anything. Development feedback
was used to compare manual revisions, with no optimizer, regression, or
access to individual expression profiles.

The model combines several kinds of biological evidence:

- Alpha, beta, delta, and gamma cells receive their main evidence from GCG,
  INS, SST, and PPY, respectively. Supporting markers include TTR/GC/IRX2 for
  alpha, IAPP/G6PC2/PCSK1/ERO1B for beta, HHEX/RBP4 for delta, and PYY/ETV1/FAP
  for gamma. Hormone contributions have a small linear term plus a positive
  hinge above a hand-selected background threshold.
- CHGA, CHGB, SCG5, SCG3, CPE, and PCSK2 support endocrine identity. A soft
  penalty reduces all four endocrine logits when this shared secretory
  program is weak, reducing predictions driven by ambient hormone RNA.
- Acinar evidence combines 19 digestive-enzyme genes with SYCN, RBPJL,
  BHLHA15, PTF1A, and GP2. Each enzyme contributes only above an expression
  threshold of 2.0 in the supplied log-normalized units. The intracellular
  lineage markers provide evidence beyond abundant secreted enzyme RNA.
- Ductal evidence includes KRT19, KRT7, CFTR, SPP1, ANXA4, junctional genes,
  transporters, and ductal transcription factors.
- Endothelial evidence includes VWF, PECAM1, CDH5, CLDN5, PTPRB, TIE1, TEK,
  PLVAP, and other vascular markers. Specific vascular genes carry more
  weight than broadly expressed mesenchymal genes.
- Stellate evidence covers both collagen/matrix-producing activated cells
  and quiescent or mural-like cells, using collagens, DCN, LUM, PDGFRs, RBP1,
  LRAT, CYGB, and RGS5. A hidden unit caps the raw stromal panel score at 25
  so its many correlated matrix genes cannot accumulate unlimited evidence.

These marker programs should transfer to held-out cells from the described
pancreatic preparations because they reflect cell identity. Multiple markers
reduce sensitivity to dropout, while background thresholds reduce the effect
of abundant extracellular hormone and enzyme transcripts. The thresholds and
weights remain hand-specified approximations. Mixed profiles, low RNA content,
and acinar/ductal overlap remain plausible error sources. Hidden-test
performance has not been measured.

The development results, in evaluation order, were:

| Evaluation | Model hash prefix | Macro-F1 | Accuracy | Manual revision |
| --- | --- | ---: | ---: | --- |
| 1 | ae3c8ddf45e0 | 0.9394 | 0.9497 | Initial marker panels and hormone thresholds |
| 2 | 8bf7d4834dba | 0.9572 | 0.9639 | Reduce enzyme-panel scale; add endocrine support gate |
| 3 | 77a4938b010e | 0.9641 | 0.9698 | Increase structural-panel weights and gate threshold |
| 4 | 19177ec5ec63 | 0.9685 | 0.9751 | Threshold individual enzymes; remove REG contributions; strengthen acinar lineage markers |
| 5 | 98915125ee4c | 0.9661 | 0.9728 | Expand ductal/vascular panels; revise SST/PPY thresholds; strengthen endocrine gate |
| 6 | d52d922bbe4b | 0.9714 | 0.9769 | Soften endocrine gate and lower enzyme threshold |
| 7 | f67bbb4eaec0 | 0.9729 | 0.9769 | Add vascular markers and ductal-marker hinges |
| 8 | 5b8f006b478f | 0.9746 | 0.9799 | Strengthen beta/PPY support; remove ductal hinges; cap stromal score |
| **9, retained** | **c079a8856112** | **0.9798** | **0.9828** | Raise enzyme threshold; strengthen acinar lineage and vascular-specific evidence |
| 10 | e16d973dbc16 | 0.9778 | 0.9811 | Further acinar lineage emphasis and higher SST threshold; reverted |

The retained model's reported per-class development results were:

| Class | Recall | Precision | F1 |
| --- | ---: | ---: | ---: |
| alpha | 0.994 | 0.987 | 0.990 |
| beta | 0.990 | 0.990 | 0.990 |
| delta | 1.000 | 0.968 | 0.984 |
| gamma | 0.980 | 1.000 | 0.990 |
| acinar | 0.964 | 0.969 | 0.966 |
| ductal | 0.953 | 0.976 | 0.965 |
| endothelial | 0.980 | 0.961 | 0.970 |
| stellate | 0.978 | 0.989 | 0.983 |

Its confusion matrix follows. Rows are true classes and columns are predicted
classes, both in `classes.txt` order.

```text
                alpha beta delta gamma acinar ductal endothelial stellate
alpha             462    2     0     0      1      0           0        0
beta                2  500     2     0      0      0           1        0
delta               0    0   120     0      0      0           0        0
gamma               1    0     0    50      0      0           0        0
acinar              0    0     0     0    185      5           1        1
ductal              1    2     2     0      5    205           0        0
endothelial         0    1     0     0      0      0          49        0
stellate            2    0     0     0      0      0           0       89
```

The reported metrics above are development results used during manual model
selection, not an independent estimate of hidden-test performance.
