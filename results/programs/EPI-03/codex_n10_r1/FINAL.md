# Final hand-written classifier

`weights.py` defines the deterministic NumPy function `build(features, classes)`.
It returns `W0`, `b`, `W1`, `b1`, and `W2` for the specified architecture, with
51 hidden ReLU units. The direct linear matrix `W0` is zero. The final model is
the exact candidate scored in evaluation 9, with SHA-256 prefix `2e4c711bc08c`.

Each hidden unit represents a biological subtype or marker program. It averages
promoter hypomethylation relative to the marginal training medians printed in
`TASK.md`, scales by the median-to-first-percentile difference with a fixed
minimum range, subtracts a hand-set threshold, and clips negative evidence to
zero. Fixed positive output weights sum these subtype signals into lineage
scores. Epithelial cells receive a baseline score of 1.5 because the class spans
many organs and the panel has no universal epithelial marker.

The main marker programs are:

| Lineage | Representative promoter evidence |
|---|---|
| Epithelial | Surfactants, pancreatic digestive enzymes, hepatocyte genes, intestinal transporters, keratinocyte genes |
| Endothelial | CD300LG, SELE, MMRN1; RBP7 and venular/lymphatic support |
| Lymphoid | MS4A1/FCRL1/VPREB3, T-cell receptor genes, NCR1/FGFBP2, TRAF1 |
| Myeloid | FPR2/LILRA5, defensins, TREM2, dendritic and erythroid programs |
| Mesenchymal | KCNMB1, CCL11/VEGFD, FABP4, PAMR1/LRRC15 |
| Neural | GRIP1, OPALIN/MOG/ST18, S100B |
| Endocrine | SLC30A8, INS, INSL5/PYY, GHRL |
| Striated muscle | MYBPC3/TECRL/TNNT2 and MYL1/MYH2/MYOG |

This should work when active lineage programs have relatively unmethylated
promoters. Separate subtype units allow, for example, B cells, T cells, and NK
cells to support the same class without requiring all their markers together.
Promoters that are nearly invariant and unmethylated in the supplied summaries
are generally excluded: expression specificity alone does not guarantee useful
promoter methylation. Range floors limit amplification of small differences.

All coefficients and biological associations were specified manually. The
provided unlabeled summaries supply the reference constants. Development scores
guided manual revisions and final candidate selection; no optimizer, regression,
gradient steps, or fitting to synthetic samples was used. The builder performs
no file access, networking, or process creation. No cohort input vectors or
sample-level predictions were accessed.

## Development evaluations

All 10 allowed calls were used. Recalls below are exactly the rounded values
reported by the evaluator. Columns follow the class order in `classes.txt`.

| Call | Macro F1 | Accuracy | Epithelial | Endothelial | Lymphoid | Myeloid | Mesenchymal | Neural | Endocrine | Striated muscle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.6404 | 0.6415 | 0.62 | 0.00 | 0.67 | 1.00 | 0.25 | 1.00 | 0.75 | 1.00 |
| 2 | 0.6805 | 0.6604 | 0.57 | 0.60 | 0.33 | 1.00 | 0.25 | 1.00 | 0.75 | 1.00 |
| 3 | 0.6652 | 0.6792 | 0.71 | 0.20 | 1.00 | 0.25 | 0.50 | 1.00 | 0.75 | 1.00 |
| 4 | 0.7713 | 0.7358 | 0.67 | 0.60 | 0.67 | 1.00 | 0.50 | 1.00 | 0.75 | 1.00 |
| 5 | 0.7594 | 0.6981 | 0.52 | 0.80 | 0.67 | 1.00 | 0.50 | 1.00 | 0.75 | 1.00 |
| 6 | 0.7380 | 0.7358 | 0.71 | 0.80 | 0.33 | 1.00 | 0.25 | 1.00 | 0.75 | 1.00 |
| 7 | 0.7014 | 0.6981 | 0.67 | 0.80 | 0.33 | 0.75 | 0.25 | 1.00 | 0.75 | 1.00 |
| 8 | 0.7725 | 0.7170 | 0.57 | 0.80 | 1.00 | 1.00 | 0.25 | 1.00 | 0.75 | 1.00 |
| **9 (selected)** | **0.7989** | **0.7547** | **0.67** | **0.80** | **1.00** | **1.00** | **0.25** | **1.00** | **0.75** | **1.00** |
| 10 | 0.7092 | 0.6792 | 0.62 | 0.60 | 1.00 | 0.50 | 0.50 | 1.00 | 0.75 | 0.50 |

The selected model correctly classified 40 of 53 development samples. Its main
weakness is mesenchymal recall (1 of 4), followed by epithelial recall (14 of 21).
The last trial increased stromal sensitivity but reduced overall macro F1, so
evaluation 9 was restored.

## Validation and limits

`python3 check.py` validates the final arrays and synthetic execution.
`python3 run.py verify_model.py` checks deterministic construction, invariance to
feature/class reordering, and 15 manually constructed subtype examples spanning
all eight classes. These examples are behavioral checks, not performance data.

Development performance influenced model selection and is not an independent
estimate of final accuracy. Rare-class denominators are small. Promoter
methylation is an imperfect proxy for gene expression, and shared programs can
confuse related lineages. No hidden-test score was observed. The cohort uses
proxy-held-out groups with unverified donor identity, and promoter eligibility
uses transductive coverage QC; these results do not establish generalization to
unseen donors or independently selected input panels.
