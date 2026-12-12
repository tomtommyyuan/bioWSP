# Handwritten methylation lineage classifier

The final model is `weights.py`, candidate 8, with source SHA-256 prefix
`04f5f9412e9b`. It achieved **0.7578 macro F1** and **0.7358 accuracy** on the
53-sample dev set (39 correct). All 10 permitted dev evaluations were used.
Candidate 9 tied this score; candidate 8 retains the more conservative
gut-endocrine weights. The final model restores candidate 8 exactly.

## Model and biological rationale

`build(features, classes)` returns deterministic NumPy arrays for the requested
architecture: zero `W0`, an epithelial fallback bias of 0.20, and a single hidden
layer with 63 units. It performs no file access, network access, process creation,
training, or fitting. Feature and class positions are resolved by name.

For a selected promoter, demethylation evidence is
`(median - methylation) / max(0.25, median - first_percentile)`.
The medians and first percentiles are constants transcribed from the unlabeled
table in `TASK.md`. The scale floor avoids magnifying tiny changes in promoters
that are nearly always unmethylated. Many such promoters, along with markers for
unrepresented cell types, contribute no weight.

Forty-nine biological marker groups supply positive evidence after a manually
chosen threshold. Groups represent alternative cell subtypes within each broad
lineage, so a sample need not activate every subtype's markers. Examples include:

- Epithelial: surfactants, pancreatic digestive enzymes, hepatic genes, renal
  transporters, intestinal markers, and keratinocyte markers.
- Endothelial: SELE, MMRN1, and CD300LG/RBP7.
- Lymphoid: MS4A1/FCRL1/VPREB3, T-cell receptor genes, and NCR1/FGFBP2/SH2D1B.
- Myeloid: defensins/CD177, TREM2/FPR2/LILRA5, microglial, erythroid, and other
  myeloid subtype markers.
- Mesenchymal: FABP4, KCNMB1, independent CCL11 and VEGFD signals, and IBSP/MEPE.
- Neural: OPALIN/MOG/ST18, GRIP1/OR14I1/MCHR2, and supportive glial markers.
- Endocrine: SLC30A8, INS, INSL5/PYY, and GHRL.
- Striated muscle: MYBPC3/TECRL/TNNT2 and MYL1/MYH2/MYOG.

Fourteen additional ReLU units cap selected epithelial group contributions at
0.65 times their evidence strength. This limits extreme contributions from a
single group in the lineage with the largest marker collection. Coherent organ
signatures receive greater weight than weaker epithelial associations.

The biological premise is that activity of some lineage-specific genes is
associated with promoter demethylation. Expression specificity alone does not
guarantee useful promoter methylation; the supplied variability summaries help
exclude uninformative markers. All groupings, thresholds, strengths, and caps
were written by hand. Development used only aggregate scores, with no access to
real sample inputs or sample-level predictions.

## Development results

| Evaluation | Macro F1 | Accuracy | Main change |
|---|---:|---:|---|
| 1 | 0.6032 | 0.6226 | Initial subtype rules |
| 2 | 0.7141 | 0.6792 | Epithelial caps and revised minority-lineage rules |
| 3 | 0.7493 | 0.7358 | Stronger coherent epithelial signatures |
| 4 | 0.7037 | 0.6792 | Stronger endothelial, lymphoid, and mesenchymal evidence |
| 5 | 0.7098 | 0.6981 | Separate CD177/hormone rules; weaker neuronal rule |
| 6 | 0.7064 | 0.7170 | Candidate 5 with panel-wide methylation correction |
| 7 | 0.7493 | 0.7358 | Candidate 3 with correction restricted to endothelial |
| **8** | **0.7578** | **0.7358** | **Independent fibroblast markers; final selection** |
| 9 | 0.7578 | 0.7358 | Stronger gut-endocrine evidence |
| 10 | 0.7470 | 0.7358 | Larger epithelial fallback bias |

Final model recall, as rounded by the evaluator:

| Lineage | Recall |
|---|---:|
| epithelial | 0.67 |
| endothelial | 0.80 |
| lymphoid | 0.67 |
| myeloid | 0.75 |
| mesenchymal | 0.50 |
| neural | 1.00 |
| endocrine | 0.75 |
| striated_muscle | 1.00 |

`dev_history.md` records every evaluation's class recalls and a sandbox snapshot
issue during development. `inspect_synthetic.py` provides hand-constructed marker
diagnostics without fitting. Validation uses the supplied `python3 check.py`.
The final restored model passed that check with 63 hidden units, 151 nonzero
`W1` entries, and the matching source hash `04f5f9412e9b`.

The dev set guided manual candidate selection, so these scores are selection
results, not an independent test estimate. Hidden-test performance is unknown.
The task's proxy grouping and transductive coverage-QC limitations still apply;
the results do not establish generalization to unseen donors.
