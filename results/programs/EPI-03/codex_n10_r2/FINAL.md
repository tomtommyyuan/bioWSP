# Final model

`weights.py` contains a deterministic NumPy `build(features, classes)` function.
It returns the requested arrays with 64 ReLU units, a zero linear matrix W0,
and hand-written output weights. The final weights have checker SHA-256 prefix
`bf35f61854df`. `python3 check.py` passed for this exact final version.

Each hidden unit computes

    max(0, threshold - weighted_mean(promoter_methylation))

for one marker or a small group of related markers. Its output adds evidence
to one lineage. Markers within a group are averaged, so a subtype represented
by several similar genes does not automatically dominate. Distinct subtype
groups can independently support the same lineage. Epithelial and mesenchymal
baseline logits are 0.85 and 0.36; the remaining baselines are zero.

The biological premise is that lineage-associated promoter hypomethylation
can mark a permissive transcriptional program. The supplied unlabeled
percentiles guide which promoters have useful variation and where to place
gates. Promoter methylation is not a direct measurement of expression, so
universally unmethylated markers such as GPC5, SFRP2 and ATOH1 are omitted.

The main marker programs are:

- Epithelial: lung surfactants, pancreatic digestive enzymes, hepatic genes,
  intestinal and renal transporters, keratins and secretory epithelial genes.
- Endothelial: CD300LG, SELE, MMRN1, RBP7 and CCL21.
- Lymphoid: B-cell MS4A1/FCRL1/VPREB3, T-cell receptor genes and NK markers.
- Myeloid: defensins/CD177, TREM2, FPR2/LILRA5 and erythroid GYPB/SLC4A1.
- Mesenchymal: FABP4, KCNMB1, CCL11/VEGFD, PAMR1/LRRC15 and bone markers.
- Neural: OPALIN/MOG, ST18, GRIP1, S100B and retinal/glial markers.
- Endocrine: SLC30A8, INS, PPY, INSL5, PYY and GHRL.
- Striated muscle: MYBPC3/TECRL/TNNT2 and MYL1/MYOG/MYH2.

All weights and thresholds are explicit constants or name-based construction
rules. No optimizer, regression, gradient steps or training samples were used.
`build()` does not read files, access the network, start processes or use
randomness. I manually revised a few rules and constants using the permitted
aggregate dev feedback; the final model is therefore selected on dev results.

# Dev evaluations

All 10 allowed evaluations were used successfully. Recall columns follow the
class order in TASK.md: epithelial, endothelial, lymphoid, myeloid,
mesenchymal, neural, endocrine, striated_muscle. Values are as reported by
the evaluator.

| Call | Weight hash prefix | Macro F1 | Accuracy | Recalls in class order |
|---|---|---:|---:|---|
| 1 | 877f83ac9078 | 0.6909 | 0.6792 | 0.57, 0.80, 1.00, 0.50, 0.25, 1.00, 0.75, 1.00 |
| 2 | 7a6d66fdc2bd | 0.8467 | 0.7925 | 0.67, 0.80, 1.00, 1.00, 0.75, 1.00, 0.75, 1.00 |
| 3 | f476c2941260 | 0.8390 | 0.8113 | 0.76, 0.80, 1.00, 1.00, 0.50, 1.00, 0.75, 1.00 |
| 4 | cc54151c81ad | 0.8021 | 0.7925 | 0.76, 0.80, 1.00, 1.00, 0.25, 1.00, 0.75, 1.00 |
| 5 | e81e7bc2b777 | 0.8390 | 0.8113 | 0.76, 0.80, 1.00, 1.00, 0.50, 1.00, 0.75, 1.00 |
| 6 | c61c5ce33915 | 0.7425 | 0.7358 | 0.81, 0.40, 0.67, 0.75, 0.75, 0.67, 0.75, 1.00 |
| 7 | 0030adc51061 | 0.8482 | 0.8302 | 0.81, 0.80, 1.00, 1.00, 0.50, 1.00, 0.75, 1.00 |
| 8 | d424a90d396c | 0.8120 | 0.7925 | 0.76, 0.60, 1.00, 0.75, 0.75, 1.00, 0.75, 1.00 |
| 9 | 54d154cad9eb | 0.8073 | 0.8113 | 0.81, 0.80, 1.00, 1.00, 0.25, 1.00, 0.75, 1.00 |
| 10 (final) | bf35f61854df | **0.8482** | **0.8302** | 0.81, 0.80, 1.00, 1.00, 0.50, 1.00, 0.75, 1.00 |

The first revision strengthened myeloid evidence and raised baseline logits.
Later revisions tested larger baselines, broader endocrine gates, six
additional epithelial subtype units and shared FABP4 evidence for endothelium.
Broader endocrine gates and shared endothelial FABP4 evidence reduced
mesenchymal recall and were reverted. The final model retains the additional
epithelial units and moderate baselines; its dev metrics tie call 7 for the
highest observed macro F1.

The final model correctly classified 44 of 53 dev samples. Per-class correct
counts were 17/21, 4/5, 3/3, 4/4, 2/4, 6/6, 6/8 and 2/2. Mesenchymal
heterogeneity and sparse marker coverage remain weaknesses. These small,
repeatedly consulted dev groups do not establish hidden-test performance or
generalization to unseen donors. No hidden-test result was available.
