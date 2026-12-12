# Hand-written promoter methylation classifier

`weights.py` implements `build(features, classes)` and returns the five NumPy
arrays for the specified model. It uses **49 manually defined marker groups,
64 hidden ReLU units, and 113 of the 212 promoters**. All parameters were fixed
before running the checks. There was no training, optimization, or access to
sample measurements or labels.

For each selected promoter, the model measures demethylation relative to its
supplied training median:

```
d_gene = (median - methylation) / max(median - first_percentile, 0.30)
```

The reference percentiles are transcribed directly from `TASK.md`. The scale
floor prevents small absolute changes at nearly invariant promoters from
becoming large signals. Most nearly constitutively unmethylated genes, including
GPC5, SFRP2, HBM, CBLN2, ATOH1, and SCRT2, are excluded altogether.

Each group averages its marker contrasts using hand-written relative weights.
It contributes evidence only when that average exceeds a fixed threshold,
usually 0.35; most epithelial groups use 0.40. Evidence increases linearly above
the threshold. Fifteen groups use a second ReLU to cap their contribution when
the average contrast reaches one. These caps principally limit groups with
relatively high methylation even at the supplied first percentile. Other groups
remain uncapped. Groups using the same lineage add their evidence, allowing
different cell subtypes to support a common class.

`W0` is zero. The hidden layer implements these rules exactly. The only nonzero
class bias is a small epithelial fallback of 0.12. The model does not use
frequency-proportional class priors; rare lineages receive strengths comparable
to or greater than individual epithelial groups, consistent with the macro-F1
objective. Its logits are evidence scores, not calibrated probabilities.

| Lineage | Main biological evidence |
|---|---|
| Epithelial | Separate lung, liver, acinar, intestinal, renal, skin, ciliated, and glandular programs; examples include SFTPC/SFTPA1/SFTPA2, CYP8B1/CCL16, AMY2A/CELA2B/CELA3A, and KPRP/LIPN. |
| Endothelial | Separate SELE, CD300LG, and MMRN1/CCL21 groups accommodate different vascular beds. |
| Lymphoid | Independent MS4A1/FCRL1/VPREB3, T-cell receptor, and NCR1/FGFBP2/SH2D1B groups support B, T, and NK cells. |
| Myeloid | FPR2/LILRA5, granulocyte defensins, TREM2, P2RY12/SMIM35, antigen-presenting programs, and GYPB/SLC4A1 cover distinct myeloid populations, including erythroid progenitors. |
| Mesenchymal | FABP4, CCL11/VEGFD, KCNMB1, and bone-matrix markers provide separate adipocyte, fibroblast, smooth-muscle, and osteoblast evidence. |
| Neural | GRIP1-centered synaptic evidence, weaker receptor evidence, OPALIN/MOG/ST18, and supporting S100B. |
| Endocrine | SLC30A8, INS/PPY, INSL5/PYY/LCN15, and weaker GHRL evidence. Insulin demethylation is not required for an endocrine call. |
| Striated muscle | Separate MYBPC3/TECRL/TNNT2 and MYH2/MYL1/MYOG programs for cardiac and skeletal muscle. |

Shared biology is handled explicitly. FABP4 supports both mesenchymal and
endothelial scores, with stronger vascular markers resolving endothelial
profiles. TRAF1 provides weak evidence to both immune lineages. CD177 has only a
small weight within the granulocyte group because it is also associated with
intestinal epithelium. Microglial markers support myeloid, and KCNMB1 supports
mesenchymal, matching the requested lineage definitions.

The expected useful signal is that lineage-restricted promoters can be less
methylated in the cells that use them. Requiring coordinated changes within
many groups reduces dependence on one imperfect expression marker. Thresholds
also avoid penalizing a lineage simply because its other subtypes' markers are
inactive. The main uncertainties are whether each canonical promoter actually
tracks lineage and whether these hand-chosen thresholds transfer to held-out
samples. Neuronal and non-beta endocrine coverage is particularly limited by
the available variable promoters.

Validation completed successfully:

- `python3 check.py`: accepted all shapes and values, including the 64-unit
  hidden layer, and evaluated random synthetic inputs.
- `python3 run.py verify_model.py`: verified all 113 copied reference pairs;
  checked 25 qualitative synthetic profiles spanning all eight lineages;
  confirmed deterministic builds, feature/class ordering invariance, and zero
  influence from selected excluded promoters.

The synthetic profiles are behavioral checks, not evidence of predictive
accuracy. No macro F1, accuracy, or recall on real samples is available, and no
weights were adjusted using these checks. Any eventual hidden-test result has
the task's stated scope: descriptive proxy-group holdout with cohort-wide
coverage selection, not established generalization to unseen donors.
