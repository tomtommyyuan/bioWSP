# Final model: hand-set linear score for knockout death before E9.5

`weights.py` holds a linear model with no hidden layer. Only the `before_e9_5` logit carries weights, so the
score is `w · x` with no bias:

| input | weight | reason |
|---|---|---|
| avana_crispr_mean | -1.00 | Genes the cell needs to survive (ribosome, spliceosome, replication, Pol II, proteasome) are also needed by every cell of the early embryo, so their knockouts die around implantation or gastrulation. This is the strongest prior. |
| log1p_paralogues_30aa | -0.50 | Paralogues can partly cover for a lost gene, which pushes the defect later. Families of developmental regulators and signalling genes are large. |
| log1p_tpm_transformed_fibroblasts | +0.30 | High expression in proliferating cells points to housekeeping roles. |
| log1p_tpm_brain_cortex | -0.30 | High expression in adult cortex points to tissue-specific or neural genes, whose knockouts tend to die in mid or late gestation. |
| log1p_tpm_testis | +0.15 | Germline tissue is rich in cell-cycle and housekeeping transcripts. |
| log1p_tpm_ovary | +0.10 | Same reasoning as testis, given less weight. |
| log1p_transcript_length_max | -0.10 | Long transcripts are typical of large signalling, adhesion and neuronal genes, which suggests a later window. |
| measurement masks | 0 | Missing values are already filled with the training median. |

Nothing was fitted. Every weight comes from the biology described above, and the dev set was scored only once.

## Dev result (1 of 10 evaluations used)
AUROC 0.9325, AUPRC 0.9270, accuracy 0.845, sensitivity 0.833, specificity 0.857, predicted early 49.3%
(71 genes: 36 early, 35 later).

I kept this first version as the final model. With only 71 dev genes, adjusting the weights to fit them would
mostly fit noise, and the hidden test families share nothing with the dev families.
