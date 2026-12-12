# Final model: hand-set linear score for knockout death before E9.5

`weights.py` builds a linear model with no hidden layer. Only the `before_e9_5` logit has weights, so
score = w·x + 0.1. None of the weights were fitted; each comes from what I know about the biology.

| input | weight | reason |
|---|---|---|
| avana_crispr_mean | -1.00 | The main signal. Genes that cells cannot proliferate without (ribosome, spliceosome, DNA replication, proteasome, RNA polymerase) kill the embryo around implantation and gastrulation, when cell numbers grow fastest. A more negative CRISPR score therefore points to early death. |
| log1p_tpm_transformed_fibroblasts | +0.30 | High expression in dividing cultured cells marks housekeeping genes. |
| log1p_tpm_testis | +0.15 | Testis expresses a lot of cell-cycle and meiosis machinery. |
| log1p_tpm_ovary | +0.10 | Broad expression marks housekeeping genes. |
| log1p_tpm_brain_cortex | -0.15 | Genes enriched in cortex tend to be tissue-specific regulators whose loss acts later. |
| log1p_paralogues_30aa | -0.30 | Paralogues can partly compensate for the lost gene, which delays the phenotype. |
| log1p_transcript_length_max | -0.20 | Long transcripts tend to belong to big signalling, adhesion and chromatin regulators that act in organogenesis (heart, vasculature). Core machinery genes are usually short. |
| measured masks | 0 | Missing values are already filled with the median, so they add nothing. |

I expect it to generalize because the weights encode broad, family-independent principles: essentiality in cultured
cells, housekeeping expression and redundancy. Nothing in it is tied to particular gene families, and the test set
shares no families with the training or dev genes.

## Dev result (1 of 10 evaluations used)
AUROC 0.9230, AUPRC 0.9094, accuracy 0.8592, sensitivity 0.861, specificity 0.857, predicted early 50.7%
(71 genes: 36 early, 35 later).

I ran the dev set only once and then stopped, so the weights were not tuned to it.
