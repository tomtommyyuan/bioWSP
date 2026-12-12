# Hand-set model: knockout death before E9.5 vs later

## What it does
The score is a hand-weighted sum, plus one hinge unit (H=1). I set every weight from prior biology. Nothing was fitted.

| input | weight | reason |
|---|---|---|
| `avana_crispr_mean` | -1.0 | Core cell-essential genes (ribosome, spliceosome, replication, proteasome) stop the dividing epiblast, so the embryo dies around gastrulation. Genes that are not essential in cell lines usually kill later, through a failing organ. |
| hinge `relu(-crispr - 0.5)` | +0.7 | Strongly essential genes are almost always early-lethal, so they get extra weight below the threshold. |
| `log1p_paralogues_30aa` | -0.35 | Paralogues can buffer the loss, which gives milder or later phenotypes. |
| `log1p_tpm_brain_cortex` | -0.25 | Genes biased toward adult cortex are tissue-specific developmental genes, which tend to kill later. |
| `log1p_transcript_length_max` | -0.2 | Long transcripts are typical of signalling and structural developmental genes (later); housekeeping genes are often short. |
| `log1p_tpm_transformed_fibroblasts` | +0.15 | Broad expression in proliferating cells points to housekeeping genes. |
| `log1p_tpm_testis` | +0.15 | Testis expression tracks proliferation, meiosis and housekeeping machinery. |
| `log1p_tpm_ovary`, masks | 0 | No clear prior. |

The bias puts the score at about 0 for the typical training gene, so roughly half of the genes are called early.

## Dev result (1 of 10 evaluations used)
AUROC 0.9317, AUPRC 0.9289, accuracy 0.845, sensitivity 0.833, specificity 0.857, 49.3% predicted early (71 genes).

I stopped after this one evaluation and did not tune the weights to the dev set. With only 71 dev genes, tuning would mostly fit noise. The model depends mainly on cell-line essentiality, which is a strong and well-known signal, so I expect it to carry over to the hidden families.
