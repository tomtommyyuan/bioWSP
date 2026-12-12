# Hand-set model: early (before E9.5) vs later embryonic lethality

**Model:** a linear score with one hidden ReLU unit. Score = logit(before_e9_5) − logit(later_window). No weights were fitted. Every number was chosen by hand.

| input | weight on score | reason |
|---|---|---|
| `avana_crispr_mean` | −1.0, plus 0.4·relu(−avana − 1) | Genes that kill before E9.5 (around gastrulation and peri-implantation) are mostly core cell-essential machinery: ribosome, spliceosome, DNA replication, proteasome, transcription. Cutting these genes stops cell lines from growing. The hidden unit gives an extra boost to the strongly essential tail. |
| `log1p_tpm_transformed_fibroblasts` | +0.30 | High expression in a proliferating cell type is typical of housekeeping genes. |
| `log1p_tpm_testis` | +0.20 | Testis is very proliferative and broadly expresses housekeeping and cell-cycle genes. |
| `log1p_tpm_ovary` | +0.05 | Weak, same idea as the two above. |
| `log1p_tpm_brain_cortex` | −0.30 | Genes with a neural or tissue-specific bias tend to cause later organogenesis defects (heart, brain, liver, placenta) and not early arrest. |
| `log1p_paralogues_30aa` | −0.30 | Paralogs can partly compensate, which delays the phenotype. Developmental regulator families (TFs, signalling) also have many paralogs. |
| `log1p_transcript_length_max` | −0.10 | Long transcripts are enriched for signalling and developmental regulators, which tend to die later. |
| masks | 0 | Missing values were filled with the training median, so a missing value contributes nothing. |

The bias centres the typical training gene near 0, matching the roughly 48% early-death rate.

**Why I expect it to work:** among lethal knockouts, how early the embryo dies is known to track how essential the gene is to the cell. Cell-essential genes cause pre-gastrulation or peri-implantation lethality, while developmental-pathway genes cause mid- or late-gestation lethality. The DepMap essentiality score is the most direct proxy for that here, so it carries the most weight. The expression and paralog terms are smaller corrections in the same direction. I didn't test the model on any real data, so how well it performs is unknown until the hidden test.
