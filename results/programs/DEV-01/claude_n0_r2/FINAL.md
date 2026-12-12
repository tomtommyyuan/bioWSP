# Final model

A near-linear, hand-weighted score (no training). score = logit[before_e9_5] − logit[later_window]:

| input | weight | reason |
|---|---|---|
| avana_crispr_mean | −1.0, plus a hinge that adds +0.6·relu(−avana − 1) to the score | cell-essential genes (ribosome, spliceosome, replication, proteasome, mitosis) fail at the first cell divisions, so the embryo dies around implantation or gastrulation; strongly essential genes get extra weight |
| fibroblast TPM | +0.30 | high expression in proliferating cells points to a housekeeping gene |
| testis TPM | +0.15 | testis expresses many cell-cycle and RNA-processing genes at high levels |
| ovary TPM | +0.05 | weak sign of broad expression |
| cortex TPM | −0.25 | genes expressed mostly in neural tissue (once overall expression is accounted for) tend to cause later, organ-specific deaths |
| paralogues | −0.30 | paralogues can partly stand in for the lost gene, which delays the phenotype |
| max transcript length | −0.20 | long genes are often developmental regulators, signalling or adhesion genes, which act in mid or late gestation; core machinery genes are short |
| masks, bias | 0 | no clear biology behind them; the classes are close to balanced |

## Why I expect it to work
Every gene in the comparison kills the homozygote, so the model only has to decide when. Losing a core cellular function stops development almost straight away. Losing a developmental or tissue-specific function shows up once the organ that needs it forms. The CRISPR essentiality score measures cellular essentiality directly, so it gets the biggest weight. The expression, paralogue and length inputs separate housekeeping genes from developmental ones.

## Checks
`python3 check.py` passed: the shapes are right and a hidden layer of size 1 was found. On 100 random synthetic inputs (not real data), the model called 55 early and 45 later. I have not seen any real data, so I can't say how accurately it will rank the hidden test genes.
