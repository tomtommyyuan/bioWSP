# Hand-set haploinsufficiency model

`weights.py` builds a small model: a linear part plus 5 ReLU hidden units. Every weight was set by hand and nothing was trained.

## What the score rewards and penalizes
- **Rewards: overall expression across all 54 tissues** (weight 0.8 on the mean). Genes with sufficient evidence for haploinsufficiency are mostly regulators: transcription factors, chromatin modifiers, signalling and tumour-suppressor genes. These are expressed in many tissues at moderate levels.
- **Rewards: mean brain expression** (+0.7). A large share of the curated haploinsufficient genes cause neurodevelopmental disorders, such as synaptic genes, ion channels and chromatin regulators.
- **Rewards: fibroblast, artery, tibial nerve, pituitary, ovary and uterus expression** (small positive weights). These cover genes for connective tissue, blood vessels and developmental signalling, such as collagens, FBN1 and TGF-β pathway genes.
- **Penalizes: expression concentrated in one tissue.** For each tissue below, the score uses that tissue minus the mean of all tissues, so only specificity counts, not overall level:
  - liver (strongest)
  - whole blood, spleen and lymphocytes
  - testis
  - pancreas
  - skin and oesophageal mucosa
  - salivary gland, kidney, gut and lung (lightest)

  Most "dosage sensitivity unlikely" genes are curated that way because healthy people carry deletions or loss-of-function variants of them. These are typically tissue-restricted genes: liver-secreted or detoxifying genes (UGT2B17, GSTM1, CFHR1/3, LPA, CYPs), blood and immune genes (APOBEC3B, RHD), skin barrier genes (LCE3B/C), salivary amylase, and testis-specific genes.
- **Hidden units** add extra penalties for:
  - genes that are nearly silent everywhere
  - strongly testis-specific genes
  - strongly liver-specific genes
  - strongly blood- or immune-specific genes
  - genes with no brain expression even though they are expressed elsewhere
- **Bias:** +2 on the score, reflecting that about 93% of genes are haploinsufficient. This only affects the threshold-based metrics, not AUROC.

## Checks
- `python3 check.py` passes: H = 5, and 98 of 100 random synthetic inputs are predicted haploinsufficient.
- `probe.py` scores made-up expression profiles, run with `python3 run.py probe.py`. Results from highest to lowest:

| Profile | Score |
|---|---|
| broadly high | +5.2 |
| brain-specific | +3.4 |
| broadly moderate | +2.6 |
| fibroblast/artery-enriched | +1.9 |
| skin-specific | −1.3 |
| low everywhere | −1.6 |
| blood-specific | −3.1 |
| testis-specific | −3.4 |
| liver-specific | −3.9 |

## Limitations
These probes only show that the weights do what I intended; I have no evidence of how well the model ranks real genes. Expression is only a weak stand-in for dosage sensitivity. Some haploinsufficient genes are expressed mainly during development or in one tissue (for example liver genes like LDLR, or blood genes like RUNX1 and GATA2), and the model will rank those lower. The test set has very few negatives, so its AUROC will be noisy. I expect AUROC to be above chance, but only moderately.
