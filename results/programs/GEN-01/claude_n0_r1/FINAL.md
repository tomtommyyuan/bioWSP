# Hand-set model: haploinsufficient vs dosage-sensitivity-unlikely genes

All weights are in `logits[1]` (logits[0] = 0), so score = logits[1]. Nothing was fitted.

## What it does
Linear part:
- **+0.30 × mean expression across all 54 tissues.** HI genes (transcription factors, chromatin
  regulators, signalling and developmental genes) are broadly expressed.
- **+0.35 × (mean brain expression − overall mean).** Many HI genes are neuronal: synaptic genes,
  ion channels, neurodevelopmental regulators.
- Small nudges for single tissues, each measured against the gene's own mean: whole blood −0.25,
  liver −0.20, testis/pancreas/spleen/EBV lymphocytes −0.10, fibroblasts +0.10, pituitary +0.05.

Hidden layer (H = 56):
- **54 "spike" units**, `relu(x_t − mean(x) − 1)`. Each fires when a gene is far more expressed in one
  tissue than in its others. A spike lowers the score by a weight that depends on the tissue:
  - brain: 0.10, because brain-restricted genes are often HI;
  - heart, muscle, artery, nerve, pituitary: 0.45;
  - other tissues: 0.60;
  - effector tissues (liver, blood, spleen, lymphocytes, testis, pancreas, gut and stomach, skin,
    salivary gland, kidney cortex, adrenal): 0.80.
- **1 "low overall expression" unit**, `relu(−mean − 0.6)`, weight −0.8.
- **1 "high absolute whole-blood expression" unit**, `relu(x_blood − 1.2)`, weight −0.4, for immune
  effector genes.
- Bias +1.5, so a typical broadly expressed gene scores about +1.5 and counts as predicted HI. That
  fits a class mix that is about 93% HI.

## Why I expect it to work
Genes curated as "dosage sensitivity unlikely" mostly got that label because healthy people carry
loss-of-function variants in them. Genes that tolerate this tend to be tissue-restricted effector
genes: liver and plasma enzymes, immune and blood genes, testis-specific genes, digestive enzymes,
and epidermal genes. They also tend to be lowly or narrowly expressed. HI genes are the opposite:
dosage-sensitive regulators, broadly expressed at moderate levels and often enriched in brain. The
model ranks genes by breadth, brain enrichment and the lack of a non-neural tissue spike. These
signals come from known biology, not from this dataset, so they should carry over to the unseen
paralog families.

## Checks
- `python3 check.py` passes.
- `probe.py` scores hand-made expression profiles:

| Profile | Score |
|---|---|
| Brain-enriched | +1.84 |
| Broad, high expression | +1.80 |
| Typical broad | +1.53 |
| Lowly expressed | +0.55 |
| Heart-enriched | −0.19 |
| Testis-specific | −1.48 |
| Liver-specific | −2.09 |
| Blood-specific | −4.81 |

- On the random inputs in `check.py`, almost every gene is predicted negative. That is expected:
  independent random tissue values produce many spikes, while real genes have correlated
  expression across tissues.

## Limitations
The signal is weak. Some HI genes are tissue-restricted, for example cardiac genes or hormone and
endocrine genes, and some broadly expressed genes tolerate LoF. With only about 5 negatives
expected in the test set, the AUROC will be noisy.
