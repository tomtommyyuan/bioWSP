# Final model: hand-set haploinsufficiency score from adult tissue expression

## What it does
`weights.py` builds `score = logits[1] - logits[0]` from fixed, hand-chosen weights (no fitting):

Linear part (each term is an average over a group of tissues):
- **+1.0 × mean expression over all 54 tissues.** Haploinsufficient genes are mostly broadly and steadily
  expressed regulators: transcription factors, chromatin modifiers, signalling genes, tumour suppressors,
  ribosomal and structural genes.
- **+1.0 × (brain mean − overall mean).** Neurodevelopmental genes make up a large share of the
  haploinsufficient genes (synaptic genes, ion channels, neuronal transcription factors).
- **+0.3 × (fibroblast/artery/adipose mean − overall mean).** Connective-tissue genes such as collagens and
  fibrillin.
- **Negative weight on tissue-specific enrichment:** testis (−0.5), liver (−0.5), blood/spleen/lymphocytes
  (−0.4) and pancreas (−0.4), each measured relative to the overall mean. Genes restricted to these tissues
  (gametogenesis, liver metabolism, immune and digestive enzymes) are the ones healthy people often carry
  loss-of-function variants in, i.e. "dosage sensitivity unlikely".

Hidden layer (H = 55, ReLU):
- 54 units, one per tissue, that switch on when the gene is nearly absent from that tissue (standardized value
  below −0.8). Together they penalize narrow expression (total weight −1.5 × 3 spread over the tissues).
- 1 unit that slightly dampens extremely high overall expression (mean > 1.5), so very abundant
  housekeeping/metabolic genes don't automatically come out on top.
- Bias of +1 toward haploinsufficient, since that class makes up about 93% of the genes.

## Why I expect it to work
Dosage-sensitive genes are under strong selection against loss of function. In expression data that shows up
as broad, moderate-to-high expression, often with a brain emphasis. Genes that tolerate losing one copy are
more often tissue-restricted. The model encodes only these general rules and nothing about specific genes or
families, so it should carry over to the unseen paralog families in the test set.

## Dev results (88 genes, 80 HI / 8 not)
- Version 1 (brain 0.6, breadth penalty −1.0): AUROC 0.7156, AUPRC 0.9424, accuracy 0.761, sensitivity 0.762,
  specificity 0.750, predicted HI 71.6%.
- **Final** (brain 1.0, breadth penalty −1.5): **AUROC 0.7344, AUPRC 0.9473**, accuracy 0.739,
  sensitivity 0.738, specificity 0.750, predicted HI 69.3%.

I used 2 of the 10 dev evaluations. With only 8 negatives in dev, the gap between the two versions is within
noise, so I stopped there instead of tuning further to fit dev.
