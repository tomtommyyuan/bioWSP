# Hand-set haploinsufficiency model

All weights are priors I set by hand. Nothing was fitted. Every weight goes on the `haploinsufficient` logit, and
the other logit stays at 0, so `score = logit[1]`.

## Linear part (W0, b)
Each term is built from tissue groups found by feature name. "Specificity" terms are written as
(group mean − mean over all 54 tissues), so they reward or penalise where a gene is concentrated, separately
from how much of it there is overall.
- **+0.8 × mean expression over all tissues.** Haploinsufficient genes (transcription factors, chromatin
  regulators, signalling and synaptic genes) are usually expressed robustly and broadly. Genes that tolerate
  loss of function are more often weakly or narrowly expressed.
- **+0.9 × brain specificity** (13 brain regions). Neurodevelopmental disorders make up the largest part of the
  haploinsufficiency curation.
- Small positive terms for cultured fibroblasts, pituitary and tibial nerve, which express many developmental
  and transcription-factor genes.
- **Negative specificity terms** for tissue programmes typical of genes where dosage sensitivity is unlikely:
  blood/immune (whole blood, EBV lymphocytes, spleen) −0.45, testis −0.35, liver −0.30, pancreas −0.15,
  stomach −0.10, skeletal muscle −0.05.
- Bias of +1.5, so a typical gene scores positive. This matches the expected class mix of about 93%
  haploinsufficient.

## Hinge units (H = 5)
- Four ReLU units add an extra penalty when a gene's expression spikes well above its own average in blood,
  liver, testis or pancreas. Strongly tissue-restricted genes are where loss-of-function variants are seen in
  healthy people.
- One unit penalises genes with very low expression in every tissue.

## Sanity checks on profiles I made up (`probe.py`, run with `run.py`)
| profile | score |
|---|---|
| brain-enriched | 3.2 |
| broadly high | 2.3 |
| typical | 1.6 |
| unexpressed | 0.1 |
| blood-, testis- or liver-specific | about −1.9 |

## Why I expect it to work, and its limits
Being broadly expressed, and especially expressed in the brain, is a known correlate of loss-of-function
intolerance. Tissue-restricted immune, liver, testis and digestive genes are over-represented among genes that
tolerate loss of function. So the ranking should beat chance.

The main risk is developmental transcription factors that are barely expressed in adult tissues, such as HOX- or
PAX-type genes. These are haploinsufficient but look "low expression" here, which is why the penalty for low
overall expression is kept mild. There are only about 21 negatives in total, and the test set probably has only
a handful, so the test AUROC will be noisy whatever the weights are.
