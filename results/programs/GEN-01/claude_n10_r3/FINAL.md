# Hand-set haploinsufficiency model

## What the model does
Every weight is set by hand in `weights.py`. Nothing is trained. The score (HI minus not-HI) is:

    score = 2.0 * mean(all 54 tissues)
          + 1.0 * mean(13 brain regions)
          + 0.2 * (fibroblasts - gene mean)
          - 0.5 * (testis - gene mean)
          - 0.4 * (mean(whole blood, EBV lymphocytes, spleen) - gene mean)
          - 0.3 * (liver - gene mean)
          - 0.2 * (pancreas - gene mean)
          - 0.3 * sum over the 41 non-brain tissues of relu(tissue - gene mean - 1.0)   (hidden layer, H=41)
          + 2.0 (bias)

"Gene mean" means the gene's average standardized value over all tissues, so the tissue terms measure
how specific the expression is, not how high it is.

## Why I expect it to work
- Haploinsufficient genes are mostly developmental transcription factors, chromatin regulators,
  synaptic/neuronal genes and structural or ECM genes. They tend to be expressed broadly and fairly
  strongly, and especially in brain. Neurodevelopmental disorders make up most HI curations.
- Genes curated as "dosage sensitivity unlikely" are mostly genes where healthy people carry
  loss-of-function variants. These are usually tissue-restricted: testis-specific, immune/blood,
  liver metabolism, pancreatic secretion. Many are also expressed weakly overall.
- The hidden layer adds a general penalty for a sharp expression spike in any one non-brain tissue,
  which is another sign of a restricted, dispensable function.

## Dev results (88 genes: 80 HI, 8 not)
| eval | change | AUROC | AUPRC | acc | sens | spec | % predicted HI |
|---|---|---|---|---|---|---|---|
| 1 | linear, brain 0.6, all 1.0, bias 0.5 | 0.7547 | 0.9556 | 0.648 | 0.637 | 0.750 | 60.2 |
| 2 | brain 1.0, bias 1.0 | 0.7609 | 0.9567 | 0.705 | 0.700 | 0.750 | 65.9 |
| 3 | + spike hidden layer, bias 2.0 | 0.7594 | 0.9562 | 0.818 | 0.825 | 0.750 | 77.3 |
| 4 (final) | overall-level weight 2.0 | 0.7625 | 0.9605 | 0.750 | 0.750 | 0.750 | 70.5 |

With only 8 dev negatives, swapping one HI/negative pair changes AUROC by about 0.0016. So the
differences between these versions are within noise, and AUROC stayed at about 0.76 throughout. I
stopped after 4 of the 10 allowed evaluations so the weights would not drift toward the dev set. The
final version keeps the choices I think are best supported by the biology. On the hidden test set I
expect an AUROC of roughly 0.7 to 0.8, with wide uncertainty because there are so few negatives.
