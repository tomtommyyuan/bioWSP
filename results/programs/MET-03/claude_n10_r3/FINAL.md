# Final model

A hand-set linear model: `score = sum_j w_j * x_j`, with `W0[after] = w/2`, `W0[before] = -w/2`, `b = 0` and no hidden layer.
Nothing was fitted.

| metabolite | weight | rationale |
|---|---|---|
| Lactic acid | +2.5 | Anaerobic glycolysis at exhaustion raises blood lactate several-fold; this is the main marker |
| Pyruvic acid | +1 | Rises along with lactate |
| Alanine | +1 | Pyruvate is transaminated to alanine in muscle |
| Malic, succinic, fumaric acid | +1 each | TCA-cycle intermediates spill over from working muscle at high intensity |
| CAR 2:0 (acetylcarnitine) | +1 | Excess acetyl-CoA is buffered onto carnitine |
| Carnitine | -1 | Free carnitine is used up to make acetylcarnitine |
| Hypoxanthine | +1 | Breakdown of ATP to AMP to IMP to inosine to hypoxanthine during maximal effort |

I expect it to work because these are the most consistently reported acute changes in blood after maximal exercise. Lactate
gets about a third of the total weight. The other eight form an independent, mechanistically related group, so they add
robustness, for example when lactate was not quantified (13% of samples, set to the median).

## Dev results (36 samples, 18 participants; 6 of 10 evaluations used)

| model | AUROC | acc | sens | spec |
|---|---|---|---|---|
| v1: 21 metabolites (above plus citrate, alpha-KG, 2-HG, CAR 3:0/4:0;OH, inosine, xanthine, catecholamines, cortisol, glucose, lactoyl-Phe) | 0.806 | 0.72 | 0.78 | 0.67 |
| lactate only | 0.858 | 0.72 | 1.00 | 0.44 |
| the eight non-lactate markers only | 0.846 | 0.81 | 0.83 | 0.78 |
| **final**: lactate 2.5 + the eight markers | **0.846** | **0.86** | **1.00** | **0.72** |
| final minus the mean of about 28 stable metabolites (correction for overall level) | 0.738 | 0.61 | 0.72 | 0.50 |
| final plus 0.5 times that mean (hemoconcentration) | 0.756 | 0.69 | 0.72 | 0.67 |

Correcting for the overall level hurt in both directions, so I left it out. I kept the combined model rather than lactate alone
even though lactate alone scored about the same AUROC. With 36 samples the difference is within noise (SE about 0.07). The
combined model has much better specificity and accuracy at the score > 0 threshold. And spreading the weight over several
markers should be more robust on the test set than depending on one feature with missing values.

(The final file differs from the one scored in evaluation 4 only in comments, so its weights are identical.)
