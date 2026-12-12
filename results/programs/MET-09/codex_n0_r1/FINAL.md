The final model is in `weights.py`. Its early-cancer score is

`sum(weight[j] * clip(x[j] - supplied_median[j], -1.5, 1.5))`.

The model implements this fixed score using the linear connection and 22 ReLU
units. It maps inputs and output classes by name. All coefficients are handwritten
constants; the centers come directly from TASK.md. There is no training, fitting,
randomness, file access, network access, or process creation in `build()`.

| Metabolite | Signed weight |
|---|---:|
| Taurine | -0.40 |
| Azelaic acid | -0.20 |
| Phenylacetylglutamine | +0.15 |
| Traumatic acid | +0.10 |
| 9,12,13-TODEA | +0.25 |
| 12-HETE | +0.40 |
| Monoethylhexyl phthalic acid | 0.00 |
| Hypoxanthine | -0.25 |
| Sphingosine | -0.50 |
| 5'-Methylthioadenosine | +0.35 |
| Glycyl-Phenylalanine | +0.15 |
| Niacinamide | -0.30 |

The biological hypotheses are increased inflammatory oxylipins (12-HETE and
9,12,13-TODEA), increased polyamine-associated methylthioadenosine, and depletion
of circulating sphingosine, taurine, and nucleotide-salvage substrates
(hypoxanthine and niacinamide). Microbial aromatic metabolism, dipeptide release,
and dicarboxylic-acid metabolism receive smaller weights because their circulating
directions are less certain. The phthalate marker receives zero weight because
exposure and sample handling offer plausible alternative explanations for it.
These are mechanistic priors, not established effects in this study: pathway
activity does not uniquely determine serum concentration.

Combining several biological signals could improve ranking over any single
uncertain marker. Saturation limits the influence of unusual individual values
and avoids extrapolating an unlimited increase in cancer score from progressively
more extreme abnormalities. It does not establish early-stage specificity:
advanced cancer and benign inflammation can share these signals. No stage-specific
threshold or reversal was invented without evidence. Centering sets a neutral
reference profile; the output is a ranking score, not a calibrated probability.

`python3 check.py` passed: the returned arrays have valid shapes and values,
including a 22-unit hidden layer, and the model runs on the checker's synthetic
inputs. No real participants or hidden-test feedback are available, so predictive
performance and the hypothesized directions remain unverified.
