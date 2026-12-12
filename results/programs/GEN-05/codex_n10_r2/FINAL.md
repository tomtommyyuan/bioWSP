# Final model

`weights.py` implements `build(features, classes)` using deterministic NumPy
arrays. The selected model has seven ReLU units, two nonzero direct weights,
and a zero intercept. The `ld_not_retained` logit is zero; the
`ld_retained` logit is the ranking score. Every coefficient was specified by
hand. No training data, optimizer, regression, network access, or file access
is used by `build()`.

## Biological rationale

Target frequency compatibility is the main signal. For minor-allele
frequencies `p <= q`, the largest possible squared correlation is

`r2_max = p * (1 - q) / (q * (1 - p))`.

Thus, unequal marginal frequencies can rule out strong LD, even though equal
frequencies do not establish it. The permissible frequency gap is smaller
for rare alleles. Comparing minor-allele frequencies also accommodates
variants whose alternate alleles are negatively correlated.

The model approximately aligns the two standardized target MAF features
using the reported percentile ranges. It penalizes their absolute difference
and adds two pairs of hinge penalties for frequency gaps that are increasingly
incompatible with strong LD, accounting for average MAF. These are heuristic
approximations: the actual standardization means and scales were not supplied,
so the model does not claim to calculate an exact raw-frequency bound.

Higher European r2 provides positive evidence of a shared haplotype. Greater
physical distance receives a modest penalty because recombination can break
the association. A final hinge penalizes large target alternate-frequency
separation when source alternate frequencies were close. This is a weak proxy
for a change in LD phase, not an observation of target haplotypes. It avoids a
blanket penalty on pairs that already had widely separated source frequencies.
Allele shifts and transition indicators have no direct weights.

## Exact score

Let `z` denote the supplied standardized features and define:

```
k = 3.34 / 3.39
c = 1.67 - 1.68 * k
d = z.maf_target_index - k * z.maf_target_tag + c
m = (z.maf_target_index + k * z.maf_target_tag - c) / 2
relu(t) = max(t, 0)

score = 0.9 * z.source_r2 - 0.15 * z.log1p_distance_bp
        - 8 * abs(d)
        - 20 * (relu(d - 0.1*m - 0.25) + relu(-d - 0.1*m - 0.25))
        - 12 * (relu(d - 0.2*m - 0.33) + relu(-d - 0.2*m - 0.33))
        - 0.5 * relu(z.abs_af_difference_target
                     - 4*z.abs_af_difference_source - 3)
```

## Dev evaluations

All ten allowed evaluations were used. These are aggregate scores returned
by `python3 eval_dev.py` on 18,308 pairs, including 5,323 retained pairs.
Descriptions refer to changes from the indicated preceding model.

| Call | Manually specified model | AUPRC | AUROC | Predicted retained |
|---|---|---:|---:|---:|
| 1 | Linear baseline: target AF-gap weight -3; source, distance, MAF, and shift priors | 0.7533 | 0.8510 | 61.1% |
| 2 | AF-gap weight -6, doubled MAF rewards, no shift priors | 0.8153 | 0.8819 | 64.3% |
| 3 | AF-gap weight -12, doubled MAF rewards again | 0.8306 | 0.8930 | 65.4% |
| 4 | Absolute aligned target MAF gap; weak direct AF-gap penalty | 0.8434 | 0.9382 | 19.5% |
| 5 | MAF-dependent hinge penalties; removed unconditional MAF rewards | 0.8936 | 0.9597 | 20.8% |
| 6 | Model 5 with stronger source-r2 weight and near-perfect-source bonus | 0.8920 | 0.9578 | 23.0% |
| 7 | Model 5 with distance weight reduced from -0.7 to -0.35 | 0.9015 | 0.9616 | 20.6% |
| 8 | Model 7 with source-aware AF-separation hinge replacing direct AF-gap penalty | 0.9034 | 0.9634 | 17.4% |
| 9 | Model 8 with additional softer MAF-dependent hinges and base MAF-gap penalty -6 | 0.8994 | 0.9620 | 18.2% |
| **10** | **Model 8 with distance weight reduced to -0.15; final selection** | **0.9062** | **0.9638** | **17.1%** |

The final model was selected by dev AUPRC. The score is not a calibrated
probability, and its zero-threshold predicted class fraction was not an
optimization target. Hidden-test performance has not been measured.

Final validation: `python3 check.py` returned `CHECK OK`, with `W0 (2, 16)`
and hidden size `H=7`. The final weights file has the same reported SHA-256
prefix as evaluation 10: `b6124d1cea29`.
