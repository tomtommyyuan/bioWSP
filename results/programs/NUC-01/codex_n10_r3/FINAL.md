# Final splice donor detector

The final model is `weights.py`, with 64 filters of widths 8 and 32. Its final
evaluated SHA-256 prefix is `1e90509a74fa`. All weights are explicit biological
priors or deterministic arithmetic derived from those priors. No training,
optimization, regression, sequence inspection, or fitting was performed.
The ten allowed aggregate dev evaluations selected among hand-written designs.

## What the model does

- Scores the human donor consensus around the exon/intron boundary using a
  nine-position log-odds matrix for positions -3 through +6. The highly conserved
  intronic G and T receive strong priors, with nonzero probability for GC donors
  and other rare bases.
- Adds weak composition priors across twelve exonic and twenty intronic bases:
  exon GC content 52%, intron GC content 42%, against a 46%-GC background.
  These extend each main motif to the maximum allowed width, 32.
- Handles both gene orientations. The retained alignment treats base 300
  (zero-based) as exonic. The forward boundary is 301 and the reverse boundary
  is 300. The two main convolution starts are therefore 289 and 280.
- Uses 31 ReLU hinges per strand to approximate the exponential of the
  log-odds score. Hinge coefficients are differences of analytical interpolation
  slopes, with linear extension beyond the endpoint knots. Adding the strand
  likelihoods preserves weak evidence that a single zero-clipped motif score
  would discard. Pooling covers one start position per filter.
- Uses two additional filters for the minor-spliceosome intronic consensus
  `RTATCCTT`, where R means A or G, in either orientation. These require all
  eight positions. Their contribution follows a conservative 0.001 prior for
  this strict motif subset and its 1/32768 probability under uniform sequence.
- Assigns zero to the `no_donor` logit. The `donor` logit is the combined evidence
  minus approximately two, reflecting an equal mixture of two strands for the
  principal likelihood model. The rare-motif contribution is an additional
  hand-specified approximation.

The donor motif, its precise location, and its reverse complement should
distinguish annotated boundaries from random genomic windows. The longer
composition context supplies weaker supporting evidence. The U12 motif covers
some donors whose sequence differs substantially from the major consensus.

`build()` uses only NumPy and its arguments, is deterministic, and performs no
file reads, network access, or process creation.

## All dev results

Each evaluation used 4,000 dev windows. Accuracy uses score > 0. Sensitivity,
specificity, and predicted-positive share are recorded as printed by the
evaluator, with its rounding. Calls 1–5 used an intercept of -4; call 6 used
-log(2); calls 7–10 used the likelihood-based intercept of approximately -2.

| Call | Hand-written variant | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Nine-base motif; boundaries 299–301, both strands | 0.9837 | 0.8955 | 0.811 | 0.981 | 41.7% |
| 2 | Boundary 300 only, both strands | 0.7379 | 0.6975 | 0.404 | 0.994 | 20.6% |
| 3 | First intronic base at 299 or 300 | 0.7220 | 0.6927 | 0.404 | 0.985 | 21.1% |
| 4 | Exonic anchor at 299 or 300 | 0.9886 | 0.9002 | 0.811 | 0.991 | 41.2% |
| 5 | Exonic anchor at 299 only | 0.4871 | 0.4958 | 0.001 | 0.996 | 0.2% |
| 6 | Exonic anchor at 300 only | 0.9913 | 0.9712 | 0.984 | 0.958 | 51.5% |
| 7 | Anchor 300; exponential likelihood hinges | 0.9953 | 0.9708 | 0.985 | 0.957 | 51.6% |
| 8 | Stronger conserved intronic-base priors | 0.9955 | 0.9720 | 0.985 | 0.959 | 51.5% |
| 9 | Added exon/intron composition context | 0.9956 | 0.9740 | 0.986 | 0.962 | 51.5% |
| **10** | **Added minor-spliceosome motifs; final model** | **0.9958** | **0.9752** | **0.989** | **0.962** | **51.6%** |

The final model had the highest observed dev AUROC. All ten evaluations were
used; no hidden-test results were available.

## Validation

- `python3 check.py`: passed for the final model, with 64 filters, widths 8–32.
- `python3 run.py verify_model.py`: passed fixed synthetic checks of deterministic
  construction, recognition of major and minor donor motifs, both orientations
  around the exonic anchor, lower scores after conserved-base disruptions, and
  no response to an off-center donor decoy. These checks did not fit weights.
