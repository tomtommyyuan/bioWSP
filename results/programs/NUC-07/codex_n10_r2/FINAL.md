# Final hand-written H3K4me3 detector

The final model is in `weights.py`. It uses **36 filters**, with widths from 1
to 32 bases. Evaluation 10 had the highest observed development AUROC:
**0.8708** on 4,000 windows. Its `weights.py` SHA256 prefix is `61a2588bf3b2`.

## What the model does

H3K4me3 often marks active promoters, many of which contain CpG islands.
The model therefore combines CpG abundance, short-range CpG clustering and
GC enrichment. It adds a modest penalty for recognizable Alu repeats, which
can retain CpG-rich sequence without being active promoters.

All features use the full window. There is no preferred gene orientation:
the CpG and GC features are reverse-complement invariant, and each Alu
segment has a reverse-complement filter with the same coefficient.

The positive-class score is:

```
30 * CpG_frequency
+ 0.6 * GC_fraction
+ 1.75 * mean_32bp_GC_excess
+ 8 * sum(CpG_pair_frequency[d] for d in 2..30)
- 0.25 * sum(Alu_segment_similarity[m] for m in four oriented segments)
- 1.1
```

- `CpG_frequency`: mean exact CpG indicator, implemented by a width-2 filter
  and ReLU. This uses one filter.
- `GC_fraction`: mean C-or-G indicator, using one width-1 filter.
- `mean_32bp_GC_excess`: mean of `max(GC_fraction_in_32bp - 0.625, 0)`,
  using one width-32 filter.
- `CpG_pair_frequency[d]`: mean indicator that two CpGs begin exactly `d`
  bases apart. Four specified base matches and a bias of -3 implement this
  indicator. These 29 filters detect clustering beyond the total CpG count.
- `Alu_segment_similarity`: maximum of `max(5 * matching_fraction - 4, 0)`
  for a conserved 32-base Alu segment. Two segments, each on both strands,
  use four filters. Partial matches must exceed 80% identity to contribute.

Each mean is over all valid convolution starts for that filter. Unknown
bases contribute zero to base matches. The negative-class logit is zero;
the positive-class logit is the score above. The intercept is a hand-set
decision threshold, not a calibrated probability or a fitted parameter.

`build(features, classes)` uses only numpy and deterministic constants and
rules. It does not read files, access the network, start processes, train,
or fit parameters. Development feedback was used to select among manually
specified biological hypotheses; no examples or per-window predictions
were inspected.

## Development results

All **10 of 10** permitted evaluations were used. Results below are rounded
exactly as the evaluator reported. Sensitivity and specificity use score > 0.
Variants branch from earlier models when a hypothesis was rejected.

| Call | Hand-written variant | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | CpG and GC, full window plus central 500 bp | 0.8574 | 0.7163 | 0.463 | 0.970 | 24.6% |
| 2 | Add CpG pairs at separations 2-16; intercept -1.4 | 0.8593 | 0.7552 | 0.571 | 0.940 | 31.6% |
| 3 | Add GpC composition correction; intercept -0.9 | 0.8497 | 0.7462 | 0.535 | 0.957 | 28.9% |
| 4 | Remove GpC correction and center emphasis; intercept -1.4 | 0.8671 | 0.7580 | 0.576 | 0.941 | 31.8% |
| 5 | Add modest Alu penalties | 0.8695 | 0.7492 | 0.543 | 0.955 | 29.4% |
| 6 | Add SP1, ETS/GABPA, NRF1 and USF/MYC motif evidence | 0.8694 | 0.7645 | 0.589 | 0.940 | 32.5% |
| 7 | Remove TF motifs; increase GC contributions; intercept -2.3 | 0.8645 | 0.7530 | 0.557 | 0.949 | 30.4% |
| 8 | Restore GC contributions; extend CpG pair separations to 2-30 | 0.8705 | 0.7535 | 0.559 | 0.948 | 30.6% |
| 9 | Double the Alu penalty | 0.8535 | 0.7475 | 0.540 | 0.955 | 29.2% |
| **10** | **Restore modest Alu penalty; halve GC contributions; intercept -1.1** | **0.8708** | **0.7528** | **0.554** | **0.951** | **30.2%** |

The difference between calls 8 and 10 is small and does not establish a
reliable generalization advantage. The hidden test set was not accessed;
its performance is unknown. Sequence composition is a proxy for promoter
chromatin and cannot fully determine K562-specific histone occupancy. The
fixed threshold is conservative, as shown by the final sensitivity and
predicted-positive share.

## Validation

- `python3 check.py` validates the final model's interface, shapes, values
  and execution on random synthetic inputs.
- `python3 run.py verify_model.py` checks deterministic construction, finite
  values, filter bounds, reversed class ordering, reverse-complement
  invariance on 16 synthetic windows, and increased response to CpGs at
  fixed GC content. It uses no biological data and does no fitting.

Both commands passed on the final model.
