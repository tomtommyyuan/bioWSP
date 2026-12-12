# Final hand-written H3K36me3 detector

The final model is in `weights.py`. It uses **19 filters**, with widths from
1 to 32, and returns logits in the required order: `no_H3K36me3`, `H3K36me3`.
Its selected development result is **AUROC 0.7581**, accuracy **0.6853**,
sensitivity **0.623**, specificity **0.747**, and **43.7%** predicted positive.

## What the model does

The score is

```text
4 * whole_window_GC
+ 4 * mean(clip((GC_count_in_32_bases - 10) / 10, 0, 1))
+ splice_context_support
- 3.75
```

The first term uses one width-1, mean-pooled GC filter. The local-coverage term
uses two width-32, mean-pooled filters with biases -10 and -20 and head weights
+0.4 and -0.4. Their difference gives a saturating ramp: local GC above 20 of
32 bases receives no further local reward. All valid positions are pooled.

The other 16 filters use max pooling and include each motif's reverse complement:

- Donor-like `MAGGTRAGT`, allowing one mismatch, with coefficient 0.10.
- Pyrimidine-tract/acceptor-like `YYYYYYNCAG`, with coefficient 0.10.
- Short enhancer-like or coding-like motifs `GAAGAA`, `AAGAAG`, `GAGGAG`,
  `GGAGGA`, `AGAAGA`, and `CAGCAG`, each with coefficient 0.02.

IUPAC letters specify allowed bases. Exact donor matches activate to 2 and
one-mismatch matches to 1; the other motif filters activate to 1 on an exact
degenerate match. Max pooling caps each motif's contribution. Both orientations
receive equal treatment, so the score is invariant to reverse complementation.

## Biological rationale and constants

H3K36me3 is associated with transcriptional elongation through gene bodies and
with splicing. GC-rich composition provides a broad proxy for gene-rich,
transcriptionally active sequence. The local ramp supplements global composition
with the coverage of moderately GC-rich stretches, limiting the influence of
isolated, extremely GC-rich tracts on that term. Splice-related motifs add weak
support for genic context.

All parameters were specified manually. The initial GC scale was 8, with a
round 45% reference. The selected composition model splits that scale equally
between global GC and local coverage. Local thresholds of 10 and 20 GC bases
per 32 bases describe roughly 30% to 60% GC. Short, nonspecific motifs receive
one fifth the coefficient of splice-site motifs. The intercept combines the
original -3.6 composition reference and a prior -0.15 allowance for incidental
motif matches. The prediction threshold was not fitted or calibrated.

This is a sequence-based proxy, not a direct measurement of histone modification
or K562 transcription. The development improvement over GC alone is small
(0.0031 AUROC), and transfer to chromosomes 20 and 21 remains unmeasured.

## All development evaluations

All 10 permitted evaluations were used. Only aggregate evaluator output was
inspected; no real sequences, labels, or per-window predictions were accessed.
No training, regression, optimization, or synthetic fitting was performed.
The highest reported development AUROC determined the final candidate.

| Call | Hand-written hypothesis | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
|---|---|---:|---:|---:|---:|---:|
| 1 | GC fraction only | 0.7550 | 0.6773 | 0.572 | 0.781 | 39.5% |
| 2 | GC plus CpG depletion | 0.7511 | 0.6697 | 0.553 | 0.786 | 38.3% |
| 3 | GC with additional interior weight | 0.7265 | 0.6670 | 0.570 | 0.763 | 40.2% |
| 4 | GC with Alu and simple-repeat penalties | 0.7359 | 0.6448 | 0.448 | 0.840 | 30.3% |
| 5 | GC with Alu support and simple-repeat penalties | 0.7509 | 0.6813 | 0.605 | 0.757 | 42.3% |
| 6 | GC with CpG support and TpA depletion | 0.7496 | 0.6777 | 0.568 | 0.786 | 39.0% |
| 7 | GC with splice-context motifs | 0.7551 | 0.6835 | 0.632 | 0.734 | 44.8% |
| 8 | Global GC plus local GC coverage | 0.7567 | 0.6783 | 0.589 | 0.766 | 41.1% |
| **9** | **GC coverage plus splice-context motifs (selected)** | **0.7581** | **0.6853** | **0.623** | **0.747** | **43.7%** |
| 10 | GC coverage, splice context, and moderate strand skew | 0.7569 | 0.6857 | 0.633 | 0.738 | 44.7% |

`handwritten_candidates.py` retains all ten hypotheses and defaults to candidate
9. `experiments.md` records their design choices. The final `weights.py` is a
simplified, self-contained implementation of candidate 9; it imports only numpy
and does not depend on these auxiliary files.

## Validation

- `python3 check.py`: passed; 19 filters, widths 1–32. Final file SHA-256 prefix:
  `f417e2867e2d`.
- `python3 run.py verify_model.py`: passed. Checks exact equality of every final
  parameter with the archived evaluated candidate, deterministic construction,
  finite scores, expected scores on all-A/C/G/T/N inputs, and reverse-complement
  invariance on 12 synthetic inputs including unknown bases.

No hidden-test evaluation was performed.
