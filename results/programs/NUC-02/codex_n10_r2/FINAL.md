# Hand-written splice acceptor detector

The final model is in `weights.py`. It uses 63 convolutional filters, widths
2–31, max pooling, and a two-class linear readout. All coefficients are
hand-specified constants or log ratios of hand-specified motif frequencies.
`build()` uses NumPy, is deterministic, and performs no file access, network
access, process creation, training, or fitting.

## Biological design

- **Central acceptor dinucleotide:** recognize AG at positions 298–299 for a
  plus-strand gene and CT at 301–302 for a minus-strand gene. These positions
  put the first exonic base at position 300 in either orientation. Reverse
  filters therefore reflect about base 300, rather than the gap between
  bases 299 and 300. An overlap correction makes the canonical motif bonus
  an OR over the two orientations.
- **Major-spliceosome context:** score a 31-base window containing the
  upstream pyrimidine tract, the strong C/T preference immediately before AG,
  and the preference for G at the first exonic base. Strict AG gates keep
  unrelated pyrimidine tracts from activating these features. A short local
  consensus supplies complementary evidence.
- **Weak-site ranking:** a low-weight soft consensus helps distinguish sites
  below the strict filters' activation thresholds.
- **Competing acceptors:** modestly penalize upstream AG dinucleotides from
  positions −20 through −4, conditional on a canonical central acceptor in
  the same orientation. This represents the usual AG-depleted interval
  downstream of the branch point.
- **Minor-spliceosome sites:** recognize the conserved U12 branch-site motif
  TCCTTAAC at ten nearby offsets, requiring at least seven of eight matches
  plus a central AC or AG. This covers rare introns without a conventional
  pyrimidine tract.

These features encode known acceptor recognition signals and precise genomic
positioning. Both gene orientations receive identical scoring rules. The
final acceptor-logit intercept is −9; the no-acceptor logit is zero.

## Development results

All ten permitted development evaluations were used, each on 4,000 windows.
Only the reported aggregate metrics were observed. No individual development
sequences, labels, or hidden-test examples were accessed. Variants were
specified manually; no optimizer, regression, or synthetic-data fitting was
used. Each row describes the change relative to the indicated earlier model.

| Call | Model | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Broad central pooling; reflection about the window midpoint | 0.9560 | 0.8620 | 0.793 | 0.931 | 43.2% |
| 2 | Exact central position, retaining call 1's reflection | 0.7284 | 0.7270 | 0.489 | 0.966 | 26.2% |
| 3 | Correct reflection about base 300 | 0.9886 | 0.9563 | 0.944 | 0.969 | 48.8% |
| 4 | Call 3 plus canonical-motif overlap correction | 0.9901 | 0.9557 | 0.941 | 0.971 | 48.6% |
| 5 | Call 4 plus soft consensus | 0.9904 | 0.9655 | 0.973 | 0.958 | 50.8% |
| 6 | Call 5 plus short pyrimidine-cluster bonuses | 0.9902 | 0.9600 | 0.953 | 0.967 | 49.4% |
| 7 | Call 5 plus upstream-AG competition penalties | 0.9913 | 0.9645 | 0.971 | 0.958 | 50.7% |
| 8 | Call 7 with a 42%-GC background reference | 0.9896 | 0.9520 | 0.940 | 0.964 | 48.9% |
| 9 | Call 7 with context truncated to 20 upstream bases | 0.9906 | 0.9600 | 0.965 | 0.955 | 50.5% |
| **10** | **Call 7 plus U12 recognition; final model** | **0.9913** | **0.9647** | **0.971** | **0.958** | **50.7%** |

The final model tied call 7 for the best reported AUROC and had slightly higher
accuracy. Its evaluated SHA-256 prefix is `942adc7728e0`.

## Validation and limits

`python3 check.py` passed for the final model, confirming the filter limits,
shapes, finite values, sandboxed construction, and operation on random inputs.
`python3 run.py verify_model.py` checks deterministic construction, equal
scores under reversal about the annotated center, response to constructed
major and minor acceptor motifs, disruption of their required signals, and
finite scores for all-N input. These sequences are used only for verification.

The model relies on the task's central-site convention. Its local motifs do
not capture full transcript structure, distant regulatory elements, or every
noncanonical intron. Development results guided manual model selection; they
are not an independent estimate of hidden-test performance. No hidden-test
evaluation was performed.
