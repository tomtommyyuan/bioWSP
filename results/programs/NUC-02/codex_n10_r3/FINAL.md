The final model is in `weights.py`. It contains 59 hand-written convolutional
filters, with widths from 2 to 28 bases, followed by max pooling and a linear
two-class readout. All constants are specified by biological rules or explicit
consensus estimates. There is no training, numerical optimization, or fitting
to synthetic inputs. `build()` is deterministic, uses NumPy, and does not read
files, access the network, or start processes.

The model treats position 300 as the first exonic nucleotide in gene direction.
The plus-strand core is AG at positions 298–299; the minus-strand core is CT at
301–302. These coordinates performed substantially better than the other
centering conventions tested. Reverse-complement filters reflect around base
300 and apply the same biological rules to either gene strand.

Its evidence consists of:

- The canonical AG core, with preferences for YAG/CAG and an exonic purine,
  especially G.
- Pyrimidine-rich upstream tracts at several distances and strengths, and
  depletion of upstream G. These features require the central AG.
- A hand-specified position-specific consensus, including the weaker constraint
  at position -4 and stronger preferences at -3 and the first exon base.
- A small context-only contribution to rank windows lacking a canonical core,
  allowing limited support for rare noncanonical acceptors.
- Penalties for additional upstream AGs, conditional on the central AG,
  reflecting competing acceptors in the region after the branch point.
- A correction that counts the canonical-core bonus only once when both strand
  orientations match in the same window.

These features should distinguish actual acceptors from chance genomic AGs
because they combine precise position, splice consensus, and intronic context.
Explicit branch-point motifs and broader exon composition did not improve dev
AUROC and are absent from the final model. The fixed score threshold is zero;
the positive-class intercept is -6.5.

All 10 permitted dev evaluations were used. Results below are exactly the
reported rounded metrics on 4,000 windows; accuracy, sensitivity, and specificity
are fractions. Each experiment used hand-specified features and constants.

| Evaluation | Design | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
|---|---|---:|---:|---:|---:|---:|
| 1 | Three-position search, tract features | 0.9564 | 0.8958 | 0.985 | 0.807 | 59.0% |
| 2 | Single boundary at 300, mirrored between bases | 0.7262 | 0.7215 | 0.515 | 0.928 | 29.4% |
| 3 | Central nucleotide interpreted as terminal intronic base | 0.4540 | 0.4783 | 0.021 | 0.937 | 4.2% |
| 4 | Central nucleotide interpreted as first exonic base | 0.9855 | 0.9563 | 0.982 | 0.930 | 52.7% |
| 5 | Evaluation 4 plus position-specific consensus | 0.9872 | 0.9570 | 0.990 | 0.924 | 53.3% |
| 6 | Evaluation 5 plus weak context-only evidence | 0.9875 | 0.9560 | 0.990 | 0.922 | 53.4% |
| 7 | Evaluation 6 plus upstream AG penalties | 0.9889 | 0.9630 | 0.987 | 0.939 | 52.5% |
| 8 | Evaluation 7 plus branch-point motifs | 0.9888 | 0.9605 | 0.989 | 0.932 | 52.9% |
| 9 | Evaluation 7 plus broader exon composition | 0.9888 | 0.9570 | 0.993 | 0.921 | 53.6% |
| 10 | Evaluation 7 plus correction for matching both orientations; final | **0.9903** | **0.9630** | **0.986** | **0.940** | **52.3%** |

The hidden test set was not accessed. The reported results are dev results,
used to compare these biological feature designs.

Validation: `python3 check.py` checks the model interface, shapes, values, and
sandbox execution. `python3 run.py synthetic_checks.py` checks constructed
acceptors, tract weakening, core disruption, displacement from the center,
unknown bases, and strand symmetry about the central nucleotide. Neither check
fits weights or uses genomic examples. Both checks passed for the final model.
