# Hand-written splice donor detector

The final model is in `weights.py`. It uses 64 convolutional filters of width
8 or 9, with every weight determined by explicit biological assumptions and
fixed mathematical transformations. It uses NumPy, is deterministic, and does
not read files, access the network, or start processes in `build()`.

## Model

- A hand-specified position weight matrix recognizes the major human donor
  consensus `MAG|GTRAGT`. It allows less frequent bases, including `GC` donors.
- A second matrix recognizes the minor-spliceosome motif `[AG]TATCCTT`,
  including both GT-AG and AT-AC introns. Its assumed mixture frequency is
  0.5%; the major motif receives 99.5%.
- Both motifs are scored in both orientations. The central exonic nucleotide
  is at zero-based index 300. Major-motif starts are 298 on the forward strand
  and 294 for its reverse complement; minor-motif starts are 301 and 292.
  The dev comparisons support this coordinate convention.
- Motif scores are log likelihood ratios against an approximate human genomic
  background of A/T = 30% each and C/G = 20% each. The motif probabilities are
  rough, hand-written preferences, not estimates from this dataset.
- ReLU hinges on a fixed integer grid approximate exponentiation of the motif
  scores. The linear readout combines likelihood ratios across strands and
  spliceosome types. This avoids adding incompatible strand-specific log
  likelihoods. There are 34 major-motif and 30 minor-motif filters.
- Each filter pools over its single expected central position. The output
  threshold approximates equal donor/non-donor prior odds. A row offset and
  compensating bias make an unknown base contribute -2 log-odds units; an
  all-N window is classified as negative.

Central donor motifs are strongly constrained by spliceosome recognition.
Their precise location, strand handling, and rare-donor coverage provide the
discriminating information. No optimization, regression, gradient steps, or
fitting to synthetic examples was performed. Dev scores were used to compare
the manually specified designs below.

## All observed dev results

Each evaluation used 4,000 windows. Seven of the ten permitted evaluations
were used. Sensitivity and specificity are reported at score > 0.

| Call | Design | AUROC | Accuracy | Sensitivity | Specificity | Predicted positive |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Major PWM; summed rectified log scores; boundaries 299–301 | 0.9807 | 0.8605 | 0.742 | 0.980 | 38.3% |
| 2 | Likelihood mixture; boundaries 299–301; unknown-base correction | 0.9865 | 0.9533 | 0.978 | 0.929 | 52.7% |
| 3 | Boundaries 299–300 and reverse complements | 0.6649 | 0.7173 | 0.500 | 0.937 | 28.3% |
| 4 | Boundaries 300–301 and reverse complements | 0.9919 | 0.9647 | 0.982 | 0.948 | 51.9% |
| 5 | Exact centered exonic nucleotide; major motif only | 0.9952 | 0.9722 | 0.986 | 0.959 | 51.6% |
| 6 | Add minor-spliceosome motif; uniform base background | 0.9957 | 0.9732 | 0.990 | 0.957 | 51.9% |
| 7 | **Final: approximate human 40%-GC background** | **0.9958** | **0.9728** | **0.990** | **0.956** | **51.9%** |

Call 3 excluded an essential central placement and was discarded. The final
design has the highest observed dev AUROC. The difference between calls 6 and
7 is small; these measurements do not establish hidden-test performance.

## Validation

`python3 check.py` validates the model structure, numerical values, and execution
on random synthetic inputs. `python3 run.py synthetic_checks.py` checks strong
and damaged donor motifs, GC donors, both U12 motif types, off-center motifs,
all-N input, and strand symmetry after recentering the annotation at index 300.
Synthetic sequences are used only for assertions and inspection, never fitting.
