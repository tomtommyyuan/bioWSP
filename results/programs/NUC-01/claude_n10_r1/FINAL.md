# Hand-written splice donor detector

## What the model does
`weights.py` builds a 6-filter, one-layer conv model. No weights were trained. Every filter is a log-odds
position weight matrix, log(p_donor / p_genome), where p_genome = A .29, C .21, G .21, T .29. The donor
frequencies are textbook values for human 5' splice sites. Each filter is max-pooled over a single
position: the exact spot where a centered donor sits in the window.

| filters | motif | prior (added to bias) |
|---|---|---|
| 0, 1 | canonical U2 GT donor, -3..+6, `MAG|GTRAGT` (Shapiro & Senapathy; Burge et al.) | 0 |
| 2, 3 | GC-AG donor, -3..+6, `AAG|GCAAGT` with a tighter consensus elsewhere | log(0.01) |
| 4, 5 | U12-type donor, +1..+8, `[AG]TATCCTT` | log(0.0035) |

Each motif has two filters: one for the forward strand and its reverse complement for minus-strand
genes, since windows are always read on the plus strand. Each bias also includes a margin (+3 nats), so
every k-mer that roughly fits the motif passes the ReLU and gets a graded score; clear non-matches give
0. `V` adds all filter outputs, so the score is roughly a summed log-likelihood ratio for "donor". The
threshold is `b = -5.5`.

Position convention: the first intronic base (+1) is at index 301 for plus-strand donors. For
minus-strand donors, the complement of +1 is at index 299. I found this with dev evals 2–4 (see below).
Pinning each filter to that one spot is the key design choice. A random genomic window rarely has a GT
at exactly the donor position, and when it does, the GT rarely has the rest of the consensus.

## Why I expect it to work
Almost all donors (~98.5%) have the invariant GT plus a consensus spread over about 9 bp, which carries
roughly 8–10 nats of information. Negatives are not centered on a donor, so the pinned position is
almost always a random sequence there. The extra GC and U12 filters stop rare non-canonical donors from
tying with negatives at zero. The model uses only the motif and position, not genome-wide statistics, so
the dev result should carry over to chromosomes 20/21.

## Dev results (7 of 10 evaluations used)
| # | change | AUROC | acc | sens | spec |
|---|---|---|---|---|---|
| 1 | GT PWM, both strands, max over ±6 bp around the nominal center | 0.9447 | 0.825 | 0.709 | 0.942 |
| 2 | ±0 bp (forward +1 at 300, reverse +1 at 299) | 0.7322 | 0.654 | 0.313 | 0.998 |
| 3 | reverse moved by -1, a check of the reverse offset | 0.4789 | 0.496 | 0.000 | 0.998 |
| 4 | forward +1 at 301, reverse +1 at 299, exact | 0.9936 | 0.817 | 0.637 | 0.998 |
| 5 | + GC-AG and U12 filters, recalibrated threshold | **0.9949** | 0.973 | 0.964 | 0.983 |
| 6 | + mean-pooled GC-content feature | 0.9936 | 0.970 | 0.962 | 0.977 |
| 7 | GC-content feature removed, ReLU margin 1 → 3 (**final**) | **0.9949** | 0.973 | 0.965 | 0.981 |

Evals 2–4 only located the window convention, as an exact offset per strand. The GC-content feature hurt,
so I took it out. The final `weights.py` is the one scored in eval 7.

`test_model.py` is a helper I used with `python3 run.py`. It checks motif placement and the score scale on
synthetic sequences I built myself. It does no fitting.
