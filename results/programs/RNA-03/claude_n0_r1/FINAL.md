# Hand-written RBFOX2 binding model

## What it does
The model has 23 exact-match k-mer filters plus 2 composition filters. Each k-mer filter is one-hot with bias −(w−1), so it outputs 1 only where the k-mer matches exactly. The bound score is a weighted sum of these outputs:

- **Primary motif (U)GCAUG** (the RBFOX RRM recognition element), which carries most of the weight:
  - GCAUG anywhere in the window (+2.0)
  - an extra bonus if it lies within about ±25 nt of the peak centre (+1.0)
  - a count term (+0.7 per occurrence), because clustered sites bind more strongly
  - a bonus for the full UGCAUG hexamer (+0.8) and for the favoured UGCAUGU / GCAUGU context (+0.5)
- **Secondary site GCACG**, the best-known weaker RBFOX site (+0.7, plus +0.3 per copy).
- **Weaker secondary sites** reported for RBFOX proteins when GCAUG is absent: GCUUG, GUUUG, GAUUG, GCAUU, GUGUG and the partial UGCAU. Each gets a small weight, both for presence and for count near the centre.
- **Weak context**: the fraction of U and of GU dinucleotides, because RBFOX sites tend to sit in U- or GU-rich intronic sequence.

## Why I expect it to work
RBFOX2 binds (U)GCAUG with very high specificity. That motif is the dominant signal in RBFOX2 eCLIP and RNA Bind-n-Seq data. The negative windows are matched to the bound ones by transcript region and cluster width, so sequence is the only thing that can separate the two classes, and the motif is the main sequence signal.

A random 101-nt window contains GCAUG only about 9% of the time. So this filter should pull a large share of the bound windows to the top of the ranking, which is what AUPRC rewards. The secondary motifs and the composition terms have small weights, so they mainly order the windows that lack GCAUG.

Motif recognition is a property of the protein, not of the cell line. That is why the model should carry over from K562 to HepG2 and to genes it has not seen.

## Checks
- `python3 check.py` passes.
- `test_mine.py`, run with `run.py` on sequences I constructed, gave:
  - a random window: about −0.55; the average over 50 random windows: about 0.41
  - a window with UGCAUGU at the centre: about 4.7
  - a window with UGCAUG near the edge: about 3.6
  - a window with only GCACG: about 0.4

These are synthetic inputs, not real data. The model has not been scored on any eCLIP windows.
