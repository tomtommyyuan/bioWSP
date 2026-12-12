# CTCF occupancy in PC-3: hand-written model

`score = logit[occupied] - logit[not_occupied]`. All weights are on the `occupied` logit and nothing was fitted.

## 1. Chromatin accessibility (linear part, W0): the main signal
CTCF-bound sites are almost always DNase I hypersensitive. CTCF binding itself opens the chromatin around it, so
DNase signal at a site is the strongest single predictor of occupancy. Unbound motif matches are mostly in closed
chromatin.

| feature | weight |
|---|---|
| `dnase_peak` | +2.0 |
| `dnase_motif` (log2 signal over the 20 bp) | +1.2 |
| `dnase_100bp` | +0.6 |
| `dnase_1kb` | +0.3 |
| `dnase_peak_distance` (log10 bp) | -0.5 |
| bias | -1.5 |

The signal in and right next to the motif gets the most weight. Broad 1 kb signal gets less, because open
promoters also hold many unbound matches. Sites far from any DNase peak (heterochromatin) get pushed down.

## 2. Motif strength (hidden layer, H = 8)
Every item is already a CTCF motif match. Even so, stronger matches are bound more often. I wrote an approximate
19 bp CTCF core matrix from memory (`CCAsyAGrkGGCr`, JASPAR-like orientation) and scored it as log-odds (nats)
against a genome background of 41% GC.

I don't assume which way the HOCOMOCO v12 matrix is oriented relative to mine, or exactly where my 19 bp sit
inside its 20. So there are 8 hidden units: 2 orientations × 4 start offsets (-11 to -8). Each unit is
`relu(S_placement - T)`, where T = 0.35 × the maximum score, and each feeds the output at +0.25 per nat. Only the
placement that matches the real site gets above T, so the units add up to about 0.25 × (motif strength - T) in
whichever orientation is right.

I checked this with `probe.py` on synthetic sequences only, not real data:
- With a motif sampled from my matrix planted at offset -10, the correct unit was active in about 90% of
  sequences in either orientation.
- Other units fired in under 7% of them.
- No unit ever fired on random background sequence (3,000 windows).

## Why I expect it to work, and the limits
- Accessibility plus motif strength is the standard, robust way to predict CTCF occupancy. The DNase data comes
  from the same cell line, so the model should carry over to unseen genome blocks; it uses no position features.
- The main uncertainties:
  - My matrix is approximate.
  - About 10% of weak true matches may fall below T, which loses their motif-strength ranking but does nothing
    else.
  - The relative scale of the motif and DNase weights is a judgement call.
  - CpG methylation, which blocks CTCF binding, is not modelled.
- The bias only moves the score > 0 cut-off. It does not change AUPRC or AUROC.
