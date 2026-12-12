# Hand-written CTCF occupancy model (PC-3)

## What the model does
score = motif term + accessibility term. The class-0 logit is always 0, so the score equals the class-1 logit.

**Motif term (hidden layer, H = 3).** I wrote the CTCF core position frequency matrix from memory (JASPAR
MA0139.1, 19 positions, consensus `TGGCCACCAGGGGGCGCTA`) and turned it into log2-odds against the genome base
composition (A/T 0.295, C/G 0.205, pseudocount 1). Each hidden unit is the matrix's log-odds score at one
placement of its first column (offsets -11, -10, -9), passed through `relu(score - 6 bits)`, and each adds
0.4 logit per bit.
- I didn't know how the HOCOMOCO matrix lines up with JASPAR (which strand, and by ±1 bp), so I first built units
  for both strands and three shifts. On synthetic sequences (`test_units.py`, run with `run.py`), a planted motif
  fires only the correctly aligned unit (about 99% of the time). Misaligned units score about -20 bits, and random
  sequence goes above the threshold for about 0.1% of windows. So the sum of these relus behaves like the score of
  the true alignment.
- Dev evals showed that the forward orientation is the right one: dropping the reverse units changed nothing, and
  the forward units alone give AUPRC 0.52. Only the forward units are kept.
- The biology: every item already passes the motif threshold, but among motif matches, higher-affinity sites are
  much more often bound.

**Accessibility term (linear).** Weights, in logit per feature unit:
`dnase_100bp` +1.5, `dnase_motif` +0.5, `dnase_peak` +1.5, `dnase_peak_distance` -0.6 per log10 bp, and
`dnase_1kb` -1.5.
- Bound CTCF creates a strong, narrow DNase hypersensitive site, so local signal and overlap with a peak are the
  main evidence.
- The negative 1 kb weight, set against the positive 100 bp weight, works as a local-versus-regional contrast. A
  narrow peak right on the motif points to CTCF. Broad openness (promoters, enhancer clusters) contains many weak,
  unbound motif matches.

## Dev results (14,470 sites, 12.8% occupied; 9 of 10 evals used)
| # | change | AUPRC | AUROC |
|---|---|---|---|
| 1 | both strands, motif 0.25/bit, 1 kb weight 0 | 0.8126 | 0.9487 |
| 2 | forward strand only | 0.8125 | 0.9488 |
| 3 | motif only (no DNase) | 0.5187 | 0.7901 |
| 4 | motif 0.4/bit | 0.8215 | 0.9439 |
| 5 | motif 0.5/bit + distance penalty capped at log10 3 | 0.8153 | 0.9351 |
| 6 | (from 4) 1 kb weight +0.5 | 0.8150 | 0.9449 |
| 7 | 1 kb weight -0.5 | 0.8269 | 0.9423 |
| 8 | 1 kb weight -1.0 | 0.8307 | 0.9400 |
| 9 | 1 kb weight -1.5 (**final**) | **0.8332** | 0.9366 |

## Caveats
- The final model is eval 9. I stopped there because each step gave less AUPRC and cost some AUROC.
- Every setting was picked by its dev result. Several dev evals with small differences mean the test AUPRC will
  probably come in somewhat below 0.833.
- The threshold at score > 0 isn't calibrated: it calls 62% of sites occupied, against about 13% that truly are.
  Only the ranking was the goal.
- I left out the CTCF upstream motif module and any CpG or GC-content features, because I wasn't sure of their
  position or sign.
