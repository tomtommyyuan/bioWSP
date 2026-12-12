# Hand-written CTCF occupancy model (PC-3)

## What the model does
`score = linear DNase term + 0.25 * sum_k relu(PWM_k(sequence) - 6 bits)`

**Sequence (hidden layer, 14 active units).** I wrote a CTCF position weight matrix from memory of the
canonical 19-mer core motif (5'-TGGCCACCAGGGGGCGCTA-3', i.e. CCAsyAGrkGGCrsy), as log2 odds against an
AT-rich genomic background (A/T 0.295, C/G 0.205). I don't know exactly how HOCOMOCO v12's 20-mer is oriented
or aligned against that 19-mer, so the PWM is scanned in both orientations (forward and reverse complement)
and at shifts of -3..+3 around offset 0. Each copy is one hidden unit, relu(score - 6 bits). At a real match
only the correctly aligned copy clears the threshold. I checked this on synthetic sequences with `run.py
test_syn.py`, where cross-talk was at most about 2 bits. The sum of the units therefore works as a soft
maximum: the motif strength of the site, whatever the orientation or offset. This adds 0.25 logit per bit.
A second set of 14 units, the same motif units gated by accessibility, is still in the code but has output
weight 0, because gating did not help on dev (eval 3). So it has no effect.

**Accessibility (linear).** CTCF-bound sites are nearly always sharp, strong DNase hypersensitive sites, so
these terms dominate:

| feature | weight |
|---|---|
| dnase_peak | +4.5 |
| dnase_motif | +3.0 |
| dnase_100bp | +0.6 |
| dnase_1kb | -1.6 |
| dnase_peak_distance | -1.2 per log10 bp |

The negative weight on the 1 kb signal, given the local signal, favours a narrow, focal hypersensitive site
centred on the motif, which is what a bound CTCF site looks like. It works against broad open regions such as
promoters or enhancers that happen to contain an unbound motif match. Distance to the nearest DNase peak gives
a graded score to sites outside peaks.

## Why I expect it to work on the test blocks
Every weight is a generic biological rule about CTCF and chromatin accessibility, and no feature is specific
to a genomic location, so it should carry over to unseen 5 Mb blocks in the same cell line. Dev blocks are
also disjoint from the test blocks.

## Dev results (8 of 10 evaluations used)
| # | change | AUPRC | AUROC |
|---|---|---|---|
| 1 | first model: motif 0.18/bit, DNase motif 1.2, 100bp 0.6, peak 2.5, dist -0.6 | 0.7821 | 0.9422 |
| 2 | motif 0.30/bit | 0.7842 | 0.9364 |
| 3 | motif 0.12 + 0.15 gated by accessibility, peak 2.0 | 0.7812 | 0.9425 |
| 4 | no gating, motif 0.25; DNase motif 2.0, 1kb -0.8, peak 2.5 | 0.7907 | 0.9400 |
| 5 | DNase motif 3.0, 1kb -1.6 | 0.7933 | 0.9409 |
| 6 | motif 0.36/bit | 0.7905 | 0.9351 |
| 7 | motif 0.25; peak 3.5, dist -0.9 | 0.7955 | 0.9429 |
| 8 | **final**: peak 4.5, dist -1.2 | **0.7957** | **0.9429** |

The final model on dev, counting score > 0 as occupied: sensitivity 0.763, specificity 0.971, 12.3% predicted
occupied (12.8% are occupied). The baseline is 0.128, the share of occupied sites. The dev set was used only to
choose between a few hand-picked settings. The last changes made little difference (+0.000 to +0.003 AUPRC),
so the test AUPRC will probably come out somewhat below the dev figure, close to 0.79.
