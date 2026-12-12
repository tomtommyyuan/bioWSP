# Hand-written secondary-structure model (helix / strand / coil)

## What the model does
`weights.py` builds 18 filters. No weight was trained; all of them come from rules in the code.

1. **Three GOR-like class filters (helix, strand, coil).** Each one sums log-propensities over a window centred
   on the residue, weighted by a Gaussian that falls off with distance. The propensities are DSSP-style
   values written from memory (Chou-Fasman / later DSSP statistics: A, E, L, M, Q, K, R favour helix;
   V, I, Y, F, W, T, C favour strand; the coil propensity is set so that the class-weighted mean is 1).
   Each log-odds table is centred on a typical amino-acid composition, and scaled by 0.55 because
   neighbouring residues are correlated. The final widths are sigma 4 for helix (15 residues), 2.5 for strand
   (11 residues) and 3 for coil (13 residues). A large bias keeps the relu linear, and the matching constant is
   subtracted again in `b`.
   - Helix-specific changes to the window, by side of the residue:
     - Proline after the residue is penalised hard, because proline can only sit in the first turn of a helix.
     - Proline before the residue is tolerated.
     - N-cap residues (S, T, D, N) before the residue are tolerated.
     - Gly after the residue is tolerated (C' position).
     - Small dipole/charge terms: D/E are favoured near the N-terminus and K/R near the C-terminus.
   - Strand: proline near the centre gets an extra penalty.
2. **Chain-end filter.** It counts missing residues in a 9-wide window and gives coil a bonus near the termini.
3. **Amphipathic-helix moment.** It uses Fauchere-Pliska hydrophobicity projected onto a 100° period at 6
   phases, over 11 and 17 residues. The sum of the relu'd projections is about 2·|hydrophobic moment|.
   This moment adds to the helix score.
4. **Strand alternation moment.** It uses a 180° period over 7 residues; relu(+) + relu(−) = |alternation|.
   This adds to the strand score.
   - For items 3 and 4, the value each feature is expected to take on random sequence is worked out
     analytically and subtracted in `b`.
5. **Class offsets.** They are the log class priors (31.8 / 21.6 / 46.6 %) plus +0.4 for strand. Single-sequence
   evidence undercalls strand, and a strand-rich chain can't be told apart from its neighbours without it.

## Why I expect it to work
Single-sequence secondary-structure prediction gets most of its accuracy from local residue preferences
(GOR / Chou-Fasman), from periodic hydrophobic patterns, and from the proline/glycine rules for breaking
and capping helices. This model encodes exactly those. Published methods that use the single sequence
reach roughly 60–65 % Q3, and this model lands in that range.

## Dev results (10 evaluations used, in order)
| # | change | Q3 |
|---|--------|----|
| 1 | GOR-like baseline + chain ends | 0.5903 |
| 2 | strand offset +0.3 | 0.5927 |
| 3 | + helix (0.07) and strand (0.10) hydrophobic moments | 0.6085 |
| 4 | moments 0.12 / 0.16 | 0.6118 |
| 5 | + thresholded "region" detectors (no gain; removed afterwards) | 0.6118 |
| 6 | + 17-residue helix moment (0.06) | 0.6126 |
| 7 | strand moment 0.24, helix offset −0.05 (worse; reverted) | 0.6103 |
| 8 | strand window narrowed (sigma 3.5 → 2.5) | 0.6198 |
| 9 | coil window narrowed (sigma 4 → 3), strand offset 0.4 | 0.6290 |
| 10 | helix window narrowed (sigma 5 → 4) — **final** | **0.6299** |

Final dev scores: Q3 0.630, macro-F1 0.590. Helix recall 0.638 / precision 0.620, strand recall 0.369 /
precision 0.529, coil recall 0.749 / precision 0.665.

The dev evaluations were used to choose between a few hand-picked settings, 10 runs in all, so the dev
figure is slightly optimistic for the hidden test set. I expect the test Q3 to be around 61–63 %.
`mytest.py` is a small sanity script: it runs the model on myoglobin and ubiquitin through `run.py`.
