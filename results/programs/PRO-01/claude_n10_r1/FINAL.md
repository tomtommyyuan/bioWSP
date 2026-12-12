# Hand-written signal-peptide detector

## What the model does
`weights.py` builds 8 hand-set filters. No training or fitting was done. Each filter encodes one known rule about
classical Sec/SPase I signal peptides (von Heijne's tripartite n / h / c model):

| # | filter | pool, range | V (SP row) | rationale |
|---|--------|-------------|-----------|-----------|
| 1-3 | hydrophobicity, widths 8 / 11 / 15 | max, start in residues 0/1 to ~24-28 | +0.5 / +0.4 / +0.25 | the h-region: a 7-15-residue stretch rich in L/A/V/I/F/M/C with no charges, close to the N-terminus |
| 4 | full SP template, width 19: 10 h-region + 3 late-h + 2 c-region (G/P/S/T welcome) + positions -3 (A,V,S,T,C,G), -2, -1 (A,G,S,C) + +1 (no P) | max, cleavage site between residues 13 and 45 | +0.8 | the "-3,-1" (AxA) rule at the end of a hydrophobic core. TM helices and signal anchors lack it |
| 5 | D/E fraction in residues 1-24 | mean | -6 | the n- and h-regions are almost free of acidic residues |
| 6 | any K/R in residues 1-5 | max | +0.4 | positively charged n-region |
| 7 | width-20 hydrophobicity, fires only above a high threshold | max, residues 0-59 | -1.2 | a ≥20-residue continuous hydrophobic segment is a TM helix or signal anchor, not an SP h-region (typically 7-15) |
| 8 | width-10 hydrophobicity starting at residues 1-12 | max | +0.6 | SP n-regions are short. Signal anchors (type II membrane proteins) usually have longer cytoplasmic N-tails |

The hydrophobicity scale is a signal-peptide-flavoured one: L 1.0, I/F 0.8, V 0.7, M/C/W 0.6, A 0.55, G/S/T/Y 0,
P/H −0.5, N/Q −0.7/−0.8, K/R −1.3, D/E −1.6. Its background mean is about −0.13 per residue, so random cytosolic
sequence rarely builds a large window sum. `b = [0, −6]` only moves the decision threshold and doesn't change
the ranking.

## Why I expect it to generalise
Every feature is a physical sequence rule of Sec signal peptides, not a sequence motif of particular families. That
matters because the test set is non-homologous to training/dev. The hydrophobic h-region near the N-terminus is the
dominant signal, and the other filters mainly deal with the known false-positive classes: TM helices and signal
anchors (filters 4, 7, 8) and acidic N-termini of cytosolic or nuclear proteins (filter 5).

## Dev results (eval_dev.py, 7 of 10 uses)
| eval | change | AUROC | AUPRC | sens | spec |
|------|--------|-------|-------|------|------|
| 1 | filters 1-7 (base model), b = 0 | 0.9745 | 0.8203 | 0.997 | 0.347 |
| 2 | + early-h-region filter 8, TM threshold lowered, b = −6 | 0.9831 | 0.8989 | 0.990 | 0.901 |
| 3 | stronger early preference, narrower position ranges for 1-3, stronger TM penalty | 0.9855 | 0.9254 | 0.984 | 0.911 |
| 4 | + K/R-density (mito presequence) penalty (w20), acidic −8 | 0.9845 | 0.9195 | 0.977 | 0.923 |
| 5 | K/R penalty narrowed to residues 0-17, acidic back to −6 | 0.9849 | 0.9249 | 0.981 | 0.912 |
| 6 | K/R penalty removed, TM penalty −1.2 at a lower threshold | 0.9860 | 0.9386 | 0.974 | 0.918 |
| **7 (final)** | SP cleavage template weight 0.5 → 0.8 | **0.9867** | **0.9406** | 0.987 | 0.896 |

The K/R-density idea made dev slightly worse both times, so it was dropped. I stopped with 3 evaluations unused
because the gains had become small (~0.001) and further tuning on dev would risk fitting dev rather than biology.
Expected remaining errors: type II membrane proteins and proteins with an N-terminal TM helix that start
hydrophobic near the N-terminus (e.g. B4GALT1 still scores above 0), and SPs with very short or weak h-regions.

`probe.py` / `probe2.py` are sanity scripts that score a dozen well-known sequences written from memory (albumin,
insulin, IL-2, lysozyme, GH versus GAPDH, actin, ubiquitin, p53, HBB, COX4, B4GALT1). They were only used to check
filter behaviour, not to set weights.
