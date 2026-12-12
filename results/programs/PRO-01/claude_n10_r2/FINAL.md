# Hand-written secretory signal peptide detector

## What the model does
Five hand-set filters on the first 70 residues, combined linearly into the `signal_peptide` score
(the `no_signal_peptide` row is zero):

| # | filter | width / range | pool | weight in score |
|---|--------|---------------|------|-----------------|
| 1 | h-region: per-residue SP-hydrophobicity scale (Leu 1.0; V/I/F 0.7; A/M/C/W ~0.55; G/S/T ~0; P -0.4; N/Q/H < 0; D/E/K/R about -1.5), bias -3 | width 8, start 1-21 | max | +1.0 |
| 2 | same scale, longer core, bias -4.5 | width 12, start 1-19 | max | +0.7 |
| 3 | end of h-region + cleavage site: 9 hydrophobic positions, then -5/-4 (G/P/S/T favoured), -3 (A>V>S/C>T), -2 (anything except P), -1 (A>G>S/C, P/large/charged forbidden), +1 (no P), bias -3 | width 17, -1 residue at positions 12-44 | max | +1.0 |
| 4 | long transmembrane segment: Kyte-Doolittle/4.5 summed over 20 residues, bias -9 (fires only for a very hydrophobic 20-residue window) | width 20, anywhere | max | -2.0 |
| 5 | acidic residues (D/E) in positions 1-11 (signal-peptide n-regions almost never have them) | width 1 | mean | -8.0 |

## Why it should work
A Sec/SPI signal peptide has three parts: a short n-region with no acidic residues, a 7-15 residue
Leu-rich hydrophobic h-region near the N-terminus, and a polar c-region ending in a small-residue
"A-X-A" cleavage site, 14-46 residues from the start. Filters 1-3 find these parts.
The main false positives are proteins whose N-terminal hydrophobic segment is an uncleaved signal
anchor or a transmembrane helix (type II / multi-pass membrane proteins). These are longer and more
hydrophobic overall, and they often sit further in, so filter 4 penalises them and filters 1-2 only
look near the N-terminus. Cytoplasmic, nuclear and mitochondrial proteins have no such hydrophobic
core, so they score low. Every feature is general sequence knowledge rather than family-specific, so it
should carry over to the non-homologous test set.

## Dev results (`python3 eval_dev.py`, 9 of 10 runs used)
| run | change | AUROC | AUPRC |
|-----|--------|-------|-------|
| 1 | initial model (h-region start up to 29, TM weight -0.5, acid weight -3) | 0.9807 | 0.8840 |
| 2 | cleavage weight 2.0 | 0.9796 | 0.8750 (reverted) |
| 3 | h-region start limited to positions 1-21 / 1-19 | 0.9825 | 0.9000 |
| 4 | TM weight -1.0 | 0.9846 | 0.9281 |
| 5 | TM weight -2.0 | 0.9865 | 0.9413 |
| 6 | TM weight -3.0 | 0.9853 | 0.9387 |
| 7 | TM -3.0, acid weight -8 | 0.9859 | 0.9424 |
| 8 | **TM -2.0, acid -8 (final)** | **0.9870** | **0.9449** |
| 9 | + n-region K/R bonus | 0.9863 | 0.9429 (reverted) |

Final model (weights.py sha256 01de32832d99): AUROC 0.9870, AUPRC 0.9449, sensitivity 0.9838,
specificity 0.9331 at score 0 on the 2,089 dev proteins. The threshold is not tuned, and only the
ranking counts for AUROC. The weight changes in runs 2-9 were picked by looking at dev scores, so the
dev number is slightly optimistic.
