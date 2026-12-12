# Hand-written signal peptide detector

All weights come from the textbook picture of a Sec/SPI signal peptide: a positively charged **n-region**, then
a hydrophobic **h-region** of about 7–15 residues, then a polar **c-region** that ends in a cleavage site following
the von Heijne (-3, -1) rule. Nothing was trained or fitted.

## Filters (`weights.py`)
A per-residue hydrophobicity scale (`HYD`) sets the h-region weights. It is ordered by Leu dominance: L, I, F, V > M, W, A, C > G, Y, T, S ≈ 0, with P, H, N, Q negative and the charged residues D, E, K, R strongly negative.

| # | filter | read over | pool | V weight |
|---|--------|-----------|------|---------|
| 1 | 10-residue hydrophobic core (bias -3) | starts at 0–35 | max | +0.2 |
| 2 | same hydrophobic core, but must start early (short n-region) | starts at 0–15 | max | +1.0 |
| 3 | 7 hydrophobic, 3-residue polar/G/P c-region, then -3 (A,V,S,T,G,C,L,I), -2, -1 (A,G,S,C,T), +1 (no Pro); aromatic, charged and Pro residues are penalised at -3 and -1 | 0–35 | max | +0.9 |
| 4 | same as 3, with 8 hydrophobic residues and a 1-residue c-region | 0–37 | max | +0.9 |
| 5 | n-region: K/R in residues 1–6 count for, D/E against | position 1 | max | +0.4 |
| 6 | **membrane anchor penalty**: 18-residue hydrophobic stretch (bias -10.5, so it only fires on segments as long and hydrophobic as a membrane helix) | 0–52 | max | -2.5 |
| 7 | **mitochondrial presequence penalty**: Arg/Lys-rich, acidic-free first 20 residues | position 1 | max | -1.0 |

The score is `signal_peptide − no_signal_peptide = V[1]·z` (V[0] = 0, b = 0).

**Why I expect it to work:** cytosolic and nuclear proteins have no long hydrophobic stretch near the N-terminus,
so filters 1–4 stay near zero for them. The negatives most likely to be confused with signal peptides are membrane
proteins whose first membrane helix sits near the N-terminus (type II / signal-anchor proteins). Three things tell
these apart: their hydrophobic stretch is longer (filter 6), it usually starts later (filter 2 versus filter 1), and
it lacks an A-X-A-like cleavage site (filters 3 and 4). These are general properties of signal peptides, not of any
particular protein family, so they should hold on a test set that is not homologous to the dev set.

## Dev results (7 of the 10 allowed evaluations used)
| step | change | AUROC | AUPRC |
|------|--------|-------|-------|
| 1 | h-core + cleavage + n-region + 20-residue membrane penalty | 0.9698 | 0.7785 |
| 2 | added early-start h-core filter | 0.9823 | 0.8755 |
| 3 | weighted the early filter more heavily | 0.9830 | 0.8803 |
| 4 | added the mitochondrial presequence penalty | 0.9828 | 0.8815 |
| 5 | membrane penalty: 18-residue window, bias -10.5 | 0.9860 | 0.9140 |
| 6 | membrane penalty weight raised from -1.5 to -2.5 | 0.9871 | 0.9223 |
| 7 | cleavage-site filter weights raised from 0.6 to 0.9 (**final**) | **0.9874** | 0.9209 |

At the final model's zero threshold, sensitivity is 1.00 and specificity is 0.49. The threshold is set low
because only the ranking (AUROC) is scored. I stopped after small, biologically motivated changes so as not to
overfit the dev set.

`mytest.py` is a small sanity check (run with `python3 run.py mytest.py`). It scores a few signal-peptide and
non-signal-peptide sequences written from memory, plus random sequences.
