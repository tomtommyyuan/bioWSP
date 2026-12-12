# Hand-written signal-peptide detector

`weights.py` builds a 9-filter convolutional model. I set every weight by hand from the textbook (von Heijne)
picture of a Sec/SPI signal peptide. Nothing was fitted.

## Filters (signal_peptide score = sum of coefficient × pooled activation, minus 3)
| # | What it detects | Window / range | Coef |
|---|---|---|---|
| 1 | Hydrophobic core (h-region): an 8-residue window on a Leu-heavy h-region propensity scale (L > I,F,V > A,M,W,C; charged residues strongly negative), threshold 3 | starts 1–25 | +0.6 |
| 2 | The same with a 12-residue window and a stricter threshold (long, clean cores) | starts 1–21 | +0.4 |
| 3 | A hydrophobic core that **starts early** (short n-region, core within residues 1–15) | starts 1–8 | +0.8 |
| 4 | Cleavage site: the end of the h-region, then a polar c-region, then the −3/−1 rule (small neutral residues, Ala best, at −3 and −1; no Pro from −3 to +1) | cleavage at residue 14–42 | +0.7 |
| 5 | No Asp/Glu in residues 1–19 (n- and h-regions carry no acidic residues) | fixed | +0.7 |
| 6 | Positive n-region: K/R minus D/E in residues 1–6 | fixed | +0.3 |
| 7 | 18-residue stretch that is hydrophobic all the way through (looks like a transmembrane helix, not an SP core) | anywhere | −0.5 |
| 8 | Hydrophobic stretch deep in the window, residues 30–70 (internal TM helices) | starts 30–60 | −0.15 |
| 9 | Many charged residues in residues 1–29 (nuclear, cytoplasmic or mitochondrial N-termini) | fixed | −0.4 |

## Why I expect it to work
Signal peptides vary a lot in sequence but very little in their physical features: a short, often positively
charged n-region, a hydrophobic core of 7–15 residues near the N-terminus, and a small-residue cleavage motif.
Because the model scores those features and not particular sequence motifs, it should carry over to the
non-homologous test proteins. Most negatives (cytoplasmic, nuclear and mitochondrial proteins) have no
hydrophobic stretch near the N-terminus, so filters 1–3 score them zero.

Membrane proteins whose hydrophobic segment is not cleaved are the hard case: signal anchors (type II membrane
proteins) and N-terminal transmembrane helices. Three things push them down: the reward for a core that starts
early (anchors often have longer cytoplasmic tails), the penalty for TM-length hydrophobic stretches, and the
cleavage-site term. They will still be the main source of false positives.

## Sanity check (not real data)
`test_known.py` (run with `python3 run.py test_known.py`) scores 20 proteins whose first 70 residues I wrote from
memory, so some sequences may be slightly off:
- 9 secreted or signal-peptide proteins: insulin, albumin, lysozyme, growth hormone, transferrin, α1-antitrypsin,
  IL-2, ApoA-I and EGFR.
- 11 proteins without one: actin, GAPDH, ubiquitin, histone H3, p53, calmodulin, tubulin, rhodopsin, mitochondrial
  OTC, and the type II anchors ST6GAL1 and B4GALT1.

All nine signal-peptide proteins score above every negative, but the margin is thin: IL-2, the lowest at 5.65,
is just above the ST6GAL1 signal anchor (5.36), which is the top negative. The next negative is B4GALT1 at 2.80, and the rest are
at 0.66 or below. This check only shows that the model behaves as intended. It is not an estimate of test
performance.
