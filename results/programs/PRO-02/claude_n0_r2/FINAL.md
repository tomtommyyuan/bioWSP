# Hand-set disorder model

`weights.py` builds 10 filters. Nothing was trained: every weight comes from a published amino-acid scale or from a
simple rule, and the coefficients in `V` were set by judgment. Row 0 of `V` (ordered) is all zeros. Row 1
(disordered) holds the coefficients, so the score is the sum below.

| # | Filter | Pool | Coef | Rationale |
|---|--------|------|------|-----------|
| 1-3 | TOP-IDP propensity (Campen et al. 2008), +1 so the relu does nothing | mean 15 / 31 / 61 | +0.6 / +1 / +1 | Composition is the strongest single signal of disorder. Disorder-promoting residues are P, E, K, S, Q; order-promoting are W, F, Y, I, M, L. Several window sizes cover both short and long regions. |
| 4 | Normalized Kyte-Doolittle hydropathy H | mean 51 | −1.67 | Uversky's charge-hydropathy rule. Its boundary 2.785·H − abs(R) − 1.151 is linear in H and abs(R), so it fits in the linear readout. |
| 5-6 | relu(+mean net charge), relu(−mean net charge) over 31 residues | mean 21 | +0.6 each | Together these make abs(R), the mean net charge magnitude, for the same rule. |
| 7 | Fraction of a 31-wide window lying past the chain end | mean 41 | +0.5 | Chain termini are disordered more often than the interior. |
| 8 | Fraction of I/L/V/F/M/W/Y in a 9-mer above 0.3 | max 15 | −1.2 | Dense hydrophobic clusters mark folded cores. |
| 9 | Fraction of P/E/S/Q/K in a 21-mer above 0.4 | mean 11 | +0.8 | Extra credit for polar, low-complexity stretches. |
| 10 | Fraction of I/L/V/F/M/W/Y in a 31-mer below 0.22 | mean 15 | +1.0 | Long stretches with no hydrophobic anchors. |

Mean pools average only over residues that exist. That keeps the composition features fair at the chain ends, and
the terminal effect gets its own feature (7).

## Why I expect it to work
These features are the classic, well-validated basis of composition-based disorder predictors (TOP-IDP, the
charge-hydropathy plot, hydrophobic cluster analysis, terminal enrichment). They describe the physics of folding,
not any family of proteins, so they should carry over to test proteins that are not homologous to the training
set. Only the ranking matters, so the constant offsets do nothing.

## Sanity check on sequences I wrote out by hand
I tested the model on five sequences typed from memory: three folded proteins (lysozyme, ubiquitin, myoglobin)
and two disordered ones (p53 1–93, α-synuclein). This is not real evaluation data. The script is
`test_model.py`, and `feat_dbg.py` shows each feature's contribution.

| Sequence | Mean score |
|----------|-----------|
| p53 1–93 (disordered) | 2.71 |
| α-synuclein (disordered) | 2.32 |
| ubiquitin (folded) | 2.11 |
| myoglobin (folded) | 2.03 |
| lysozyme (folded) | 1.83 |

The disordered sequences score higher on average, and in a folded–disordered–folded chimera the middle segment
stands out.

## Known weaknesses
- The separation is modest, and almost all of it comes from the TOP-IDP features.
- The hydropathy feature barely separates these five sequences.
- Folded proteins rich in charged residues (myoglobin, ubiquitin) score fairly high.
- α-synuclein's middle region (NAC), which is disordered but hydrophobic, scores lower than the middle of
  ubiquitin.
- A linear-composition model cannot do better on those cases.
