# Hand-written disorder model

`weights.py` builds 28 hand-set filters. Nothing was trained. Every weight comes from published amino-acid scales or
from simple counting rules. The disordered-minus-ordered score is a weighted sum of these features:

| # | Feature | Filter | Sign / weight |
|---|---------|--------|---------------|
| 1 | TOP-IDP disorder propensity (Campen et al. 2008), offset by +1 so the relu stays linear | w=1, mean over 15 / 41 / 65 | + 1.0 / 2.0 / 3.0 |
| 2 | Long-range composition: 31-wide TOP-IDP average, then mean over 65 (about 95 residues) | w=31, mean 65 | + 6.0 |
| 3 | Is there a strongly disorder-like stretch (31-wide TOP-IDP mean > 0.25) within about 50 residues? | w=31, bias -1.25, max 65 | + 4.0 |
| 4 | Absolute net charge per residue (K,R vs D,E), as two relus, one for each sign | w=31, mean 9 | + 3.0 |
| 5 | Mean Kyte-Doolittle hydropathy | w=1, mean 41 | − 0.15 |
| 6 | Hydrophobic clusters (≥4 of 7 residues from ILVFMWY) | w=7, mean 21 | − 0.25 |
| 7 | Density of aromatics and cysteines (W, F, Y, C: folded cores, disulfide domains) | w=21, mean 21 | − 0.3 |
| 8 | Low-complexity runs: one filter for each disorder-promoting residue (P S G E Q K A D R N, ≥4 of 9) and for 7 common residue pairs (PS, GS, PT, EK, RS, PA, QP; ≥8 of 11) | w=9 / 11, mean 15 | + 0.25 each |
| 9 | Chain termini: counts the window positions that fall past the chain end | w=31 all −1, bias 31, max 41 | + 0.10 per missing position |

The bias `b = (0, -13)` only sets the threshold for sensitivity and specificity. It does not affect the ranking.

## Why it should work
Disorder is mostly a matter of composition: IDRs have few bulky hydrophobic and aromatic residues and many
P/E/S/Q/K. They also tend to carry a high net charge and low hydropathy (the Uversky charge-hydropathy picture).
Labels come from DisProt (disordered) and PDB (ordered), so regions labelled disordered tend to be long, and ordered
labels sit on whole domains. That is why the long windows (65 to 95 residues) do most of the work. Chain termini are
more often disordered and missing from crystal structures. None of these features depend on homology, so they should
carry over to the non-homologous test set.

## Dev results (10 evaluations used)
| Eval | Change | AUPRC | AUROC |
|---|---|---|---|
| 1 | Baseline: TOP-IDP windows, charge, KD, hydrophobic/aromatic, low-complexity, termini 0.04 | 0.8657 | 0.8939 |
| 2 | + long-range (~95-residue) TOP-IDP feature, weight 3 | 0.8750 | 0.8967 |
| 3 | Long-range weight 6, short windows weighted down | 0.8777 | 0.8963 |
| 4 | Aromatic and hydrophobic-cluster weights doubled | 0.8755 | 0.8961 (reverted) |
| 5 | Charge weight doubled | 0.8718 | 0.8921 (reverted) |
| 6 | + max-pooled long TOP-IDP feature (weight 4, threshold 0.25) | 0.8814 | 0.8992 |
| 7 | That feature at weight 8, threshold 0.20 | 0.8802 | 0.8983 (reverted) |
| 8 | Termini weight 0.04 → 0.10 | 0.8824 | 0.9022 |
| 9 | Termini weight 0.20 | 0.8546 | 0.8942 (reverted) |
| 10 | Final file, same values as eval 8 (comment spacing only), re-checked | **0.8824** | **0.9022** |

Final dev scores: AUPRC 0.8824, AUROC 0.9022, sensitivity 0.7793, specificity 0.9079 (14,846 residues).

All the weight changes were small and guided by 9 dev evaluations. The dev set may therefore slightly overstate how
well the model does on the test set. The base rate of disordered residues is about 34%.
