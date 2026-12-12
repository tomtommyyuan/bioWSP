# Hand-written disorder model

## What the model does
`weights.py` builds 19 filters. Their outputs are added linearly into a disorder score; the `ordered` row is all zero.

1. **Disorder propensity at several scales (most of the weight).** The per-residue values are the TOP-IDP scale
   (Campen et al. 2008): W, F, Y, I, M, L promote order; P, E, K, S, Q promote disorder. They are averaged over
   15 residues (weight 0.2), 41 residues (0.8) and about 97 residues (9.0). The ~97-residue scale is a 32-wide
   uniform filter followed by a 65-wide mean pool. A bias of +1 keeps the relu in its linear range.
   The long scale is weighted heavily because DisProt regions and PDB-resolved domains are long stretches, so
   smoothing a lot gives better per-residue ranking.
2. **Ordered core nearby** (weight −3): relu(0.12 − mean propensity over 32 residues), max-pooled over 65. It
   lowers the score of residues next to a clearly order-prone, domain-like segment.
3. **Chain termini** (weight 0.10 per missing position): a 32-wide filter with all weights −1 and bias 32 counts
   the window positions that fall past the chain end, mean-pooled over 65. Termini are often disordered.
4. **Net charge** (Uversky/FoldIndex idea): relu(+net charge) and relu(−net charge) per residue over 32 residues,
   mean-pooled over 33 (weight 4 each). High |net charge| favours disorder.
5. **Low complexity / compositional bias**: for each of P, S, G, Q, E, K, A, R, D, N, T, a filter fires when that
   one residue type appears more than 7 times in 21 residues. It is max-pooled over 9 (weight 0.15).
6. **Hydrophobic core** (weight −0.5): a strongly hydrophobic 11-residue stretch (Kyte–Doolittle mean > 1),
   max-pooled over 21, favours order.

`b` = −11.3 on the disordered row. It only sets the decision threshold; the ranking and AUPRC don't depend on it.

## Why I expect it to work
Intrinsic disorder is mostly a property of composition. Disordered regions have few bulky hydrophobic and
aromatic residues, many P/E/K/S/Q, high net charge and low sequence complexity. Disordered regions and folded
domains both span tens to hundreds of residues. Every number is taken from published scales or set by hand; none
was fitted. The only "tuning" was a handful of choices made from the dev scores below. The features are generic
physics and chemistry, not protein-specific, so they should carry over to non-homologous test proteins.

## Dev results (python3 eval_dev.py, 8 of 10 runs used)
| run | change | AUPRC | AUROC |
|---|---|---|---|
| 1 | baseline (scale weights 2/3/3, terminal 0.04, charge over 21) | 0.8569 | 0.8790 |
| 2 | more weight on long scale (1/2/6) | 0.8713 | 0.8867 |
| 3 | long scale 0.5/1.5/8 + ordered-core-nearby filter | 0.8731 | 0.8863 |
| 4 | net charge over 32+33, weight 4 | 0.8731 | 0.8865 |
| 5 | Cys made order-promoting (−0.35) — **worse, reverted** | 0.8600 | 0.8720 |
| 6 | terminal weight 0.04 → 0.10 | 0.8744 | 0.8880 |
| 7 | hydrophobic-core weight −1.5 — **worse, reverted**; offset −11.8 | 0.8662 | 0.8800 |
| 8 | **final**: core −0.5, scales 0.2/0.8/9, offset −11.3 | **0.8751** | **0.8880** |

Final model at the built-in threshold: sensitivity 0.785, specificity 0.863. Most of the gain came from step 2,
long-range smoothing of the propensity; the other changes moved AUPRC by about ±0.01 or less. Dev was used
8 times to choose among options, so its AUPRC is probably a little optimistic for the test set.
