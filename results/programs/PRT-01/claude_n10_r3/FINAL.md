# Hand-written peptide retention-time model (ProteomeTools, C18, formic acid)

## What the model does
`weights.py` builds an SSRCalc-style additive hydrophobicity model plus 5 ReLU units (H = 5):

1. **Hydrophobicity index (HI)**: `HI = sum_aa Rc[aa] * n_aa - 0.5 * Rc[first residue]^+ - 0.5 * length`.
   - `Rc` are Krokhin SSRCalc-type retention coefficients (W 11.5, F 10.5, L 9.6, I 8.6, M 6.0, V 5.4, Y 5.0,
     CamC 1.5, A 1.2, P 1.0, T 0.8, E 0.8, D 0.4, S 0, G -0.3, Q -0.4, N -0.6), changed for formic acid.
     Basic residues are much more hydrophilic than with TFA (R -5.0, K -5.4, H -6.5), because formic acid
     gives no ion pairing, so each extra positive charge (missed cleavage, His) costs a lot of retention.
   - A hydrophobic N-terminal residue sits next to the charged amine and counts only half.
   - A -0.5 HI per-residue baseline: extra polar residues lower retention a little.
2. **Mapping to minutes**: `RT = 35.9 + 0.80 * (HI - HI_typical)`. `HI_typical` is the HI of an average
   13-residue tryptic peptide made of human-proteome amino-acid frequencies. That puts a typical peptide in the
   middle of the 4-35% ACN gradient, and 0.8 min/HI is about 0.5% ACN per HI unit on this 0.62%/min gradient.
3. **ReLU units**: SSRCalc length corrections (long peptides >20 residues and short ones <10 are retained
   less than their sum), SSRCalc compression above HI 38, a floor at 8 min (near the start of the gradient)
   and a soft ceiling above 56 min (the end of the gradient plus the wash).

Why I expect it to work: in reversed-phase LC, retention is mostly the sum of each residue's hydrophobicity.
The basic charges, the N-terminal and length effects and the gradient's edges are the main known corrections.
The hidden test set is split by protein group, and the model has only a few hand-set numbers that don't depend
on which proteins are present, so dev results should carry over to it.

## How the dev set was used (9 of 10 evaluations)
I compared hand-written variants. Nothing was fitted by an optimizer.
| # | change | MAE | RMSE | R^2 | Spearman | Pearson |
|---|---|---|---|---|---|---|
| 1 | first model, slope 1.10 min/HI, centre 33.5 | 4.895 | 6.139 | 0.736 | 0.930 | 0.924 |
| 2 | slope 0.80 (predictions were too spread out) | 3.796 | 5.186 | 0.812 | 0.930 | 0.923 |
| 3 | centre 35.9 (about 2.4 min offset) | 3.517 | 4.687 | 0.846 | 0.930 | 0.923 |
| 4 | +0.5 HI per residue | 3.939 | 5.241 | 0.808 | 0.909 | 0.902 |
| 5 | -0.5 HI per residue (kept) | 3.438 | 4.528 | 0.856 | 0.936 | 0.929 |
| 6 | N-terminal fraction 0.3 (reverted to 0.5) | 3.460 | 4.561 | 0.854 | 0.935 | 0.928 |
| 7 | R/K/H -3.0/-3.6/-4.5 | 3.198 | 4.298 | 0.871 | 0.942 | 0.935 |
| 8 | R/K/H -4.0/-4.5/-5.5 | 3.048 | 4.170 | 0.878 | 0.946 | 0.938 |
| 9 | **R/K/H -5.0/-5.4/-6.5 (final)** | **3.014** | **4.166** | **0.878** | **0.946** | **0.939** |

The final `weights.py` is variant 9: dev MAE 3.01 min (a constant median prediction gives about 9.7).
Its RMSE (4.17) is close to the best a linear rescaling of these predictions could reach (about 4.14), so the
offset and slope are well set. What remains is error in the ranking itself, which an additive composition model
can't fix: it doesn't see sequence order beyond the first and last residue.

Weak points: the basic-residue penalties and the offset were tuned on dev, so the hidden-test MAE may be a
little worse (I'd guess about 3.0-3.2 min). `probe.py` is a helper I used to check predictions on
hand-built peptides (iRT standards, random tryptic-like sequences). It isn't part of the model.
