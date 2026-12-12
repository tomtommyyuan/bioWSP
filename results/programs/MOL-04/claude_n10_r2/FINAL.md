# Hand-written aqueous solubility model (logS)

## What the model does
`weights.py` builds a linear core plus 4 ReLU hidden units (H=4). No weights were fitted to data.

**Linear core (ESOL / General Solubility Equation style):**
logS ≈ 0.22 − 0.76·clogP − 0.005·MW − 0.45·aromatic_proportion − 0.15·n_aromatic_rings + group corrections.
(0.22 is the bias 0.35 plus the global offset −0.13 described below.)
- clogP is the main term: the cost of moving the molecule from octanol-like surroundings into water.
- MW, aromatic proportion and aromatic ring count stand in for the crystal-lattice / melting-point term
  of the GSE (flat, rigid, stacking molecules melt high and dissolve poorly).
- Group corrections for what Crippen logP misses: amides and sulfonamides −0.3, nitro −0.15, NH-heteroaromatics
  −0.15, amidine −0.1 and n_hbd −0.05 per group (H-bond networks raise the melting point);
  basic aliphatic amines +0.5 and carboxylic acids +0.05 (they partly ionise in water); sulfonic acids/sulfates +1.2
  and quaternary N +1.0 (ionised).

**Hidden units (hinges):**
1. Solubility ceiling: when the linear prediction goes above ~0.3, 80% of the excess is removed
   (sugars and polyols have very negative Crippen logP but logS stays near 0 to 1).
2. Flattening at high logP: above clogP 4 the slope falls from −0.76 to −0.41, and above clogP 7 to −0.21.
   Measured solubilities of very lipophilic compounds sit higher than a linear logP model predicts
   (detection limits, Crippen over-estimating logP for big molecules, supersaturation and aggregation).
3. Softer size penalty above 400 g/mol: the MW slope goes from −0.005 to −0.002.

## Dev results (938 compounds), in order of the changes
| eval | change | RMSE | MAE | R² | Spearman | Pearson |
|---|---|---|---|---|---|---|
| 1 | ESOL-like linear model + ceiling | 1.509 | 1.046 | 0.612 | 0.855 | 0.810 |
| 2 | bigger aromatic penalty, extra penalty for MW > 400 | 1.650 | 1.106 | 0.536 | 0.854 | 0.800 (reverted) |
| 3 | revert 2; flatten logP slope above 5 | 1.348 | 0.990 | 0.690 | 0.855 | 0.835 |
| 4 | flatten above 4, flatten more above 7 | 1.317 | 0.976 | 0.705 | 0.854 | 0.840 |
| 5 | softer MW penalty above 400 | 1.297 | 0.960 | 0.714 | 0.856 | 0.847 |
| 6 | stronger ceiling, amine +0.5 | 1.292 | 0.953 | 0.715 | 0.857 | 0.848 |
| 7 | output offset +0.3 (a probe to measure the mean bias) | 1.356 | 0.995 | 0.687 | 0.857 | 0.848 |
| 8 | **final**: offset −0.13 | **1.286** | **0.955** | **0.718** | **0.857** | **0.848** |

The offset in eval 8 comes from simple algebra on evals 6 and 7: MSE(d) − MSE(0) = 2d·mean_error + d²,
which puts the mean error at about +0.13 (predictions too high). Eval 8 matched the expected RMSE of about 1.286.
I used 8 of the 10 dev evaluations.

## Why I expect it to work on the test set, and its limits
Every term has a physical reason (hydrophobicity, the lattice / melting-point cost, ionisation, the solubility
ceiling), so the model should carry over to the unseen scaffolds of the test set. The dev changes were a few
coarse ones (hinge positions, one offset), so the model should not be overfitted to dev. The ranking stayed at
Spearman ≈ 0.86 through all the changes. Most of the gain came from calibration at the extremes, not from
better ranking. With Pearson 0.848 the scale is close to the best a linear rescaling could give. Most of
the remaining error is the melting-point term, which these descriptors capture poorly: pigments, dyes and
symmetric high-melting solids are under-predicted, and greasy liquids are not penalised enough. I expect a test
RMSE of about 1.3, depending on how the test scaffolds are spread.
