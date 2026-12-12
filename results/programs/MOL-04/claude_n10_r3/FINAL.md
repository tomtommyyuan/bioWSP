# Hand-written aqueous solubility model (AqSolDB, logS)

Final `weights.py` sha256 `16c235b7dd17` (dev evaluation 7).

## What the model does
`logS = W0·x + b + W2·relu(W1·x + b1)` with 16 non-zero linear weights and 4 hidden ReLU units, all set by hand.

**Linear core (ESOL / General Solubility Equation style).** Solubility = hydrophobicity (how well the solute likes
water versus itself in a liquid state) + a crystal-lattice (melting-point) penalty:
- `calc_logp` −0.75, `mol_wt` −0.0055 /Da (cavity size), `aromatic_proportion` −0.45, `n_rotatable` +0.03
  (flexible molecules melt lower), intercept 0.16.
- Melting-point proxies that Crippen logP doesn't capture: `n_aromatic_rings` −0.15, `amide` −0.35, `n_hbd` −0.1,
  `sulfonamide` −0.2, `aromatic_nh` −0.2 (H-bonded or planar stacked crystals dissolve poorly).
- Ionisable or very polar groups (measured solubility includes some ionisation): `carboxylic_acid` +0.25,
  `amine_aliphatic` +0.35, `amidine` +0.3, `sulfonic_acid` +1.0, `quaternary_n` +2.0, `hydroxyl` +0.1, `phenol` +0.3.

**Hidden units (piecewise-linear corrections):**
- `relu(-logP - 1)` × −0.5: below logP ≈ −1 the logP slope is halved, because polar solids such as sugars stay near
  1 M and do not keep getting more soluble.
- `relu(logP - 4)` × +0.3 and `relu(logP - 7)` × +0.2: the logP slope is softened for very lipophilic compounds.
  Crippen logP overshoots for large molecules, and measured values level off near the detection limits.
- `relu(MW - 400)` × +0.0045: the size penalty mostly saturates above 400 Da, so it doesn't double-count with logP for
  large molecules.

## Why I expect it to work
logP plus a melting-point term is the physically grounded GSE / ESOL form and generalises across scaffolds, because it
uses no scaffold-specific information. The non-linear units fix the main known failure of linear ESOL at the
extremes: large greasy molecules were predicted far too insoluble. Every weight has a physical sign and size that
doesn't depend on the dataset.

## Dev results (938 compounds; 9 of 10 evaluations used)
| # | change | RMSE | MAE | R² | Spearman | Pearson |
|---|---|---|---|---|---|---|
| 1 | linear ESOL-like + low-logP saturation | 1.473 | 1.031 | 0.630 | 0.857 | 0.818 |
| 2 | + soften logP > 5 and MW > 500 | 1.307 | 0.970 | 0.709 | 0.857 | 0.846 |
| 3 | stronger softening (logP > 4, > 7; MW > 400) | 1.302 | 0.971 | 0.711 | 0.858 | 0.850 |
| 4 | aromatic-ring penalty −0.3, intercept +0.2 (reverted) | 1.317 | 0.986 | 0.705 | 0.858 | 0.849 |
| 5 | intercept 0.05 (showed a bias of about +0.25 at 0.35) | 1.280 | 0.964 | 0.721 | 0.858 | 0.850 |
| 6 | sulfonic acid +2.5 (reverted) | 1.290 | 0.963 | 0.717 | 0.859 | 0.847 |
| **7** | **n_hbd −0.1, amide −0.35, rotatable +0.03 — final** | **1.272** | **0.954** | **0.724** | **0.859** | **0.853** |
| 8 | n_hbd −0.2 (reverted) | 1.277 | 0.962 | 0.722 | 0.859 | 0.852 |
| 9 | stronger acid/amine terms (same within noise; reverted) | 1.273 | 0.953 | 0.724 | 0.861 | 0.852 |

The final model is about 47% below the RMSE of always predicting the mean (2.43). With Pearson at 0.85, the
predictions are already close to the best achievable by recalibrating offset and scale (about 1.27), so the remaining
error is ranking error. That is mostly melting-point and crystal effects that 2D descriptors capture only roughly.
Dev was used only to choose among a few hand-set alternatives, so the test RMSE should be similar, perhaps a little
higher.

Note: two comment lines at the top of `HIDDEN` in `weights.py` are left over from an earlier version (they describe a
logP > 6 unit). I left them as they are so the file stays byte-identical to the one scored in evaluation 7.
