# Final model

`weights.py` implements a deterministic, hand-written NumPy model with 56 ReLU
units. The output is binding ΔΔG in kcal/mol: positive means weaker binding.
`W0` is zero; the bias is 0.04. All parameters are explicit constants or algebraic
combinations of those constants and feature names. The builder does not read
files, use a network, start processes, or train anything.

## Physical model

Let B denote the surface buried by the partner, S the surface still exposed in
the complex, N the number of partner atoms within 5 Å, O the number of own-side
atoms within 8 Å, d the change in side-chain heavy-atom count, and q the change
in formal charge. Define:

- Interface engagement: z = 0.012 B + 0.006 N.
- Backbone environment: t = 0.006 B + 0.012 N + 0.001 O.
- Residue contributions e(AA): the explicit 20-entry table in `weights.py`,
  relative to alanine. Aromatic residues have large contributions; charged and
  polar residues can lose favorable interactions too.

On physical inputs, the prediction is the sum of:

1. A small baseline, 0.04.
2. The residue contribution difference,
   [e(WT) − e(mutant)] × clip(z, 0, 1.8).
3. A modest native-interface disruption prior, 0.36 × clip(z, 0, 0.5).
4. An interface-core cost, max(0.004 B − 0.002 S − 0.08, 0). Deeply occluded
   sites have less opportunity for solvent to compensate for a perturbation.
5. A size-accommodation cost, 2 × min(z, 0.20 × max(d, 0)). Assigning a favorable
   chemistry to a larger mutant side chain does not establish that it fits.
6. A charge-change cost, 0.15 × min(z, |q|). This is deliberately modest because
   the inputs do not identify the partner's charges or hydrogen-bond geometry.
7. A backbone term, clip(t, 0, 1) multiplied by the sum of indicators weighted
   0.35 for mutant glycine, 0.85 for mutant proline, 0.15 for wild-type glycine,
   and 0.20 for wild-type proline.

These expressions are encoded directly as affine/ReLU units, without additional
inference-time operations. For example, for a binary identity I,
ReLU(z) − ReLU(z − cI) = I × clip(z, 0, c). The shared ReLU(z) terms cancel in
the wild-type/mutant contribution difference.

Burial supplies most of the contact signal because it measures the surface
actually occluded by binding. Contact counts provide a smaller geometric
correction. Saturation restrains extrapolation. Mutations away from the interface
return 0.04 unless glycine or proline introduces a small backbone contribution.
Some conservative or favorable replacements can have negative predictions.

The model omits temperature scaling because measurement temperature alone does
not determine the mutation's enthalpy and entropy. It also omits a separate
hydropathy-difference term: transferring a residue into a protein interface is
not equivalent to transferring it between bulk solvents. Global interface area
has no imposed effect without a justified relationship to a local substitution.

## Development evaluations

Nine of the ten permitted evaluations were used. Each candidate was constructed
manually from physical assumptions. No optimizer, regression, gradient step,
synthetic-data fitting, or access to individual measurements was used. Aggregate
dev scores were used to compare the hand-written candidates.

| Call | Candidate | MAE | RMSE | R² | Spearman | Pearson |
|---|---|---:|---:|---:|---:|---:|
| 1 | Initial interface/residue model | 0.779 | 1.148 | 0.0315 | 0.3526 | 0.3947 |
| 2 | Supplied training-median baseline, constant 0.27 | 0.879 | 1.285 | -0.2135 | 0.0000 | 0.0000 |
| 3 | Stronger size-accommodation cost and charge-change cost | 0.771 | 1.174 | -0.0136 | 0.3097 | 0.3152 |
| 4 | Call 3 with contribution saturation at 1.0 | 0.779 | 1.202 | -0.0615 | 0.2559 | 0.2294 |
| 5 | Saturation restored to 1.8; more balanced polar/aromatic contributions | 0.737 | 1.127 | 0.0653 | 0.3111 | 0.3740 |
| 6 | Call 5 with burial-dominated engagement | 0.733 | 1.123 | 0.0722 | 0.3279 | 0.3809 |
| 7 | Call 6 plus a deletion/cavity cost | 0.747 | 1.132 | 0.0577 | 0.3347 | 0.3792 |
| 8 | Cavity cost removed; charge-change coefficient reduced to 0.15 | 0.733 | 1.117 | 0.0829 | 0.3486 | 0.3979 |
| **9** | **Call 8 plus the interface-core cost; final model** | **0.698** | **1.080** | **0.1427** | **0.3801** | **0.4522** |

MAE and RMSE are in kcal/mol. Each evaluation contains 42 measurements. The final
evaluated `weights.py` SHA-256 prefix is `9d323cdaf8dc`. Its dev MAE is 0.181
kcal/mol lower than the supplied constant-median baseline. This is a dev-selected
result; hidden-test performance has not been measured.

## Validation

- `python3 check.py` checks the required shapes, finite values, sandboxed build,
  and predictions on random synthetic inputs.
- `python3 run.py test_model.py` checks deterministic weights and physically
  motivated synthetic cases: burial dependence, aromatic versus small-side-chain
  deletion, conservative substitution, interface-core exposure, and near-zero
  remote effects across all non-glycine/proline residue substitutions.

The synthetic examples are checks of behavior, not observations or fitting data.
The principal limitations are missing mutant geometry, partner chemistry,
hydrogen-bond orientations, conformational changes, and assay-specific effects.
