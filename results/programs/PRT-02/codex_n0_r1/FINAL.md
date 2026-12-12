# Hand-written peptide collision cross section model

The final model is in `weights.py`. Its deterministic `build(features, classes)`
returns NumPy arrays for the specified linear-plus-ReLU architecture, with 49
hidden units. Every parameter comes from an explicit hand-chosen constant or
arithmetic applied to those constants. No data, fitting, optimization, or scoring
feedback was used. `build()` does not read files, access the network, or launch
processes.

## Size and charge

For neutral mass M in Da, the starting collision cross section is

    compact(M) = 75 + 2.50 * M^(2/3)       [angstrom squared]

The exponent reflects the approximate area-versus-volume relation of a compact
object. The coefficient and offset are heuristic estimates of a peptide's
effective collision envelope in nitrogen, rather than measured or fitted
quantities. This gives approximately 325, 403, and 472 square angstroms at
1,000, 1,500, and 2,000 Da for a doubly charged ion before composition corrections.
The baseline implicitly includes the effect of two charges.

Additional charges add the following areas:

    charge 2: 0
    charge 3: min(65 * (2000/M)^(1/3), 0.12*M)
    charge 4: min(135 * (2500/M)^(1/3), 0.20*M)

Electrostatic repulsion can open a peptide's conformation. The inverse-radius
dependence is a simple proxy for the weakening of that effect as the ion becomes
larger. The linear caps bound the extra area for very small peptides, which have
limited contour length. These formulas are physical priors, not an exact
electrostatic or conformational calculation.

Each charge-specific curve is interpolated at 17 fixed mass knots between 450
and 10,500 Da. A hinge-function representation encodes the resulting curves
directly in ReLU weights. Charge indicators activate only the appropriate curve;
the gating bound covers all specified peptides of up to 55 residues, including
carbamidomethylated cysteine. This uses 48 hidden units.

## Composition

A small correction for backbone length at fixed mass is
`1.8 * (length - (mass - 18.010565)/111)`. Weak, centered residue-count terms
represent glycine flexibility, proline turns, aromatic packing, polar contacts,
and differences between lysine and arginine. These corrections are deliberately
small because their effects depend on sequence and conformation. Centering uses
round, hand-chosen proteomic abundance estimates, not dataset statistics.

The last hidden unit adds `4 * max(charge - n_basic - 1, 0)` square angstroms.
It mildly favors expansion when the proton count exceeds the number of basic
side chains plus the N terminus. Features without a distinct role in these
priors have zero weights.

Mass should explain most size variation, while charge helps distinguish compact
and expanded ions of similar mass. Composition supplies a restrained adjustment.
This structure should be more informative than a constant prediction, but it
cannot resolve sequence order, specific protonation sites, or multiple gas-phase
conformers. Its absolute calibration remains an untested physical estimate.

## Validation

- `python3 check.py` passed: valid finite arrays, `W0` shape `(1, 31)`, and 49
  hidden units, within the limit of 64.
- `python3 run.py sanity_check.py` passed: deterministic builds, feature-order
  invariance, and 1,323 constructed ions across lengths 7–55 and charges 2–4.
  Predictions were finite and positive, increased with charge, and increased
  with added residues in each tested sequence family. The cases included
  glycine-, tryptophan-, cysteine-, and mixed-composition peptides.
- The synthetic checks have no measured or invented target CCS labels and do
  not modify any weights. No MAE, RMSE, R-squared, or correlation estimate is
  available without evaluation on the hidden data.
