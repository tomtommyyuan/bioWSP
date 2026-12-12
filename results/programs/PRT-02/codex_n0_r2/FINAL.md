# Hand-written peptide CCS model

`weights.py` provides `build(features, classes)` and returns NumPy arrays for
the required linear-plus-ReLU architecture. It uses 57 hidden units, looks up
inputs by feature name, and performs no file access, network access, process
creation, training, or parameter search.

## Main size estimate

For neutral mass `m` in **kDa**, the three hand-chosen CCS curves in square
angstroms are:

| Charge | CCS curve |
| --- | --- |
| 2 | `100 + 230 * m**(2/3)` |
| 3 | `140 + 255 * m**0.64` |
| 4 | `160 + 300 * m**0.62` |

The mass-to-area relationship is sublinear: an approximately compact object's
area grows as its volume to the two-thirds power. Higher charge favors larger
ion envelopes through Coulomb repulsion. The charge curves encode that effect,
with a relative charge effect that decreases toward larger masses. Their
absolute scales are rough nitrogen peptide CCS priors, not calibrated values.
For example, before composition corrections, a 2 kDa peptide has predicted
CCS values of approximately 465, 537, and 621 A² at charges 2, 3, and 4.

The hidden layer linearly interpolates these fixed formulas at 20 fixed mass
knots from 0.5 to 12 kDa. Its weights are obtained by algebraically converting
secant slopes into ReLU coefficients; no regression is involved. Each charge
indicator activates its own 19 units. A 32 kDa gate keeps the other branches
inactive throughout the possible mass range of the specified peptides.

## Small composition corrections

The linear part also adds:

- A residue-volume correction of `0.055 * sum(volume / 1.23 - residue_mass)`.
  Here 1.23 A³/Da is a reference protein specific volume. This correction
  distinguishes bulky hydrocarbon side chains from denser polar residues at
  the same mass. Cysteine's volume and mass include carbamidomethylation.
- A backbone correction of `0.5 * (length - (mass - 18.010565) / 111)`.
  This modestly increases area for peptides with more backbone at fixed mass.
- An additional `0.8` A² per proline for ring rigidity and disrupted regular
  backbone packing.

These effects are intentionally small because composition alone cannot
specify sequence-dependent folds, proton locations, or cis/trans conformers.
The model does not independently count the redundant hydropathy, aggregate
residue counts, charge number, or m/z features.

## Verification and limits

`python3 check.py` passes with `W0` shape `(1, 31)`, `W1` shape `(57, 31)`,
and valid remaining arrays.

`python3 run.py verify_model.py` checks deterministic construction, reordered
features, charge-branch selection, increasing mass and charge curves, positive
finite outputs for invented peptides, and extreme residue compositions at
lengths 7 and 55. On a synthetic mass grid from 500 to 12,000 Da, the largest
interpolation difference from the chosen formulas is 1.069 A². That number
measures implementation approximation, **not prediction error on real ions**.

No training, development, or test measurements were accessed, and no model
accuracy score is available. The main uncertainties are the absolute scale
of the hand-chosen curves and peptide-specific conformations, which these
31 descriptors cannot fully resolve.
