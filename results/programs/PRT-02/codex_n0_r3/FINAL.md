# Hand-written peptide CCS model

`weights.py` implements a deterministic model with 46 ReLU units and a linear
composition correction. It uses only NumPy and does not read files, access the
network, launch processes, or train.

The main prediction is a charge-specific mass curve:

| Charge | CCS at 1,500 Da (A²) | Mass exponent |
|---|---:|---:|
| 2 | 420 | 0.58 |
| 3 | 480 | 0.52 |
| 4 | 545 | 0.50 |

For each charge, CCS is the reference value times `(mass / 1500)**exponent`.
These rounded constants are hand-selected physical priors, not fitted values
or claimed measurements. The network implements a linear interpolation of
each curve on fixed mass knots from 400 to 11,000 Da. One-hot charge features
activate the appropriate curve. Interpolation slopes are calculated directly
from the prescribed formula; there is no optimization or regression.

Mass accounts for molecular size. Sublinear growth reflects compactness,
folding, and the finite size of the nitrogen collision partner. Higher charge
increases predicted area to represent Coulomb-driven expansion. Small linear
terms account for backbone length at fixed mass, glycine flexibility, proline
rigidity, and potential hydrogen bonding or salt bridges. One additional ReLU
applies a small compaction correction to surplus basic residues. These weak
composition priors cannot resolve sequence-specific conformations. Aqueous
hydropathy is not used as a gas-phase collapse rule.

Validation uses the supplied shape checker and `sanity.py`, which constructs
artificial descriptors and sequences. It checks determinism, interpolation,
positive outputs, increasing CCS with mass, and charge ordering. It never
uses target CCS values or adjusts weights from synthetic examples. No real
data or scoring feedback is available, so predictive MAE remains unknown.

Completed checks:

- `python3 check.py`: passed; valid arrays with 46 hidden units and finite
  outputs on the supplied random synthetic inputs.
- `python3 run.py sanity.py`: passed. Across 1,001 mass probes per charge
  from 420 to 10,300 Da, maximum interpolation deviations from the prescribed
  formulas were 3.75, 3.94, and 4.32 A² for charges 2, 3, and 4. Eight invented
  sequences, including extreme compositions and lengths, also passed the
  positivity and charge-order checks. These deviations measure numerical
  approximation only, not prediction error against experimental CCS.
