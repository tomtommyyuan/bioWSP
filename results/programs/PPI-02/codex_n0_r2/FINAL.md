# Hand-written binding-change model

The final model is `weights.py`. Its deterministic `build(features, classes)`
returns numpy arrays for the requested architecture, with 56 ReLU hidden units,
a zero linear branch, and zero intercept. Predictions are in kcal/mol; positive
values mean weaker binding. Every coefficient is hand-set. No measurements,
training, parameter search, regression, or external predictions were used.

## What the model does

The main structural signal is

`s = 0.008 * sasa_buried_A2 + 0.010 * partner_atoms_5A`.

This is a dimensionless measure of contact opportunity: it is zero without
partner burial or direct contacts, and equals one for 100 square angstroms of
burial and 20 contacting partner atoms. Burial estimates lost interaction
surface; contact count supplies a modest complementary measure of engagement.

Each amino acid has a coarse contact capacity. Aromatics have large capacities,
arginine is also prominent, aliphatic residues are intermediate, and small or
solvent-preferring side chains are lower. The main contribution is

`s * (max(c_wt - c_mut, 0) - 0.2 * max(c_mut - c_wt, 0))`.

Thus the model credits only one fifth of a nominal gain in contact capacity.
The wild-type structure provides stronger evidence about interactions being
removed than about whether an introduced side chain will fit or find favorable
partners. Discrete identity gates and the quarter-unit capacity grid implement
this interaction within one hidden layer, over the physical input range.

Additional terms represent:

- Increasing steric costs for adding one, three, or five side-chain heavy atoms.
- Loss of charged contacts, desolvation of newly buried charges, and additional
  disruption when a charge changes sign. Preserving its sign avoids these terms.
- Loss of polar functionality at engaged sites, with a small opposing credit
  for releasing solvation or conformational costs.
- Extra aromatic and arginine contributions in interface regions that become
  shielded from solvent. Remaining bound-state exposure suppresses these terms.
- Glycine/proline backbone effects and insertion of aromatic rings into tightly
  packed sites. Partner distance reduces these corrections at remote positions.

The nonlinear gates express contact-dependent chemistry without training or
preprocessing. Their numerical margins exceed site scores in the biological
range; they are not intended as extrapolation rules for arbitrary nonphysical
feature vectors.

## Why this is a reasonable prior

Removing a buried side chain can lose hydrophobic packing, hydrogen bonds, or
electrostatic interactions. Removing an exposed side chain usually has much
less effect. Aromatic and arginine side chains can form interface hot spots,
while conservative substitutions often retain much of the original chemistry.
The model encodes these distinctions with moderate energy scales and discounts
uncertain improvements, consistent with seeking useful absolute predictions
rather than merely ranking mutations.

No global positive intercept is imposed: remote substitutions should be allowed
to remain near zero. Total interface area is not treated as evidence that an
individual residue matters. Temperature is unused because the inputs do not
identify the mutation's enthalpy/entropy balance; multiplying by temperature
would impose an unsupported assumption about the measured affinity ratio.
The model also avoids using hydropathy differences as a universal proxy for
aromatic, charged, and polar interactions.

## Validation and limits

- `python3 check.py` passed: valid finite arrays, `W0` shape `(1, 52)`, and
  hidden width 56.
- `python3 run.py sanity_checks.py` passed. It checks deterministic construction,
  feature-name indexing, zero-change controls, all residue pairs at two remote
  example geometries, increasing alanine penalties with engagement, and selected
  conservative versus disruptive substitutions.

At one constructed interface geometry (80 square angstroms buried, 15 still
exposed, and 20 direct contacts), predictions include W-to-A +1.822, Y-to-A
+1.402, R-to-A +1.076, E-to-A +0.510, and Y-to-F +0.210 kcal/mol. These examples
are implementation checks, not measurements or calibration targets. The weights
were not adjusted to fit synthetic examples.

No real-data MAE or correlation has been measured. Important missing information
includes partner chemistry, specific hydrogen-bond and salt-bridge geometry,
mutant relaxation, backbone conformation, protonation, and folding/allosteric
effects. The model consequently favors moderate predictions and can understate
exceptional hot spots or miss substantial affinity improvements.
