The final model is a deterministic, hand-written 62-unit ReLU network in
`weights.py`. Positive output means weaker binding, in kcal/mol. No weights
were fitted, and no measurements or external files are read by `build()`.

The main estimate is the loss of a wild-type side chain's interface contacts.
Buried surface area drives this estimate, nearby partner atoms strengthen the
evidence, and remaining solvent exposure reduces it slightly. Contributions
saturate instead of extrapolating indefinitely. Aromatic residues and arginine
have larger loss scales; small polar residues have smaller ones. These are
moderate effective binding-energy priors, not isolated bond energies.

For each wild-type residue, a table generated from side-chain atom counts and
chemical similarity estimates how much interaction the mutant can retain.
Alanine removes the interaction beyond its methyl group. Conservative changes
preserve much of it. Two ReLUs per residue implement a capped contact-loss
function; retained chemistry raises the burial threshold for a predicted loss.
Identical-residue controls give zero.

Smaller terms account for charge reversal, introduction of a buried charge,
glycine/proline backbone effects, crowded side-chain enlargement, and dense
aromatic/arginine hot spots. Adding nonpolar surface can give a small favorable
prediction. Such gains are deliberately modest because the mutant's geometry
is unknown. Distant, unburied substitutions default to zero.

The model uses no global offset, interface-size correction, or temperature
coefficient. Temperature without mutation-specific enthalpy and entropy does
not determine the temperature dependence of binding. The supplied property
deltas are redundant with residue identities; the model uses those identities
to distinguish, for example, aromatic rings from charged side chains.

This should capture broad trends in alanine scans and reduce overprediction
for exposed sites and conservative substitutions. Partner chemistry, hydrogen
bond geometry, backbone conformation, mutant relaxation, protonation, and
allostery remain unknown. Consequently, strong affinity improvements and rare
large structural disruptions will be difficult to predict. There is no measured
accuracy estimate: validation uses only the supplied checker and synthetic
physical sanity checks, with no optimization or fitting.

Validation: `python3 check.py` passes with H=62. Running
`python3 run.py sanity_checks.py` passes checks for finite, deterministic weights,
unchanged-residue controls, all 400 residue pairs at a distant exposed site,
increasing alanine-scan loss with increasing burial, conservative replacements,
charge reversal, and feature-order independence. The synthetic examples are
illustrations of the rules, not measurements or evidence of predictive accuracy.
