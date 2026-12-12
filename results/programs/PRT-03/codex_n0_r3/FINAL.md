The final model is `weights.py`. Its `build(features, classes)` returns the
requested NumPy arrays: a linear term and one hidden layer with 53 ReLU units.
Every coefficient is hand-set. The function is deterministic and performs no
file access, network access, process execution, training, or fitting.

The model combines the following physical priors:

- Singly charged y ions receive the strongest baseline for ordinary tryptic
  peptides. b ions have a weaker baseline and favor shorter fragments.
- Piecewise linear length and precursor-charge envelopes favor longer fragments
  for multiply charged ions. Higher precursor charge shifts signal toward
  doubly and triply charged fragments.
- Cleavage before proline is enhanced, especially for y ions; cleavage after
  proline is suppressed. Smaller local residue effects describe aromatic,
  aliphatic, acidic, and neutral-loss-prone cleavage environments.
- Basic residues affect charge retention on both sides of the bond. Arginine
  receives the strongest proton-sequestration weight. Acid-directed cleavage
  becomes more favorable when basic sites approach the precursor charge, while
  the proline enhancement decreases under proton sequestration.
- Additional penalties discourage excessive fragment charge, retention of all
  precursor charges, ordinary b1 ions, and extreme fragment mass-to-charge ratios.
  Terminal arginine provides a small y1 enhancement.

These rules should capture broad HCD fragmentation patterns and reduce signal
assigned to unlikely ion channels. Binary feature gates select the ion series
and charge within the single shared network; nothing is stored per peptide or
per position. The evaluator clips negative outputs to zero. Outputs are not
upper-clipped or normalized, since the objective is within-spectrum cosine.

Validation completed successfully:

- `python3 check.py`: shape, value, and synthetic execution checks passed.
- `python3 run.py synthetic_checks.py`: constructed peptide checks passed for
  determinism, feature-order independence, zero-valued invalid rows, b1
  suppression, charge-dependent channel shifts, proline effects, and stronger
  acid-directed cleavage under reduced proton mobility.

No measured spectra or labels were accessed, and the checks were not used to
fit weights. The numerical strengths and transition points are approximate
mechanistic priors. Predictive accuracy and hidden-test cosine are unknown;
the model cannot represent the full sequence-dependent fragmentation chemistry.
