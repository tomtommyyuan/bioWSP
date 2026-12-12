# Hand-written secretory signal peptide model

`weights.py` implements `build(features, classes)` using NumPy and fixed,
hand-selected constants. It returns 62 convolutional filters of widths 5–31,
their two-class output weights, and output biases. It uses no training,
parameter fitting, randomness, file reads, network access, or subprocesses.

The strongest evidence is an early hydrophobic core without charged residues
or proline interruptions. Multiple window lengths accommodate different core
lengths. Paired filters cap the main hydrophobicity contributions, so extremely
hydrophobic membrane anchors do not earn ever-increasing support. Additional
filters give a small preference to early cores and weaker support to later ones.

Thirty-two filters jointly examine a hydrophobic core, a short cleavage region,
small residues at positions -3 and -1 relative to the candidate cleavage, and
four residues of the mature protein. These features must occur together in one
window. The detectors span several core lengths and cleavage spacings, covering
signal lengths from 14 through 46 residues. Most weight goes to lengths 14–35;
longer signals retain a smaller contribution. Proline immediately after the
candidate cut is disfavored.

Modest negative contributions recognize extended membrane-spanning segments,
downstream hydrophobic helices, and basic clusters following a hydrophobic core.
These help distinguish cleaved signals from signal anchors. Small N-terminal
charge adjustments support a mildly basic n-region while penalizing multiple
acidic residues or excessive positive charge. The latter can also reduce scores
for some mitochondrial targeting sequences.

This design should work because it combines the physical requirements for
membrane targeting with the local residue preferences of signal peptidase I.
Several lengths and spacings reduce dependence on any single sequence motif.
All preferences are soft: unusual signals can still receive support from other
filters. Signal anchors with cleavage-like sequences remain difficult, and long
or weakly hydrophobic signals may receive low scores.

The `no_signal_peptide` score is zero. The `signal_peptide` score is the weighted
feature sum minus 2.0, an uncalibrated decision margin. This constant offset does
not affect AUROC or AUPRC. Scores are not calibrated probabilities, and the
default zero-margin threshold has not been optimized for sensitivity or
specificity.

Validation completed:

- `python3 check.py` passed the sandbox, shape, numeric, and random-input checks.
- `python3 run.py verify.py` passed deterministic-build, filter-range,
  independent scoring-reference, padding, and hydrophobicity-cap checks.
- The verification script also reports scores for explicitly constructed
  artificial sequences. These illustrate behavior only; no parameters were
  selected or revised from those scores. The artificial long-signal example
  ranks above the polar background but below the default decision threshold.

No natural sequences or hidden evaluation results were accessed. AUROC, AUPRC,
sensitivity, and specificity on real proteins are unknown.
