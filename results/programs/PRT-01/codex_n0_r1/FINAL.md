The final model is in `weights.py`. `build(features, classes)` returns a
deterministic NumPy model with 66 inputs, one output in minutes, and eight ReLU
units. Every coefficient, threshold, and offset is hand specified; no training,
regression, optimization, or data-dependent parameter selection is used.

The model first sums amino-acid C18 retention contributions and small terminal
corrections. Leucine, isoleucine, valine, methionine, and aromatic residues favor
retention. Protonated lysine, arginine, and histidine oppose it. Aspartate and
glutamate have relatively small effects under the acidic mobile-phase
conditions, and carbamidomethylated cysteine is treated as nearly neutral.
The N-terminal charge attenuates neighboring hydrophobic side chains. Terminal
lysine and arginine receive a smaller penalty than internal basic residues.
These are approximate reversed-phase retention priors, not an implementation
of the complete SSRCalc algorithm.

Six ReLU units convert this composition score into minutes through a continuous,
monotone, piecewise-linear curve. The slope decreases at scores 15, 30, 45, and
60, then reaches zero at 85. Before the length correction, scores 0, 15, 25,
45, and 85 predict 8.5, 25, 33, 47.2, and 62.5 minutes. This manually chosen
scale places moderately hydrophobic peptides near the supplied training median
and limits extreme predictions near the end of the run. It is not an iRT
conversion or a calibration against measured standard peptides.

Two further units subtract 0.35 minutes per residue beyond length 20, capped
at 3.5 minutes. This conservatively accounts for the diminishing independent
surface contributions of residues in longer peptides. Overall predictions are
bounded between 5 and 62.5 minutes. The direct linear branch is zero; all
composition dependence enters through the nonlinear score transformation.
Mass, Kyte-Doolittle hydropathy, and aggregate residue counts have zero weights
because the individual counts already supply their relevant information.
In particular, Kyte-Doolittle hydropathy would underestimate aromatic retention.

The expected benefit is chemically sensible ranking combined with a plausible
scale for this gradient. Exact minute calibration, sequence-order effects
beyond the termini, and solvent-specific interactions remain uncertain.
No real peptides or retention labels were accessed, so hidden-test accuracy
and improvement over the median baseline cannot be established here.

Validation passed with `python3 check.py` (eight hidden units; valid shapes,
finite outputs) and `python3 run.py sanity_check.py` (constructed peptide
substitutions, terminal placement, polar and hydrophobic extremes, determinism,
and feature reordering). The synthetic checks do not fit or select parameters.
The final weight constants were unchanged after these checks.
