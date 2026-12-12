The final model is in `weights.py`. Its deterministic `build(features, classes)`
returns NumPy arrays for the specified linear term and a seven-unit ReLU layer.
All parameters are hand-selected constants or algebraic combinations of those
constants. The model performs no training, fitting, file access, network access,
or process execution.

The main score adds classical acidic reversed-phase peptide retention
contributions for each residue. Leucine, isoleucine, phenylalanine, tryptophan,
and other hydrophobic side chains increase retention. Basic residues reduce
retention; a modest additional basic-residue penalty reflects weak ion pairing
with formic acid. Aspartate and glutamate are much less hydrophilic at this low
pH than a membrane hydropathy scale would suggest. Cysteine uses a small
contribution appropriate to its carbamidomethylated form. Terminal corrections
account for the different chemical environments at the two ends, particularly
the effect of the charged amino terminus on hydrophobic side chains.

The hidden units implement a continuous, saturating conversion from the score
to minutes. Its marginal slope decreases as hydrophobicity increases. Longer
peptides enter this compression earlier, reflecting greater solvent sensitivity
and weaker additivity of exposed hydrophobic surface. A small correction covers
peptides shorter than ten residues. The lower and upper limits keep predictions
between 6.5 and 62.13 minutes for lengths 7--40, including extremely polar or
hydrophobic compositions. The initial offset is 8 minutes and the initial slope
is 1.05 minutes per score unit; these are explicit physical-scale assumptions,
not an iRT conversion or an empirically fitted calibration.

Mass, Kyte--Doolittle sum, acidic-residue count, and aromatic-residue count have
zero weights because the individual residue counts already provide their
relevant composition information. In particular, the model does not inherit
the misleadingly low Kyte--Doolittle hydropathy of tryptophan and tyrosine.

Validation uses only `python3 check.py` and `python3 run.py sanity.py`.
Both commands passed for the final model; the checker confirmed all required
array shapes and finite values, with seven hidden units.
The latter evaluates constructed sequences, checks the direction of residue
substitution effects, verifies deterministic weights, and sweeps the score at
every allowed length to check monotonicity and saturation bounds. It does not
adjust any parameters or use reference retention labels.

These choices should capture the main composition-dependent retention signal.
No real-data accuracy has been measured. The principal uncertainties are the
absolute time calibration, transfer of classical retention coefficients to this
particular solvent system, and sequence-order effects unavailable in the inputs.
