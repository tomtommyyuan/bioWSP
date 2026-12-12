The final model is in `weights.py`. Its deterministic `build(features, classes)`
returns numpy arrays for the specified architecture, with 54 ReLU units. All
parameters are hand-written chemical and gradient-scale assumptions. No data,
training, fitting, network access, or file access is used by `build()`.

The model adds residue-specific C18 retention contributions. Leucine,
isoleucine, phenylalanine, and especially tryptophan increase retention;
charged basic residues decrease it. Aspartate and glutamate receive small
contributions because acidic chromatography largely protonates their side
chains. Cysteine is treated as carbamidomethylated. Separate terminal
corrections account for the position of side chains relative to terminal
groups, including the usual tryptic lysine or arginine.

A modest length normalization reduces the effect of a fixed hydrophobic
score in a longer peptide. A manually specified curve maps the resulting
score into minutes, with progressively smaller increments at high scores.
Twenty-seven overlapping retention thresholds, each implemented with two
ReLUs, approximate that curve and keep predictions between 7 and 61 minutes.
The minute scale is a prior for the stated gradient, not a conversion from
iRT or a calibration against the unavailable standards.

This should improve on a constant prediction because accessible hydrophobic
surface and charge are major determinants of reversed-phase retention.
Mass, Kyte-Doolittle hydropathy, and aggregate residue counts are unused:
they duplicate composition information, and Kyte-Doolittle particularly
understates aromatic retention in this setting. The descriptors cannot
recover internal sequence order, hydrophobic clusters, or conformation.
Absolute calibration and predictive accuracy remain unverified without data.

Validation uses `python3 check.py` for the required interface and
`python3 run.py sanity_checks.py` for constructed-sequence checks of chemical
ordering, terminal effects, polar extensions, output bounds, determinism,
and feature-order independence. These checks provide no real-data score.
