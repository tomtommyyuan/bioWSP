# Hand-written peptide retention model

The final model is `weights.py`, evaluation 10 (SHA-256 prefix
`82d86a0e74ab`). It predicts calibrated retention time in minutes using a
linear term and nine ReLU units. All coefficients are hand-written constants;
there was no optimizer, regression, training, or access to peptide data.
The ten permitted aggregate dev evaluations guided manual model selection.
`build()` uses only its arguments and NumPy and is deterministic.

## Model and rationale

The main score sums C18 retention contributions from amino-acid counts.
The starting values are inspired by empirical reversed-phase residue
retention scales, rather than treating Kyte–Doolittle hydropathy as an
elution-time scale. Leucine, isoleucine, phenylalanine, and tryptophan have
large positive contributions; polar residues have small contributions.
Carbamidomethylated cysteine has a near-zero contribution. Basic residues
receive stronger negative contributions because their protonated side
chains favor the aqueous phase under the stated acidic conditions.

| Residue | Score contribution | Residue | Score contribution |
|---|---:|---|---:|
| A | 1.10 | M | 6.20 |
| C | 0.04 | N | -0.85 |
| D | 0.15 | P | 2.10 |
| E | 0.95 | Q | -0.40 |
| F | 10.90 | R | -5.50 |
| G | -0.35 | S | -0.15 |
| H | -4.50 | T | 0.65 |
| I | 8.00 | V | 5.00 |
| K | -4.50 | W | 12.25 |
| L | 9.30 | Y | 4.85 |

Positive residue contributions are reduced by 40% at the N terminus and
8% at the C terminus, to approximate terminal-group effects. Let `s` be
this corrected sum, `L` the peptide length, `B` the basic-residue count,
and `[z]+ = max(z, 0)`. The prediction is:

```text
12 + 0.95 s
   - 0.20 [s - 20]+ - 0.15 [s - 40]+ - 0.15 [s - 60]+
   + 0.65 [5 - s]+  + 0.30 [-5 - s]+ - 0.45 [s - 70]+
   - 0.85 [L - 20]+ - 0.70 [8 - L]+ - 1.00 [B - 2]+
```

The score response flattens at both extremes to approximate the finite
gradient window. Length corrections reduce simple additive predictions
for long peptides and very short peptides. An additional penalty accounts
for multiple basic residues. The intercept and score slopes express the
prediction in minutes on the specified gradient. Mass, Kyte–Doolittle sum,
and redundant aggregate counts have zero direct weights.

The model captures composition and terminal identity, but cannot resolve
internal sequence order, hydrophobic clustering, or secondary structure.
The corrections are approximations and do not impose a hard lower bound
on every possible synthetic sequence.

## Dev evaluations

All evaluations used 17,774 dev peptides. Changes below are relative to
the preceding evaluation, except where a reset is stated.

| Call | Manual change | MAE (min) | RMSE (min) | R² | Spearman | Pearson |
|---|---|---:|---:|---:|---:|---:|
| 1 | Initial C18 model; intercept 7 | 3.644 | 4.921 | 0.8304 | 0.9245 | 0.9117 |
| 2 | Intercept 9 | 4.125 | 5.287 | 0.8042 | 0.9245 | 0.9117 |
| 3 | H/K/R contributions -3; intercept 8.5 | 3.221 | 4.533 | 0.8560 | 0.9391 | 0.9260 |
| 4 | H/K -3.5, R -4; intercept 9.5 | 3.115 | 4.430 | 0.8625 | 0.9428 | 0.9295 |
| 5 | N-terminal reduction 40%; intercept 10 | 3.058 | 4.365 | 0.8665 | 0.9447 | 0.9317 |
| 6 | Long-peptide penalty 0.85 instead of 0.45 | 3.018 | 4.331 | 0.8686 | 0.9453 | 0.9332 |
| 7 | Two low-score hinges; high-score hinge at 80 with weight -0.30 | 2.955 | 4.219 | 0.8753 | 0.9454 | 0.9367 |
| 8 | H/K -4, R -4.5; intercept 11 | 2.871 | 4.093 | 0.8827 | 0.9480 | 0.9397 |
| 9 | High-score hinge at 70 with weight -0.45 | 2.867 | 4.089 | 0.8829 | 0.9480 | 0.9399 |
| 10 | H/K -4.5, R -5.5; intercept 12; final model | **2.830** | **4.027** | **0.8864** | **0.9490** | **0.9416** |

No dev evaluations remain. These are development results; hidden-test
performance has not been measured.

## Validation

The final model passes `python3 check.py`. The separate
`python3 run.py sanity_check.py` checks deterministic weights and finite
predictions on constructed peptides, increasing retention with added
leucine, reduced retention with added histidine, and the N-terminal
hydrophobic correction. These synthetic checks do not fit any parameters.
