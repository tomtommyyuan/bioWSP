The final model is `weights.py`, with deterministic NumPy function
`build(features, classes)`. It returns a linear term plus 19 ReLU units in
the required format. Every coefficient is explicitly hand-written; there
was no training, regression, optimizer, or fitting to synthetic examples.
No compound records, labels, or individual predictions from the dataset
were accessed. Model selection used only the ten permitted aggregate dev
evaluations.

The retained model is candidate 8, with the same source checksum prefix
reported during its evaluation: `6870b13db1d8`.

Its starting point is a remembered ESOL-style descriptor relationship:

```
logS_base = 0.16 - 0.63 * calc_logp - 0.0062 * mol_wt
           + 0.066 * n_rotatable - 0.74 * aromatic_proportion
```

LogP accounts for unfavorable transfer into water; molecular mass and
aromaticity serve as rough proxies for crystal cohesion. Rotatable bonds
allow conformations that can interfere with efficient crystal packing.
The following hand-specified corrections are added. Here `relu(z)` means
`max(z, 0)` and `clip(z, 0, c)` limits a value to the interval `[0, c]`.

- Ionization: `+0.35 * min(carboxylic_acid, 2)`,
  `+0.60 * min(amine_aliphatic, 1)`,
  `+0.15 * min(amine_aromatic, 1)`,
  `+0.10 * min(aromatic_n, 2)`,
  `+0.80 * min(amidine, 1)`,
  `+1.00 * min(sulfonic_acid, 1)`, and
  `+1.50 * min(quaternary_n, 1)`.
  These modest, saturating benefits allow measured solubility to exceed
  that of the neutral structure without assuming a particular assay pH.
- Crystal cohesion: `-0.18 * min(amide, 3)`,
  `-0.15 * min(sulfonamide, 2)`,
  `-0.12 * min(aromatic_nh, 2)`,
  `-0.20 * clip(n_hbd - 2, 0, 4)`, and
  `-0.18 * relu(n_aromatic_rings - 1)`.
  These terms represent directional hydrogen bonding and aromatic packing.
- Nonpolar aliphatic surface:
  `-0.22 * clip(n_c - n_aromatic_atoms - 0.60*tpsa - 2*n_aliphatic_rings, 0, 8)`.
  This supplies an extra hydrophobic penalty when polar surface is scarce,
  with a maximum penalty of 1.76 log units.
- Hydrophilic limit: `-0.30 * clip(-calc_logp, 0, 4)`.
  Strongly favorable partitioning does not remove crystal cohesion, so
  very negative logP earns a smaller additional solubility benefit.
- Extreme-descriptor corrections: `+0.0040 * relu(mol_wt - 500)` and
  `+0.25 * relu(calc_logp - 6)`.
  The mass penalty becomes -0.0022 per g/mol above 500, and the logP
  penalty becomes -0.38 above 6, reducing extreme linear extrapolation.

Capped nonnegative counts use a linear term and one ReLU subtraction.
Bounded hinges use two ReLU units. The other corrections each use one
unit, so all calculations fit the requested single hidden layer. Feature
indices are looked up by name, and unused inputs have zero weights.

All dev results below use the same 938 compounds. Candidate descriptions
identify the parent model so rejected changes are unambiguous.

| Call | Candidate | RMSE | MAE | R² | Spearman | Pearson |
|---|---|---:|---:|---:|---:|---:|
| 1 | ESOL-style linear baseline | 1.4128 | 1.0560 | 0.6599 | 0.8458 | 0.8168 |
| 2 | 1 + bounded ionization and extra aromatic-ring penalty | 1.4087 | 1.0428 | 0.6619 | 0.8567 | 0.8247 |
| 3 | 2 + uncapped nonpolar-surface and negative-logP penalties | 1.6175 | 1.0460 | 0.5542 | 0.8650 | 0.7793 |
| 4 | 3 with those two penalties capped | 1.3867 | 1.0103 | 0.6724 | 0.8652 | 0.8261 |
| 5 | 4 + weaker mass and logP penalties at extremes | 1.2970 | 0.9699 | 0.7134 | 0.8662 | 0.8478 |
| 6 | 5 with an alternative partition-focused baseline | 1.3429 | 1.0049 | 0.6927 | 0.8604 | 0.8423 |
| 7 | 5 + phenol, amide, and carbonyl hydration benefits | 1.3506 | 1.0085 | 0.6892 | 0.8550 | 0.8388 |
| **8** | **5 + hydrogen-bond crystal-cohesion penalties; retained** | **1.2811** | **0.9617** | **0.7203** | **0.8684** | **0.8497** |
| 9 | 8 with rotatable-bond benefit capped at ten bonds | 1.3142 | 0.9758 | 0.7057 | 0.8677 | 0.8405 |
| 10 | 8 with stronger base/strong-acid and weaker carboxylic-acid corrections | 1.2908 | 0.9678 | 0.7161 | 0.8676 | 0.8480 |

For reproducibility, candidate 6 used intercept 0.30, logP coefficient
-0.75, mass coefficient -0.0050, rotatable-bond coefficient 0.050, and
tail corrections +0.0030 above mass 500 and +0.35 above logP 6.
Candidate 7 added +0.40 per phenol, +0.30 per amide, and +0.15 per
carbonyl, each capped at two groups. Candidate 10 changed the capped
ionization coefficients to carboxylic acid 0.20, aliphatic amine 0.80,
aromatic amine 0.25, aromatic nitrogen 0.20, amidine 1.00, and sulfonic
acid 1.25. Other coefficients in those candidates were inherited from
their stated parent.

Final validation passed `python3 check.py`: W0 has shape (1, 40),
14 nonzero entries, and the hidden layer has 19 units with 25 nonzero W1
entries. `python3 run.py verify_model.py` also passed deterministic
construction, feature-order invariance, and finite synthetic hinge probes.
These synthetic checks test implementation only; they provide no accuracy
estimate and were not used to fit weights.

All ten dev evaluations have been used. The reported best result is a dev
selection result, not an unseen-test result. Unknown pH, polymorphism,
melting point, and experimental conditions remain substantial sources of
error that these structural descriptors cannot fully resolve.
