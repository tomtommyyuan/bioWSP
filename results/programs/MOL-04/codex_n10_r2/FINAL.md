# Hand-written aqueous-solubility model

The final model is in `weights.py`. It predicts log10 solubility in mol/L
using a linear term and 20 ReLU units. All weights and thresholds were
specified by hand from chemical reasoning. No training, regression,
optimization, external data, or inspection of individual dev compounds was
used. Ten permitted aggregate dev evaluations informed model selection.

## What the model does

The starting point is the general solubility relation: increasing neutral
octanol/water logP reduces water solubility, while a stable crystal lattice
adds a dissolution penalty. The model uses a 0.5 intercept and a unit logP
penalty over the central range.

Its linear structural corrections are:

| Descriptor | Coefficient |
|---|---:|
| calc_logp | -1.00 |
| mol_wt | -0.0025 |
| aromatic_proportion | -0.50 |
| n_rotatable | +0.05 |
| n_aromatic_rings | -0.30 |
| n_aliphatic_rings | -0.15 |
| n_hbd | -0.20 |
| amide | -0.30 |
| sulfonamide | -0.30 |
| aromatic_nh | -0.20 |
| amine_aliphatic | +0.35 |
| carboxylic_acid | +0.25 |
| quaternary_n | +1.00 |
| sulfonic_acid | +1.00 |

All other direct coefficients are zero. LogP already captures much of the
elemental composition and polarity, so those descriptors are not separately
given generic hydration benefits.

The hidden units implement explicit piecewise-linear corrections:

- Below logP -0.5, the direct logP slope becomes -0.2, limiting unrealistic
  solubility gains for very polar compounds. Above logP 5, it becomes -0.6,
  reducing extrapolation from extreme calculated partition coefficients.
- The direct molecular-weight penalty stops increasing above 500 g/mol.
  Below 180 g/mol, a small bonus recognizes the higher attainable molar
  concentrations of small molecules.
- Aliphatic hydroxyl and phenol groups receive hydration benefits, with
  smaller increments after the first two groups because repeated hydrogen
  bonding can also stabilize a solid.
- Weak acids and bases receive an additional, capped correction when a
  linear neutral-solubility proxy is low. This is motivated by the
  unbuffered-water approximation `S ≈ S0 + sqrt(K * S0)`. The assumed
  dissociation-log thresholds are 4.0 for carboxylic acids and 4.5 for
  aliphatic bases. A difference of two ReLUs makes each correction exactly
  zero when its functional group is absent and caps its benefit at 1.5 log
  units per group.
- Compounds containing both carboxylic acid and aliphatic amine groups
  receive `-0.75 * min(acid_count, amine_count)`, representing the lattice
  stability of zwitterionic solids.
- Amidines receive a 0.5-log-unit benefit capped at one group; permanent
  net charges receive `0.5 * abs(net_charge)`.
- Compounds without hydrogen-bond donors or acceptors receive an extra
  penalty proportional to their nonaromatic heavy-atom fraction.

These terms should generalize across scaffolds because they represent
hydration, ionization, flexibility, and crystal cohesion rather than
specific molecular identities. They remain approximations: the inputs do
not include measured melting point, crystal form, measurement pH, or
temperature.

## All dev results

Each row is one scored evaluation on the 938-compound dev set. Descriptions
are changes from the preceding candidate. Candidate 10 is the final model.

| Evaluation | Change | RMSE | MAE | R² | Spearman | Pearson |
|---|---|---:|---:|---:|---:|---:|
| 1 | Neutral logP, mass, aromatic proportion, flexibility baseline | 1.5988 | 1.2015 | 0.5645 | 0.8401 | 0.7999 |
| 2 | Packing and ionization terms; reduced low-logP benefit | 1.4739 | 1.0982 | 0.6299 | 0.8573 | 0.8224 |
| 3 | Capped weak-acid/base solubility correction | 1.4716 | 1.1008 | 0.6310 | 0.8574 | 0.8232 |
| 4 | Small-molecule, hydroxyl, and phenol allowances | 1.4956 | 1.1163 | 0.6189 | 0.8633 | 0.8336 |
| 5 | Unit central logP penalty and 0.5 intercept | 1.5543 | 1.0953 | 0.5884 | 0.8604 | 0.8260 |
| 6 | Tapered extreme-logP and high-mass penalties | 1.3946 | 1.0407 | 0.6686 | 0.8596 | 0.8487 |
| 7 | Aliphatic-ring, sulfonamide, pyrrolic-NH, zwitterion penalties | 1.3298 | 0.9821 | 0.6987 | 0.8651 | 0.8544 |
| 8 | Stronger aromatic-ring, donor, and amide penalties | 1.3141 | 0.9677 | 0.7058 | 0.8651 | 0.8539 |
| 9 | Nitrogen/charge allowances and nonpolar-aliphatic penalty | 1.3194 | 0.9702 | 0.7034 | 0.8657 | 0.8532 |
| **10** | **Remove weak aromatic-nitrogen allowances** | **1.3087** | **0.9599** | **0.7082** | **0.8682** | **0.8546** |

## Validation

`python3 check.py` passed for every candidate, including the final model.
The final check reported `W0` shape `(1, 40)` with 14 nonzero entries and
20 hidden units with 63 nonzero `W1` entries. The final reported weights
SHA-256 prefix is `789f88765604`.

`build(features, classes)` is deterministic, uses numpy, maps descriptors
by name, and performs no file access, network access, or process creation.
All ten allowed dev evaluations were used. The hidden test set was not
evaluated; because the dev set was used for selection, these scores are
not an independent estimate of test performance.
