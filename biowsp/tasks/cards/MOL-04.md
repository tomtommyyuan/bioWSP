# Task: hand-write a model of aqueous solubility from structural descriptors

Write, by hand, the weights of a small model that predicts the measured aqueous solubility of an organic compound
from 40 descriptors of its structure. The model is never trained: you set every weight yourself, from
what you know about how molecular structure determines solubility in water.

## Data (you never see it)
- AqSolDB (Sorkun, Khetan and Er, 2019): measured aqueous solubility values of 9,982 compounds, compiled and
  curated from nine public solubility datasets, with several values for one compound merged by the curators.
- Target `logS`: the base-10 logarithm of the solubility in mol/L. In the training compounds its mean is
  -3.13 and its standard deviation 2.43; values run from -13.2
  to 1.6.
- Compounds used: 8,749. Left out are records with more than one component (salts, hydrates and mixtures,
  whose measured solubility is not that of the parent structure the descriptors describe), structures without
  carbon, and structures with elements other than H, B, C, N, O, F, Si, P, S, Cl, Br and I.
- The hidden test set has 4,243 compounds of 1,316 scaffolds. Compounds are grouped by their Bemis-Murcko scaffold (a compound without a ring is its own group) and no scaffold of the test set occurs in the 3,568 training compounds or in the dev set.
{{#dev}}
- A dev set of 938 compounds (613 scaffolds), disjoint in scaffold from the test set, can be scored with `python3 eval_dev.py` (see Rules).
{{/dev}}
- Input: a vector `x` of 40 numbers per compound, in the order of `features.txt`, computed from the compound's
  structure alone with RDKit and given unscaled. The structure is first standardised: the largest organic component
  is kept and charges that a proton can neutralise are neutralised, so an acid is described in its neutral form
  whatever form was recorded.

| feature | meaning | unit | typical range (1st to 99th percentile of the training compounds) |
|---|---|---|---|
| mol_wt | average molecular weight | g/mol | 59.10 to 777.22 |
| n_heavy | heavy (non-hydrogen) atoms | count | 4 to 54 |
| n_c | carbon atoms | count | 2 to 42 |
| n_n | nitrogen atoms | count | 0 to 6 |
| n_o | oxygen atoms | count | 0 to 9 |
| n_s | sulfur atoms | count | 0 to 3 |
| n_p | phosphorus atoms | count | 0 to 1 |
| n_f | fluorine atoms | count | 0 to 3 |
| n_cl | chlorine atoms | count | 0 to 6 |
| n_br | bromine atoms | count | 0 to 2 |
| n_i | iodine atoms | count | 0 to 0 |
| n_aromatic_atoms | heavy atoms in aromatic rings | count | 0 to 24 |
| aromatic_proportion | n_aromatic_atoms / n_heavy | 0 to 1 | 0.00 to 0.97 |
| n_rings | rings (smallest set of smallest rings) | count | 0 to 6 |
| n_aromatic_rings | aromatic rings | count | 0 to 5 |
| n_aliphatic_rings | non-aromatic rings | count | 0 to 4 |
| n_rotatable | rotatable bonds (RDKit's strict definition) | count | 0 to 24 |
| fraction_csp3 | sp3 carbons / all carbons | 0 to 1 | 0.00 to 1.00 |
| tpsa | topological polar surface area (Ertl; N and O contributions) | A^2 | 0.00 to 193.86 |
| n_hbd | hydrogen-bond donor atoms (RDKit NumHDonors; each donating atom counted once) | count | 0 to 6 |
| n_hba | hydrogen-bond acceptor atoms (RDKit NumHAcceptors; excludes non-accepting heteroatoms) | count | 0 to 12 |
| net_charge | sum of formal charges after uncharging (non-zero only for permanent charges) | e | 0 to 0 |
| carboxylic_acid | carboxylic acid groups, -C(=O)OH | count | 0 to 2 |
| ester | carboxylic ester groups, C-C(=O)O-C | count | 0 to 2 |
| amide | amide groups, N-C(=O)-C | count | 0 to 2 |
| amine_aliphatic | basic sp3 amine nitrogens: not amide, sulfonamide or aniline, not bonded to N or O | count | 0 to 2 |
| amine_aromatic | amine nitrogens bonded to an aromatic ring (aniline type), not amide or sulfonamide | count | 0 to 2 |
| quaternary_n | quaternary ammonium nitrogens (four substituents, no H) | count | 0 to 0 |
| hydroxyl | aliphatic hydroxyl groups, O-H on an sp3 carbon | count | 0 to 4 |
| phenol | hydroxyl groups on an aromatic carbon | count | 0 to 2 |
| ether | ether oxygens, C-O-C with neither carbon a carbonyl | count | 0 to 4 |
| carbonyl | ketone and aldehyde carbonyls | count | 0 to 2 |
| nitro | nitro groups | count | 0 to 2 |
| nitrile | nitrile groups | count | 0 to 1 |
| sulfonamide | sulfonamide groups, S(=O)(=O)-N | count | 0 to 1 |
| sulfonic_acid | sulfonic acid and sulfate groups, S(=O)(=O)-OH | count | 0 to 1 |
| aromatic_n | aromatic nitrogens without a hydrogen (pyridine type) | count | 0 to 3 |
| aromatic_nh | aromatic nitrogens bearing a hydrogen (pyrrole, indole type) | count | 0 to 2 |
| amidine | amidine and guanidine groups, N-C=N | count | 0 to 1 |
| calc_logp | calculated octanol/water logP of the neutral molecule (Wildman-Crippen atom contributions, as in RDKit) | log units | -2.31 to 10.98 |

## The model
    prediction = W0 @ x + b + W2 @ relu(W1 @ x + b1)
- `W0`: shape (1, 40), `b`: shape (1,). The prediction is a single number, in the units of the target.
- Optional hidden layer: `W1`: (H, 40), `b1`: (H,), `W2`: (1, H), with 1 <= H <= 64. Leave these three keys out for
  a linear model.

Write `weights.py` with a function `build(features, classes)` that returns a dict of numpy arrays with these keys.
`features` is the list in `features.txt`, so inputs can be looked up by name, for example
`idx = {f: i for i, f in enumerate(features)}`; `classes` holds the one name of the target.

## Goal
Minimize the root-mean-square error (RMSE) of the prediction on the hidden test set, in logS units (log10 of mol/L). The scale of the
prediction matters, not only the ranking: a prediction that is right up to a constant offset or a wrong slope is
penalised. For reference, predicting the training mean for every compound has an RMSE equal to the spread of the
target, about 2.43. The scores reported are RMSE, the mean absolute error, R^2 and the Spearman and Pearson
correlations.

{{^dev}}
There is no feedback in this setting: nothing is scored before the hidden test.

{{/dev}}
## Rules
- No training and no fitting: every number comes from your knowledge, written as constants or derived by rules you
  write from the feature and class names. You have no data. `build()` must not read files, use the network or start
  processes (it runs in a sandbox that blocks all three), and it must be deterministic. Use numpy, not torch.
- You can read and write files in this folder. The only commands you can run are:
  - `python3 check.py`: free and unlimited. It builds your weights in the sandbox, checks their shapes and values and
    runs the model on a few random synthetic inputs (no real data).
  - `python3 run.py FILE.py`: free and unlimited. It runs one of your own Python files from this folder in the same
    sandbox (numpy and the files of this folder; no data, no network), for example to test your model on inputs
    you construct yourself. Do not use it to fit weights: no optimizers, gradient steps or regression, not even on
    inputs you make up.
{{#dev}}
  - `python3 eval_dev.py`: at most {{N}} times in total. It scores the current `weights.py` on the dev set and prints
    the scores listed under Goal. A call that fails before scoring (for example an error in `weights.py`) is not
    counted.
{{/dev}}
- When you are done, leave your final model in `weights.py` and write `FINAL.md`: what the model does and why you
  expect it to work{{#dev}}, and the dev results you saw{{/dev}}.
