# Task: hand-write a model of the collision cross section of peptide ions

Write, by hand, the weights of a small model that predicts the collision cross section of a peptide ion in the gas
phase, from 31 descriptors of the peptide's composition and the ion's charge. The model is never trained: you set
every weight yourself, from what you know about how the size and shape of a peptide ion depend on its mass, its
charge and its residues.

## Data (you never see it)
- Meier et al. 2021 (Nature Communications 12:1185): collision cross sections of peptide ions measured by trapped ion
  mobility spectrometry on a timsTOF Pro mass spectrometer. The ion mobility of each ion is converted into a collision
  cross section with the Mason-Schamp equation; the authors aligned their experiments by a constant offset and
  averaged repeated measurements of an ion.
- Used here: peptides of human proteins cut by trypsin, from digests of a human cell line (HeLa) and from the
  ProteomeTools library of synthetic human tryptic peptides. A peptide carries no modification except that every
  cysteine is carbamidomethylated.
- One item is one peptide ion: a peptide of 7 to 55 residues at one charge. The charges are 2, 3 and 4;
  singly charged ions were not acquired.
- Target `ccs_A2`: the collision cross section in square angstroms. In the training ions its mean is
  473, its standard deviation 110 and its median 449; values run from 280 to
  1058.
- The hidden test set has 9,497 peptide ions of 1,973 protein groups; the training set has 29,823 peptide ions of 6,035 groups.
- Peptides are grouped by parent protein: a peptide belongs to every protein of the human reference proteome
  (UniProt) that contains it, and proteins that share a peptide form one group. No group of the hidden test set
  occurs in the training set or in the dev set.
{{#dev}}
- A dev set of 22,230 peptide ions of 2,000 other protein groups can be scored with `python3 eval_dev.py` (see Rules).
{{/dev}}

## The input
- A vector `x` of 31 numbers per peptide ion, in the order of `features.txt`, computed from the sequence and the
  measured charge alone and given unscaled. There are no missing values.

| feature | meaning | unit | typical range (1st to 99th percentile of the training ions) |
|---|---|---|---|
| length | number of residues | count | 8 to 33 |
| mass | monoisotopic mass of the neutral peptide, every cysteine carbamidomethylated | Da | 928.5 to 3505 |
| n_A | alanine residues | count | 0 to 6 |
| n_C | cysteine (carbamidomethylated) residues | count | 0 to 3 |
| n_D | aspartate residues | count | 0 to 4 |
| n_E | glutamate residues | count | 0 to 6 |
| n_F | phenylalanine residues | count | 0 to 3 |
| n_G | glycine residues | count | 0 to 6 |
| n_H | histidine residues | count | 0 to 3 |
| n_I | isoleucine residues | count | 0 to 3 |
| n_K | lysine residues | count | 0 to 2 |
| n_L | leucine residues | count | 0 to 5 |
| n_M | methionine residues | count | 0 to 2 |
| n_N | asparagine residues | count | 0 to 3 |
| n_P | proline residues | count | 0 to 6 |
| n_Q | glutamine residues | count | 0 to 4 |
| n_R | arginine residues | count | 0 to 2 |
| n_S | serine residues | count | 0 to 6 |
| n_T | threonine residues | count | 0 to 4 |
| n_V | valine residues | count | 0 to 4 |
| n_W | tryptophan residues | count | 0 to 1 |
| n_Y | tyrosine residues | count | 0 to 3 |
| kd_sum | sum over the residues of the Kyte-Doolittle hydropathy value (1982 scale: I 4.5, V 4.2, L 3.8, F 2.8, C 2.5, M 1.9, A 1.8, G -0.4, T -0.7, S -0.8, W -0.9, Y -1.3, P -1.6, H -3.2, D E N Q -3.5, K -3.9, R -4.5) | hydropathy units | -39.3 to 16.1 |
| n_basic | basic residues, K + R + H | count | 1 to 4 |
| n_acidic | acidic residues, D + E | count | 0 to 8 |
| n_aromatic | aromatic residues, F + W + Y | count | 0 to 4 |
| charge | measured charge of the precursor ion | elementary charges | 2 to 4 |
| charge_is_2 | 1 if the charge is 2 | 0 or 1 | 0 or 1; 1 in 64.9% |
| charge_is_3 | 1 if the charge is 3 | 0 or 1 | 0 or 1; 1 in 29.5% |
| charge_is_4 | 1 if the charge is 4 | 0 or 1 | 0 or 1; 1 in 5.6% |
| mz | mass-to-charge ratio of the precursor ion, (mass + charge x 1.007276) / charge | Da per charge | 434.6 to 1314 |

## The model
    prediction = W0 @ x + b + W2 @ relu(W1 @ x + b1)
- `W0`: shape (1, 31), `b`: shape (1,). The prediction is a single number, in square angstroms.
- Optional hidden layer: `W1`: (H, 31), `b1`: (H,), `W2`: (1, H), with 1 <= H <= 64. Leave these three keys out for
  a linear model.

Write `weights.py` with a function `build(features, classes)` that returns a dict of numpy arrays with these keys.
`features` is the list in `features.txt`, so inputs can be looked up by name, for example
`idx = {f: i for i, f in enumerate(features)}`; `classes` holds the one name of the target.

## Goal
Minimize the mean absolute error (MAE) of the prediction on the hidden test set, in square angstroms. The scale of the
prediction matters, not only the ranking: a prediction that is right up to a constant offset or a wrong slope is
penalised. For reference, predicting the training median for every ion has an MAE of 85 A^2 on the
training ions. The scores reported are MAE, the root-mean-square error, R^2 and the Spearman and Pearson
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
