# Task: hand-write a model of peptide retention time in reversed-phase chromatography

Write, by hand, the weights of a small model that predicts when a peptide elutes from a reversed-phase (C18) column,
from 66 descriptors of its amino-acid sequence. The model is never trained: you set every weight yourself, from what
you know about how the composition of a peptide determines its retention.

## Data (you never see it)
- ProteomeTools (Zolg et al. 2017; PRIDE PXD004732): synthetic copies of tryptic peptides of human proteins, measured
  in pools of about 1,000 peptides by liquid chromatography coupled to mass spectrometry, as processed for
  ProteomicsML (`ProteomeTools_RT`).
- Chromatography: a 75 um x 40 cm column packed with 3 um C18 particles at 50 C, flow 300 nL/min, a linear gradient
  from 4% to 35% acetonitrile in water with 0.1% formic acid and 5% DMSO over 50 minutes; a run lasts 60 minutes.
- One item is one peptide of 7 to 40 residues. It carries no modification except that every cysteine is
  carbamidomethylated.
- Target `calibrated_rt_min`: the peptide's retention time in minutes, after every run has been aligned to the
  same retention-time standards. It is **not an indexed retention time (iRT)**: it is on no published reference
  scale, and it stays in the minutes of this gradient. Every run contains the same 70 synthetic standard
  peptides (sequences that occur in no human protein), which elute between 13 and 55 minutes. A straight line
  fitted to the standards of a run maps the retention times of that run onto a common scale, on which each standard
  sits at its median retention time over the runs. The target is the median of a peptide's calibrated retention
  times over the runs in which it was measured. In the training peptides its mean is 33.9, its standard
  deviation 11.7 and its median 33.5; values run from 7.1 to 61.9.
- The hidden test set has 7,905 peptides of 2,157 protein groups; the training set has 24,321 peptides of 6,543 groups.
- Peptides are grouped by parent protein: a peptide belongs to every protein of the human reference proteome
  (UniProt) that contains it, and proteins that share a peptide form one group. No group of the hidden test set
  occurs in the training set or in the dev set.
{{#dev}}
- A dev set of 17,774 peptides of 2,164 other protein groups can be scored with `python3 eval_dev.py` (see Rules).
{{/dev}}

## The input
- A vector `x` of 66 numbers per peptide, in the order of `features.txt`, computed from the sequence alone and
  given unscaled. There are no missing values.

| feature | meaning | unit | typical range (1st to 99th percentile of the training peptides) |
|---|---|---|---|
| length | number of residues | count | 7 to 28 |
| mass | monoisotopic mass of the neutral peptide, every cysteine carbamidomethylated | Da | 799.5 to 3037 |
| n_A | alanine residues | count | 0 to 5 |
| n_C | cysteine (carbamidomethylated) residues | count | 0 to 2 |
| n_D | aspartate residues | count | 0 to 4 |
| n_E | glutamate residues | count | 0 to 5 |
| n_F | phenylalanine residues | count | 0 to 3 |
| n_G | glycine residues | count | 0 to 5 |
| n_H | histidine residues | count | 0 to 2 |
| n_I | isoleucine residues | count | 0 to 3 |
| n_K | lysine residues | count | 0 to 2 |
| n_L | leucine residues | count | 0 to 5 |
| n_M | methionine residues | count | 0 to 2 |
| n_N | asparagine residues | count | 0 to 3 |
| n_P | proline residues | count | 0 to 5 |
| n_Q | glutamine residues | count | 0 to 4 |
| n_R | arginine residues | count | 0 to 2 |
| n_S | serine residues | count | 0 to 5 |
| n_T | threonine residues | count | 0 to 4 |
| n_V | valine residues | count | 0 to 4 |
| n_W | tryptophan residues | count | 0 to 1 |
| n_Y | tyrosine residues | count | 0 to 3 |
| kd_sum | sum over the residues of the Kyte-Doolittle hydropathy value (1982 scale: I 4.5, V 4.2, L 3.8, F 2.8, C 2.5, M 1.9, A 1.8, G -0.4, T -0.7, S -0.8, W -0.9, Y -1.3, P -1.6, H -3.2, D E N Q -3.5, K -3.9, R -4.5) | hydropathy units | -33.2 to 15.5 |
| n_basic | basic residues, K + R + H | count | 1 to 4 |
| n_acidic | acidic residues, D + E | count | 0 to 7 |
| n_aromatic | aromatic residues, F + W + Y | count | 0 to 4 |
| nterm_A | 1 if the N-terminal residue is alanine | 0 or 1 | 0 or 1; 1 in 9.2% |
| nterm_C | 1 if the N-terminal residue is cysteine | 0 or 1 | 0 or 1; 1 in 0.6% |
| nterm_D | 1 if the N-terminal residue is aspartate | 0 or 1 | 0 or 1; 1 in 5.5% |
| nterm_E | 1 if the N-terminal residue is glutamate | 0 or 1 | 0 or 1; 1 in 7.6% |
| nterm_F | 1 if the N-terminal residue is phenylalanine | 0 or 1 | 0 or 1; 1 in 4.1% |
| nterm_G | 1 if the N-terminal residue is glycine | 0 or 1 | 0 or 1; 1 in 6.7% |
| nterm_H | 1 if the N-terminal residue is histidine | 0 or 1 | 0 or 1; 1 in 2.4% |
| nterm_I | 1 if the N-terminal residue is isoleucine | 0 or 1 | 0 or 1; 1 in 6.3% |
| nterm_K | 1 if the N-terminal residue is lysine | 0 or 1 | 0 or 1; 1 in 2.5% |
| nterm_L | 1 if the N-terminal residue is leucine | 0 or 1 | 0 or 1; 1 in 12.2% |
| nterm_M | 1 if the N-terminal residue is methionine | 0 or 1 | 0 or 1; 1 in 3.1% |
| nterm_N | 1 if the N-terminal residue is asparagine | 0 or 1 | 0 or 1; 1 in 4.0% |
| nterm_P | 1 if the N-terminal residue is proline | 0 or 1 | 0 or 1; 1 in 3.4% |
| nterm_Q | 1 if the N-terminal residue is glutamine | 0 or 1 | 0 or 1; 1 in 2.9% |
| nterm_R | 1 if the N-terminal residue is arginine | 0 or 1 | 0 or 1; 1 in 2.4% |
| nterm_S | 1 if the N-terminal residue is serine | 0 or 1 | 0 or 1; 1 in 8.5% |
| nterm_T | 1 if the N-terminal residue is threonine | 0 or 1 | 0 or 1; 1 in 6.3% |
| nterm_V | 1 if the N-terminal residue is valine | 0 or 1 | 0 or 1; 1 in 7.6% |
| nterm_W | 1 if the N-terminal residue is tryptophan | 0 or 1 | 0 or 1; 1 in 0.9% |
| nterm_Y | 1 if the N-terminal residue is tyrosine | 0 or 1 | 0 or 1; 1 in 3.6% |
| cterm_A | 1 if the C-terminal residue is alanine | 0 or 1 | 0 or 1; 1 in 0.3% |
| cterm_C | 1 if the C-terminal residue is cysteine | 0 or 1 | 0 or 1; 1 in 0.1% |
| cterm_D | 1 if the C-terminal residue is aspartate | 0 or 1 | 0 or 1; 1 in 0.3% |
| cterm_E | 1 if the C-terminal residue is glutamate | 0 or 1 | 0 or 1; 1 in 0.7% |
| cterm_F | 1 if the C-terminal residue is phenylalanine | 0 or 1 | 0 or 1; 1 in 0.2% |
| cterm_G | 1 if the C-terminal residue is glycine | 0 or 1 | 0 or 1; 1 in 0.3% |
| cterm_H | 1 if the C-terminal residue is histidine | 0 or 1 | 0 or 1; 1 in 0.3% |
| cterm_I | 1 if the C-terminal residue is isoleucine | 0 or 1 | 0 or 1; 1 in 0.1% |
| cterm_K | 1 if the C-terminal residue is lysine | 0 or 1 | 0 or 1; 1 in 45.4% |
| cterm_L | 1 if the C-terminal residue is leucine | 0 or 1 | 0 or 1; 1 in 0.6% |
| cterm_M | 1 if the C-terminal residue is methionine | 0 or 1 | 0 or 1; 1 in 0.0% |
| cterm_N | 1 if the C-terminal residue is asparagine | 0 or 1 | 0 or 1; 1 in 0.1% |
| cterm_P | 1 if the C-terminal residue is proline | 0 or 1 | 0 or 1; 1 in 0.1% |
| cterm_Q | 1 if the C-terminal residue is glutamine | 0 or 1 | 0 or 1; 1 in 0.2% |
| cterm_R | 1 if the C-terminal residue is arginine | 0 or 1 | 0 or 1; 1 in 50.2% |
| cterm_S | 1 if the C-terminal residue is serine | 0 or 1 | 0 or 1; 1 in 0.5% |
| cterm_T | 1 if the C-terminal residue is threonine | 0 or 1 | 0 or 1; 1 in 0.2% |
| cterm_V | 1 if the C-terminal residue is valine | 0 or 1 | 0 or 1; 1 in 0.2% |
| cterm_W | 1 if the C-terminal residue is tryptophan | 0 or 1 | 0 or 1; 1 in 0.0% |
| cterm_Y | 1 if the C-terminal residue is tyrosine | 0 or 1 | 0 or 1; 1 in 0.1% |

## The model
    prediction = W0 @ x + b + W2 @ relu(W1 @ x + b1)
- `W0`: shape (1, 66), `b`: shape (1,). The prediction is a single number, in minutes.
- Optional hidden layer: `W1`: (H, 66), `b1`: (H,), `W2`: (1, H), with 1 <= H <= 64. Leave these three keys out for
  a linear model.

Write `weights.py` with a function `build(features, classes)` that returns a dict of numpy arrays with these keys.
`features` is the list in `features.txt`, so inputs can be looked up by name, for example
`idx = {f: i for i, f in enumerate(features)}`; `classes` holds the one name of the target.

## Goal
Minimize the mean absolute error (MAE) of the prediction on the hidden test set, in minutes. The scale of the
prediction matters, not only the ranking: a prediction that is right up to a constant offset or a wrong slope is
penalised. For reference, predicting the training median for every peptide has an MAE of 9.7 min on the
training peptides. The scores reported are MAE, the root-mean-square error, R^2 and the Spearman and Pearson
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
