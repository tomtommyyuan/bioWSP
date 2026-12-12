# Task: hand-write a classifier for human pancreatic cell types (single-cell RNA-seq)

Write, by hand, the weights of a small model that tells which of 8 cell types a human pancreatic cell belongs to,
given its single-cell RNA-seq profile. The model is never trained: you set every weight yourself, from what you know
about the pancreas and gene expression.

## Data (you never see it)
- Islets isolated from the pancreata of four deceased organ donors (Baron et al. 2016) were dissociated into single
  cells without sorting and sequenced with inDrop (droplet-based 3' single-cell RNA-seq with unique molecular
  identifiers). Islet preparations also contain exocrine and other cells. A cell's label is the population the
  authors assigned it to by clustering the cells' expression profiles; the cells of their other populations
  (epsilon cells, macrophages, mast cells, Schwann cells and T cells; 118 cells) were left out.
- Classes, in the order of `classes.txt`:
  0 `alpha`: alpha cells
  1 `beta`: beta cells
  2 `delta`: delta cells
  3 `gamma`: gamma (PP) cells
  4 `acinar`: acinar cells
  5 `ductal`: ductal cells
  6 `endothelial`: endothelial cells
  7 `stellate`: pancreatic stellate cells (the authors' activated and quiescent stellate populations together)
- Input: one vector `x` of 20,125 numbers per cell, one per gene, in the order of `features.txt` (gene symbols as
  annotated by the authors): `x[g] = ln(1 + 10000 * count[g] / total count of the cell)`, counts being unique
  transcripts (UMIs). A cell has roughly 1,090 to 2,700 detected genes (median about 1,850).
- The hidden test set has 3,382 cells: alpha 931, beta 1010, delta 241, gamma 102, acinar 383, ductal 431, endothelial 101, stellate 183.
{{#dev}}
- A dev set of 1,689 cells in the same proportions, disjoint from the test set, can be scored with `python3 eval_dev.py` (see Rules).
{{/dev}}

## The model
    logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)
    predicted class = index of the largest logit
- `W0`: shape (8, 20125), `b`: shape (8,).
- Optional hidden layer: `W1`: (H, 20125), `b1`: (H,), `W2`: (8, H), with 1 <= H <= 64. Leave these three keys out
  for a linear model.

Write `weights.py` with a function `build(features, classes)` that returns a dict of numpy arrays with these keys.
`features` and `classes` are the lists in `features.txt` and `classes.txt`, so genes can be looked up by name, for
example `idx = {g: i for i, g in enumerate(features)}`.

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

## Goal
Maximize the macro-averaged F1 score over the 8 classes on the hidden test set. The scores reported are macro-F1,
accuracy, recall and precision per class, and the confusion matrix.
