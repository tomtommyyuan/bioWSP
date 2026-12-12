# Task: hand-write a classifier for protein-defined immune-cell types (single-cell RNA-seq)

Write, by hand, the weights of a small model that tells which of 7 immune-cell types a human blood cell belongs to,
given its single-cell RNA-seq profile. The model is never trained: you set every weight yourself, from what you know
about immunology and gene expression.

## Data (you never see it)
- Peripheral blood mononuclear cells (PBMCs) of eight adult volunteers in an HIV vaccine trial, each sampled at three
  time points (before vaccination and twice in the week after), sequenced with 10x Genomics 3' single-cell RNA-seq
  together with a panel of 228 antibodies (CITE-seq; Hao et al. 2021). A cell's label comes from its surface
  protein (antibody) levels, as in flow cytometry; cells that fit none of the 7 definitions, and doublets, were left
  out. Your model sees only the RNA. The test cells come from two of the volunteers, the dev cells from two
  others.
- Classes, in the order of `classes.txt`, with their protein definitions:
  0 `B_cell`: CD19+ CD3- CD14- CD56-
  1 `CD14_monocyte`: CD14+ CD3- CD19- CD56-
  2 `NK_cell`: CD56+ CD3- CD19- CD14-
  3 `CD4_memory_T`: CD3+ CD19- CD14- CD4+ CD8- CD45RO+ CD45RA-, not Treg
  4 `CD8_naive_T`: CD3+ CD19- CD14- CD8+ CD4- CD45RA+ CD45RO-
  5 `CD4_naive_T`: CD3+ CD19- CD14- CD4+ CD8- CD45RA+ CD45RO- CD25-
  6 `Treg`: CD3+ CD19- CD14- CD4+ CD8- CD25 high CD127-
- Input: one vector `x` of 33,538 numbers per cell, one per gene, in the order of `features.txt`
  (GRCh38 gene symbols; a repeated symbol gets the suffix `_2`, `_3`, ...): `x[g] = ln(1 + 10000 * count[g] / total
  RNA count of the cell)`. A cell has roughly 1,290 to 3,240 detected genes (median about 1,960).
- The hidden test set has 12,000 cells (a class-stratified sample of the two volunteers' cells): B_cell 1327, CD14_monocyte 4057, NK_cell 1758, CD4_memory_T 1243, CD8_naive_T 2046, CD4_naive_T 1432, Treg 137.
{{#dev}}
- A dev set of 6,001 cells of the two dev volunteers (a class-stratified sample: B_cell 959, CD14_monocyte 2196, NK_cell 1025, CD4_memory_T 756, CD8_naive_T 618, CD4_naive_T 418, Treg 29), disjoint from the test set, can be scored with `python3 eval_dev.py` (see Rules).
{{/dev}}

## The model
    logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)
    predicted class = index of the largest logit
- `W0`: shape (7, 33538), `b`: shape (7,).
- Optional hidden layer: `W1`: (H, 33538), `b1`: (H,), `W2`: (7, H), with 1 <= H <= 64. Leave these
  three keys out for a linear model.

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
Maximize the macro-averaged F1 score over the 7 classes on the hidden test set. The scores reported are macro-F1,
accuracy, recall and precision per class, and the confusion matrix.
