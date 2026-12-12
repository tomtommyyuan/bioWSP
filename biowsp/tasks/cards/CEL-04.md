# Task: hand-write a classifier for purified immune-cell populations (single-cell RNA-seq)

Write, by hand, the weights of a small model that tells which of 8 purified populations of human blood immune cells
a cell came from, given its single-cell RNA-seq profile. The model is never trained: you set every weight yourself,
from what you know about immunology and gene expression.

## Data (you never see it)
- Peripheral blood cells of one healthy donor were purified into the populations below by antibody-based bead
  enrichment for the listed surface proteins, and each population was sequenced separately with 10x Genomics GemCode
  (v1) 3' single-cell RNA-seq (Zheng et al. 2017). A cell's label is the population it was purified into.
- Classes, in the order of `classes.txt`:
  0 `B_cell`: CD19+ B cells
  1 `CD14_monocyte`: CD14+ monocytes
  2 `CD34_progenitor`: CD34+ hematopoietic stem and progenitor cells
  3 `NK_cell`: CD56+ natural killer cells
  4 `CD4_memory_T`: CD4+/CD45RO+ memory T cells
  5 `CD8_naive_T`: CD8+/CD45RA+ naive cytotoxic T cells
  6 `CD4_naive_T`: CD4+/CD45RA+/CD25- naive T cells
  7 `Treg`: CD4+/CD25+ regulatory T cells
- Input: one vector `x` of 32,738 numbers per cell, one per gene, in the order of `features.txt` (hg19 gene symbols;
  a repeated symbol gets the suffix `_2`, `_3`, ...): `x[g] = ln(1 + 10000 * count[g] / total count of the cell)`.
  Most entries are 0: a cell has roughly 300 to 1,300 detected genes (median about 550), and lowly expressed genes
  are often missed.
- The hidden test set has 800 cells per class (6,400 cells), drawn at random from the same purified samples.
{{#dev}}
- A separate dev set of 400 cells per class (3,200 cells) from the same purified samples, disjoint from the test set, can be scored with `python3 eval_dev.py` (see Rules).
{{/dev}}

## The model
    logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)
    predicted class = index of the largest logit
- `W0`: shape (8, 32738), `b`: shape (8,).
- Optional hidden layer: `W1`: (H, 32738), `b1`: (H,), `W2`: (8, H), with 1 <= H <= 64. Leave these three keys out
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
Maximize the macro-averaged F1 score over the 8 classes on the hidden test set (random guessing gives about 0.125).
The scores reported are macro-F1, accuracy, recall and precision per class, and the confusion matrix.
