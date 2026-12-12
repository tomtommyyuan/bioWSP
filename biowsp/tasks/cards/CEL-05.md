# Task: hand-write a classifier for 16 blood immune-cell populations (single-cell RNA-seq)

Write, by hand, the weights of a small model that tells which of 16 immune-cell populations a human blood cell
belongs to, given its single-cell RNA-seq profile. The model is never trained: you set every weight yourself, from
what you know about immunology and gene expression.

## Data (you never see it)
- Peripheral blood mononuclear cells (PBMCs) of eight adult volunteers in an HIV vaccine trial, each sampled at three
  time points (before vaccination and twice in the week after), sequenced with 10x Genomics 3' single-cell RNA-seq
  together with a panel of 228 antibodies (CITE-seq; Hao et al. 2021). A cell's label is the population the authors
  assigned it to in their second-level annotation, made by clustering the cells on RNA and surface protein together
  and naming the clusters by known markers. The cells of their other populations were left out: cytotoxic CD4 T
  cells, central-memory CD8 T cells, double-negative T cells, proliferating T and NK cells, innate lymphoid cells,
  plasmablasts, cDC1, AXL+ dendritic cells, haematopoietic progenitors, erythrocytes, platelets and doublets. Your
  model sees only the RNA. The test cells come from two of the volunteers, the dev cells from two others.
- Classes, in the order of `classes.txt` (the authors' names in brackets):
  0 `B_naive`: naive B cells (B naive)
  1 `B_memory`: memory B cells, the authors' intermediate B cells included (B memory, B intermediate)
  2 `CD14_monocyte`: classical monocytes (CD14 Mono)
  3 `CD16_monocyte`: non-classical monocytes (CD16 Mono)
  4 `NK_CD56dim`: NK cells other than the CD56-bright ones, i.e. the CD56-dim majority (NK)
  5 `NK_CD56bright`: CD56-bright NK cells (NK_CD56bright)
  6 `cDC2`: conventional type-2 dendritic cells (cDC2)
  7 `pDC`: plasmacytoid dendritic cells (pDC)
  8 `CD4_naive_T`: naive CD4 T cells (CD4 Naive)
  9 `CD4_TCM`: central memory CD4 T cells (CD4 TCM)
  10 `CD4_TEM`: effector memory CD4 T cells (CD4 TEM)
  11 `Treg`: regulatory T cells (Treg)
  12 `CD8_naive_T`: naive CD8 T cells (CD8 Naive)
  13 `CD8_TEM`: effector memory CD8 T cells (CD8 TEM)
  14 `MAIT`: mucosal-associated invariant T cells (MAIT)
  15 `gamma_delta_T`: gamma-delta T cells (gdT)
- Input: one vector `x` of 33,538 numbers per cell, one per gene, in the order of `features.txt` (GRCh38 gene
  symbols): `x[g] = ln(1 + 10000 * count[g] / total RNA count of the cell)`. A cell has roughly 1,280 to 3,320
  detected genes (median about 1,960).
- The hidden test set has 11,999 cells (a class-stratified sample of the two volunteers' cells): B_naive 471, B_memory 598, CD14_monocyte 3637, CD16_monocyte 407, NK_CD56dim 1434, NK_CD56bright 58, cDC2 217, pDC 93, CD4_naive_T 1352, CD4_TCM 805, CD4_TEM 327, Treg 115, CD8_naive_T 682, CD8_TEM 1333, MAIT 104, gamma_delta_T 366.
{{#dev}}
- A dev set of 6,000 cells of the two dev volunteers (a class-stratified sample: B_naive 473, B_memory 272, CD14_monocyte 1906, CD16_monocyte 287, NK_CD56dim 830, NK_CD56bright 56, cDC2 109, pDC 39, CD4_naive_T 434, CD4_TCM 490, CD4_TEM 151, Treg 22, CD8_naive_T 297, CD8_TEM 372, MAIT 99, gamma_delta_T 163), disjoint from the test set, can be scored with `python3 eval_dev.py` (see Rules).
{{/dev}}

## The model
    logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)
    predicted class = index of the largest logit
- `W0`: shape (16, 33538), `b`: shape (16,).
- Optional hidden layer: `W1`: (H, 33538), `b1`: (H,), `W2`: (16, H), with 1 <= H <= 64. Leave these three keys out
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
Maximize the macro-averaged F1 score over the 16 classes on the hidden test set. The scores reported are macro-F1,
accuracy, recall and precision per class, and the confusion matrix.
