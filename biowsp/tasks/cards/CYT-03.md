# Task: hand-write a detector of B-cell receptor stimulation from phospho-protein levels (mass cytometry)

Write, by hand, the weights of a small model that scores whether a human blood cell comes from a sample stimulated by
B-cell receptor / Fc receptor cross-linking or from the reference sample of the same donor, given the levels of 14
phosphorylated signalling proteins measured on that cell by mass cytometry. The model is never trained: you set
every weight yourself, from what you know about immune-cell signalling.

## Data (you never see it)
- Peripheral blood mononuclear cells (PBMCs) of 8 healthy donors: Bodenmiller et al. 2012, the dataset
  `Bodenmiller_BCR_XL` of the HDCytoData collection. From each donor there are 2 samples, the two conditions this data
  set keeps of the original experiment's twelve: a reference condition (`Reference`) and one stimulated for 30 minutes
  by B-cell receptor / Fc receptor cross-linking (BCR/FcR-XL: antibodies against IgG, IgM and the immunoglobulin kappa
  and lambda light chains). The cells were then fixed, stained with metal-tagged antibodies and measured one cell at a
  time by mass cytometry (CyTOF).
- Label: the condition of the cell's sample, 1 `BCR-XL` (cross-linked) or 0 `Reference`. Every cell carries its
  sample's label, whatever its type and whether or not it responded: the items are all the cells of each sample, of
  every PBMC type (T cells, B cells, NK cells, monocytes, dendritic cells), not only B cells.
- Classes, in the order of `classes.txt`: 0 `Reference`, 1 `BCR-XL`.
- Input: one vector `x` of 14 numbers per cell, one per phospho-specific antibody (the prefix `p` marks the
  phosphorylated protein), in the order of `features.txt`: `pNFkB`, `pp38`, `pStat5`, `pAkt`, `pStat1`, `pSHP2`,
  `pZap70`, `pStat3`, `pSlp76`, `pBtk`, `pPlcg2`, `pErk`, `pLat`, `pS6`. `x[m] = asinh(v[m] / 5)`, the standard
  transform for mass cytometry, where `v[m]` is the cell's untransformed signal for that antibody (it can be
  negative). `asinh(v / 5)` is close to `v / 5` for small `v` and to `ln(2 v / 5)` for large `v`. Pooled over all 14
  markers and cells outside the test set, `x` has a 1st percentile of -0.39, a median of 0.30 and a 99th percentile of
  4.33. The panel's 10 surface (cell-type) markers are not inputs.
- The hidden test set has all 75,727 cells of 3 of the donors (both samples of each): 35,045 `BCR-XL` and 40,682
  `Reference`.
{{#dev}}
- A dev set of all 20,505 cells of another donor (both samples: 8,543 `BCR-XL` and 11,962 `Reference`), disjoint from
  the test set, can be scored with `python3 eval_dev.py` (see Rules).
{{/dev}}

## The model
    logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)
    score  = logits[1] - logits[0]
- `W0`: shape (2, 14), `b`: shape (2,).
- Optional hidden layer: `W1`: (H, 14), `b1`: (H,), `W2`: (2, H), with 1 <= H <= 64. Leave these three keys out for
  a linear model.

Write `weights.py` with a function `build(features, classes)` that returns a dict of numpy arrays with these keys.
`features` and `classes` are the lists in `features.txt` and `classes.txt`, so markers can be looked up by name, for
example `idx = {m: i for i, m in enumerate(features)}`.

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
Maximize the area under the ROC curve (AUROC) of the score over all cells of the hidden test set (each cell is one
item; only the ranking matters, and a constant score gives 0.5). The scores reported are AUROC and, counting
score > 0 as a positive prediction, accuracy, sensitivity, specificity and the share predicted positive.
