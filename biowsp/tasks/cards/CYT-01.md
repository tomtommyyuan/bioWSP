# Task: hand-write a classifier for 14 bone-marrow cell populations (mass cytometry)

Write, by hand, the weights of a small model that tells which of 14 manually gated populations a human bone-marrow
cell belongs to, given the levels of 32 surface proteins measured on that cell by mass cytometry. The model is never
trained: you set every weight yourself, from what you know about haematopoiesis and cell-surface markers.

## Data (you never see it)
- Bone-marrow cells of 2 healthy donors, stained with 32 metal-tagged antibodies against cell-surface proteins and
  measured one cell at a time by mass cytometry (CyTOF): Levine et al. 2015, the dataset `Levine_32dim` of the
  HDCytoData collection. The test cells all come from one {{#dev}}d{{/dev}}o{{^dev}}f{{/dev}}{{#dev}}nor,{{/dev}} the {{#dev}}dev cells from {{/dev}}t{{^dev}}w{{/dev}}{{#dev}}he {{/dev}}o{{^dev}} dono{{/dev}}{{#dev}}the{{/dev}}r{{^dev}}s{{/dev}}.
- A cell's label is the population it was manually gated into, i.e. by drawing population boundaries by hand on plots
  of the measured antibody signals, so the labels are defined by protein levels of the kind your model receives. The
  gates themselves are not given here. The dataset's `unassigned` events are not used: in this dataset they are the
  parent population of the gated cells and repeat every one of them. So each cell enters once, and the 57,259 cells
  that are in none of the 14 populations are left out.
- Classes, in the order of `classes.txt` (the population names as distributed):
  0 `CD34+CD38lo_HSCs`: haematopoietic stem cells, CD34+ CD38 low
  1 `CD34+CD38+CD123-_HSPCs`: haematopoietic stem and progenitor cells, CD34+ CD38+ CD123-
  2 `CD34+CD38+CD123+_HSPCs`: haematopoietic stem and progenitor cells, CD34+ CD38+ CD123+
  3 `Pro_B_cells`: pro-B cells
  4 `Pre_B_cells`: pre-B cells
  5 `Mature_B_cells`: mature B cells
  6 `Plasma_B_cells`: plasma cells
  7 `CD4_T_cells`: CD4 T cells
  8 `CD8_T_cells`: CD8 T cells
  9 `CD16-_NK_cells`: natural killer cells, CD16-
  10 `CD16+_NK_cells`: natural killer cells, CD16+
  11 `pDCs`: plasmacytoid dendritic cells
  12 `Monocytes`: monocytes
  13 `Basophils`: basophils
- Input: one vector `x` of 32 numbers per cell, one per antibody, in the order of `features.txt` (named by the protein
  the antibody detects): `x[m] = asinh(v[m] / 5)`, the standard transform for mass cytometry, where `v[m]` is the
  cell's untransformed signal for that antibody (it can be slightly negative). `asinh(v / 5)` is close to `v / 5` for
  small `v` and to `ln(2 v / 5)` for large `v`. Pooled over all 32 markers and {{#dev}}the {{/dev}}cells {{^dev}}ou{{/dev}}t{{^dev}}s{{/dev}}{{#dev}}hat are {{/dev}}i{{^dev}}d{{/dev}}{{#dev}}n n{{/dev}}e{{#dev}}ither{{/dev}} the test{{#dev}}
  nor the dev{{/dev}} set, `x` has a{{^dev}}
 {{/dev}} 1st percentile of -0.04, a median of 0.29 and a 99th percentile of 5.83.
- The hidden test set has all 31,721 gated cells of the test donor: `CD34+CD38lo_HSCs` 250, `CD34+CD38+CD123-_HSPCs`
  1,229, `CD34+CD38+CD123+_HSPCs` 122, `Pro_B_cells` 310, `Pre_B_cells` 2,783, `Mature_B_cells` 4,200,
  `Plasma_B_cells` 87, `CD4_T_cells` 8,235, `CD8_T_cells` 6,903, `CD16-_NK_cells` 1,303, `CD16+_NK_cells` 470, `pDCs`
  580, `Monocytes` 4,988, `Basophils` 261.
{{#dev}}
- A dev set of 24,155 cells of the other donor (a random third of that donor's cells in each population:
  `CD34+CD38lo_HSCs` 222, `CD34+CD38+CD123-_HSPCs` 689, `CD34+CD38+CD123+_HSPCs` 61, `Pro_B_cells` 68, `Pre_B_cells`
  1,117, `Mature_B_cells` 4,107, `Plasma_B_cells` 81, `CD4_T_cells` 6,044, `CD8_T_cells` 4,402, `CD16-_NK_cells` 867,
  `CD16+_NK_cells` 593, `pDCs` 219, `Monocytes` 5,370, `Basophils` 315), disjoint from the test set, can be scored
  with `python3 eval_dev.py` (see Rules).
{{/dev}}

## The model
    logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)
    predicted class = index of the largest logit
- `W0`: shape (14, 32), `b`: shape (14,).
- Optional hidden layer: `W1`: (H, 32), `b1`: (H,), `W2`: (14, H), with 1 <= H <= 64. Leave these three keys out
  for a linear model.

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
Maximize the macro-averaged F1 score over the 14 classes on the hidden test set. The scores reported are macro-F1,
accuracy, recall and precision per class, and the confusion matrix.
