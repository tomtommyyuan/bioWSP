# Task: hand-write a classifier for 23 bone-marrow cell populations (mass cytometry, 13 markers)

Write, by hand, the weights of a small model that tells which of 23 manually gated populations a human bone-marrow
cell belongs to, given the levels of 13 surface proteins measured on that cell by mass cytometry. The model is never
trained: you set every weight yourself, from what you know about haematopoiesis and cell-surface markers.

## Data (you never see it)
- Bone-marrow cells of one healthy donor, stained with metal-tagged antibodies against cell-surface proteins and
  measured one cell at a time by mass cytometry (CyTOF): Levine et al. 2015, the dataset `Levine_13dim` of the
  HDCytoData collection, which holds 13 surface markers.
- A cell's label is the population it was manually gated into, i.e. by drawing population boundaries by hand on plots
  of the measured antibody signals, so the labels are defined by protein levels of the kind your model receives. The
  gates themselves are not given here. Left out: the 85,297 cells in none of the gated populations (the dataset's
  `unassigned` events), and the remaining one of the 24 gated populations, `Platelet`, which has only 5 cells.
- Classes, in the order of `classes.txt` (the population names as distributed, without the suffix `_cells`):
  0 `HSC`: haematopoietic stem cells
  1 `MPP`: multipotent progenitors
  2 `CMP`: common myeloid progenitors
  3 `GMP`: granulocyte-macrophage progenitors
  4 `MEP`: megakaryocyte-erythroid progenitors
  5 `Pre-B_I`: pre-B I cells
  6 `Pre-B_II`: pre-B II cells
  7 `Immature_B`: immature B cells
  8 `Mature_CD38mid_B`: mature B cells, CD38 intermediate
  9 `Mature_CD38lo_B`: mature B cells, CD38 low
  10 `Plasma_cell`: plasma cells
  11 `Naive_CD4+_T`: naive CD4+ T cells
  12 `Mature_CD4+_T`: mature CD4+ T cells
  13 `Naive_CD8+_T`: naive CD8+ T cells
  14 `Mature_CD8+_T`: mature CD8+ T cells
  15 `NK`: natural killer cells
  16 `Plasmacytoid_DC`: plasmacytoid dendritic cells
  17 `Myelocyte`: myelocytes
  18 `CD11b-_Monocyte`: monocytes, CD11b-
  19 `CD11bmid_Monocyte`: monocytes, CD11b intermediate
  20 `CD11bhi_Monocyte`: monocytes, CD11b high
  21 `Erythroblast`: erythroblasts
  22 `Megakaryocyte`: megakaryocytes
- Input: one vector `x` of 13 numbers per cell, one per antibody, in the order of `features.txt` (named by the protein
  the antibody detects): `x[m] = asinh(v[m] / 5)`, the standard transform for mass cytometry, where `v[m]` is the
  cell's untransformed signal for that antibody (it can be negative). `asinh(v / 5)` is close to `v / 5` for small `v`
  and to `ln(2 v / 5)` for large `v`. Pooled over all 13 markers and {{#dev}}the {{/dev}}cells {{^dev}}ou{{/dev}}t{{^dev}}s{{/dev}}{{#dev}}hat are {{/dev}}i{{^dev}}d{{/dev}}{{#dev}}n n{{/dev}}e{{#dev}}ither{{/dev}} the test{{#dev}} nor the
  dev{{/dev}} set, `x` has a 1st{{^dev}}
 {{/dev}} percentile of -0.82, a median of 0.55 and a 99th percentile of 5.28.
- The hidden test set has 32,694 cells, 40% of each population's cells drawn at random: `HSC` 105, `MPP` 61, `CMP`
  101, `GMP` 29, `MEP` 77, `Pre-B_I` 96, `Pre-B_II` 397, `Immature_B` 201, `Mature_CD38mid_B` 243, `Mature_CD38lo_B`
  3,119, `Plasma_cell` 187, `Naive_CD4+_T` 2,795, `Mature_CD4+_T` 5,585, `Naive_CD8+_T` 3,825, `Mature_CD8+_T` 3,129,
  `NK` 1,545, `Plasmacytoid_DC` 117, `Myelocyte` 1,210, `CD11b-_Monocyte` 365, `CD11bmid_Monocyte` 511,
  `CD11bhi_Monocyte` 2,711, `Erythroblast` 4,812, `Megakaryocyte` 1,473.
{{#dev}}
- A dev set of 16,350 cells (another 20% of each population's cells: `HSC` 52, `MPP` 30, `CMP` 51, `GMP` 15, `MEP` 39,
  `Pre-B_I` 48, `Pre-B_II` 199, `Immature_B` 100, `Mature_CD38mid_B` 122, `Mature_CD38lo_B` 1,559, `Plasma_cell` 94,
  `Naive_CD4+_T` 1,397, `Mature_CD4+_T` 2,793, `Naive_CD8+_T` 1,913, `Mature_CD8+_T` 1,564, `NK` 773,
  `Plasmacytoid_DC` 59, `Myelocyte` 605, `CD11b-_Monocyte` 182, `CD11bmid_Monocyte` 256, `CD11bhi_Monocyte` 1,356,
  `Erythroblast` 2,406, `Megakaryocyte` 737), disjoint from the test set, can be scored with `python3 eval_dev.py`
  (see Rules).
{{/dev}}

## The model
    logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)
    predicted class = index of the largest logit
- `W0`: shape (23, 13), `b`: shape (23,).
- Optional hidden layer: `W1`: (H, 13), `b1`: (H,), `W2`: (23, H), with 1 <= H <= 64. Leave these three keys out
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
Maximize the macro-averaged F1 score over the 23 classes on the hidden test set. The scores reported are macro-F1,
accuracy, recall and precision per class, and the confusion matrix.
