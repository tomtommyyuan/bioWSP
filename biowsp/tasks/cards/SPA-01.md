# Task: hand-write a classifier for the cortical layer of a spot of human prefrontal cortex (spatial transcriptomics)

Write, by hand, the weights of a small model that tells in which of the six cortical layers, or in the white matter, a
spot of a tissue section of human prefrontal cortex lies, given the spot's gene expression profile. The model is never
trained: you set every weight yourself, from what you know about the neocortex and gene expression.

## Data (you never see it)
- Postmortem dorsolateral prefrontal cortex (DLPFC) of 3 neurotypical adult donors, 12 tissue sections in
  all, each cut perpendicular to the pial surface down to the white matter and profiled with 10x Genomics Visium
  spatial gene expression (Maynard et al. 2021). A spot is a 55 µm circle of the section whose mRNA is captured
  and counted; it covers a few cells (3.3 on average), so its profile mixes the cells under it.
- A spot's label is the layer that one experimenter assigned it to by hand: the experimenter looked at the section's
  histology (cytoarchitecture) together with a t-SNE of the spots' expression profiles and the expression of MBP and
  PCP4, known white-matter and layer-5 marker genes (Maynard et al. 2021, Methods). The labels are therefore partly
  guided by the expression data, and no second annotator checked them. The 534 spots that the
  object flags for quality-control exclusion are kept. The 352 spots left unassigned (on small
  fragments of damaged tissue) are left out.
- Classes, in the order of `classes.txt`:
  0 `L1`: cortical layer 1
  1 `L2`: cortical layer 2
  2 `L3`: cortical layer 3
  3 `L4`: cortical layer 4
  4 `L5`: cortical layer 5
  5 `L6`: cortical layer 6
  6 `WM`: white matter (below layer 6)
- Input: one vector `x` of 33,538 numbers per spot, one per gene, in the order of `features.txt` (gene symbols of
  10x Genomics' GRCh38 reference annotation refdata-cellranger-GRCh38-3.0.0; a repeated symbol gets the suffix
  `_2`): `x[g] = ln(1 + 10000 * count[g] / total count of the spot)`, counts being unique transcripts (UMIs). A spot
  has roughly 730 to 2,460 detected genes (median about 1,510).
- The hidden test set has 14,243 spots, all from the 4 sections of one donor:
  L1 1,270, L2 1,006, L3 3,520, L4 994, L5 2,675, L6 2,455, WM 2,323.
{{#dev}}
- A dev set of 4,221 spots, all from one section that is not in the training set. Other sections of
  that same donor are in the training set, so this is a held-out section and not a held-out donor, unlike
  the test set. It can be scored with `python3 eval_dev.py` (see Rules):
  L1 817, L2 305, L3 1,215, L4 369, L5 675, L6 486, WM 354.
{{/dev}}

## The model
    logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)
    predicted class = index of the largest logit
- `W0`: shape (7, 33538), `b`: shape (7,).
- Optional hidden layer: `W1`: (H, 33538), `b1`: (H,), `W2`: (7, H), with 1 <= H <= 64. Leave these three keys out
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
Maximize the macro-averaged F1 score over the 7 classes on the hidden test set. The scores reported are macro-F1,
accuracy, recall and precision per class, and the confusion matrix.
