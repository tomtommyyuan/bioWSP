# Task: hand-write a classifier for the tissue compartment of a spot of breast cancer (spatial transcriptomics)

Write, by hand, the weights of a small model that tells which tissue compartment lies under a spot of a section of a
primary breast cancer, given the spot's gene expression profile. The model is never trained: you set every weight
yourself, from what you know about breast cancer tissue and gene expression.

## Data (you never see it)
- Six primary breast cancers of six patients (estrogen-receptor-positive and triple-negative tumours), one tissue
  section each, profiled with 10x Genomics Visium spatial gene expression (Wu et al. 2021). A spot is a 55 µm circle
  of the section whose mRNA is captured and counted; it covers several cells, so its profile mixes the cells under it.
- A spot's label comes from the pathological annotation of the section's H&E image, which differs in vocabulary
  from section to section and is grouped here into three compartments. Spots annotated as artefact or uncertain,
  spots without annotation, and compartments that fewer than four of the six patients have (necrosis, ductal
  carcinoma in situ, normal glands, adipose tissue) are left out.
- Classes, in the order of `classes.txt`:
  0 `invasive_cancer`: the pathologist's annotation begins "Invasive cancer": invasive carcinoma under the spot, alone or mixed with stroma, lymphocytes or adipose tissue
  1 `stroma`: annotated "Stroma": tumour-associated connective tissue without annotated cancer or lymphocytes
  2 `lymphocytes`: annotated "Lymphocytes" or "TLS": a lymphocyte aggregate or tertiary lymphoid structure
- Input: one vector `x` of 18,714 numbers per spot, one per gene, in the order of `features.txt` (gene symbols; the
  genes present in the count matrices of all six sections):
  `x[g] = ln(1 + 10000 * count[g] / total count of the spot)`, counts being unique transcripts (UMIs). A spot has
  roughly 1,800 to 4,600 detected genes (median about 3,000). The image, the position of the spot and the tumour's
  clinical subtype are not given.
- The training set has 8,570 spots from the sections of 2 patients: invasive_cancer 6,782, stroma 1,577, lymphocytes 211.
- The hidden test set has 4,155 spots from the sections of 3 patients, none of whom is in the
  training or dev set.
{{#dev}}
- A dev set of 1,020 spots, all from one further patient who is in neither the training nor the test set, can be scored with `python3 eval_dev.py` (see Rules): invasive_cancer 782, stroma 169, lymphocytes 69.
{{/dev}}

## The model
    logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)
    predicted class = index of the largest logit
- `W0`: shape (3, 18714), `b`: shape (3,).
- Optional hidden layer: `W1`: (H, 18714), `b1`: (H,), `W2`: (3, H), with 1 <= H <= 64. Leave these three keys out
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
Maximize the macro-averaged F1 score over the 3 classes on the hidden test set. The scores reported are macro-F1,
accuracy, recall and precision per class, and the confusion matrix.
