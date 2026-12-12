# Task: hand-write a model of where in the cell a human protein is found

Write, by hand, the weights of a small convolutional model that says, for each of 6 compartments of the cell,
whether a human protein is found there. A protein can be in several compartments at once, or in none of these.
The model is never trained: you set every weight yourself, from what you know about how proteins are sorted.

## Data (you never see it)
- 4,407 natural human proteins whose location has experimental support in UniProt (the DeepLoc 2.0 set). The
  6 compartments, in the order of your outputs:
  0 `Cytoplasm`: 1,839 of the training proteins (42 in 100)
  1 `Nucleus`: 1,608 of the training proteins (36 in 100)
  2 `Cell membrane`: 890 of the training proteins (20 in 100)
  3 `Endoplasmic reticulum`: 428 of the training proteins (10 in 100)
  4 `Mitochondrion`: 428 of the training proteins (10 in 100)
  5 `Golgi apparatus`: 283 of the training proteins (6 in 100)
- 368 of them are recorded in none of the 6 (they are secreted, lysosomal or peroxisomal, for
  instance), and 1,218 are recorded in more than one.
- A protein that is **not** recorded in a compartment counts as not being there. That is the absence of a record,
  not proof.
- **The hidden test set is labelled another way.** It is 1,717 other human proteins located by
  immunofluorescence microscopy in the Human Protein Atlas, chosen to share little sequence with the training
  proteins. What microscopy sees and what curated annotation records are not always the same.
- **The test sequence records are not necessarily complete proteins.** The HPA source includes short Ensembl
  records and partial isoforms. A partial record may omit residues from the protein whose location was imaged,
  so its ends need not be that protein's biological N- or C-terminus.
{{#dev}}
- A dev set of 1,392 further proteins, none homologous to a training one and labelled the same way as the training set, can be scored with `python3 eval_dev.py` (see Rules).
{{/dev}}

## The input
- 1000 positions, one of 20 amino acids each, in **two windows of 500**:
  - positions 0 to 499: the **first 500 residues** of the provided sequence, its first residue at position 0;
  - positions 500 to 999: the **last 500 residues**, the final residue at position 999.
- These are the ends of the provided sequence record, not a guarantee of the complete protein's termini.
- A sequence longer than 1000 residues loses its middle. A shorter one appears in both windows, and one
  shorter than 500 appears whole in each, so a filter read over all 1000 positions sees such a protein
  twice; restrict `start` and `end` to one window where that matters.
- A position with no residue contributes nothing to any filter, whatever weights you give it.
- The letters are, in this order: A, C, D, E, F, G, H, I, K, L, M, N, P, Q, R, S, T, V, W, Y.
- Nothing else is in the input: not the protein's name, its length or its gene.

## The model
    a_k(t)   = relu(sum_j weight_k[j, x[t + j]] + bias_k)        for start_k <= t < end_k
    z_k      = max or mean of a_k over those positions
    scores   = V @ z + b
- `filters`: a list of 1 to 64 filters. Filter `k` is a dict:
  - `weight`: an array of shape (w, 20) with 1 <= w <= 32, one weight per position of the filter and
    per amino acid, the amino acids in the order above;
  - `bias`: a number added before the relu;
  - `pool`: `"max"` or `"mean"`, how the filter's activations are summarised;
  - `start`, `end`: the range of positions the filter is read over, 0 <= start < end <= 1000 - w + 1
    (defaults: all positions). Position `t` means the filter covers positions t to t + w - 1; a filter of width w
    that ends on the provided sequence's last residue starts at 1000 - w.
- `V`: shape (6, K_filters) and `b`: shape (6,): one score per compartment, each on its own. A score above 0
  says the protein is there.

Write `weights.py` with a function `build(features, classes)` that returns a dict with the keys `filters`, `V` and
`b`. `features` is `None` for this task; `classes` holds the 6 compartment names in the order above.

## Goal
Maximize the **macro-averaged area under the precision-recall curve**: the AUPRC of each compartment's score,
averaged over the 6 compartments, so a rare compartment counts as much as a common one. Within a compartment only
the ranking of the proteins matters.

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
