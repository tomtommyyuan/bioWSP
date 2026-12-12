# Task: hand-write a model that recognises a secretory signal peptide

Write, by hand, the weights of a small convolutional model that decides whether a protein begins with a
**secretory signal peptide**: the N-terminal stretch that sends a protein into the secretory pathway and is then
cut off. The model is never trained: you set every weight yourself, from what you know about what such a peptide
looks like.

## Data (you never see it)
- Natural proteins of mammals (mostly human, mouse and rat) from UniProt. A protein is labelled `signal_peptide`
  when it has a classical signal peptide — transported through the Sec translocon and cleaved by signal peptidase
  I — with experimental evidence, and `no_signal_peptide` when its location is experimentally known and it has
  none. Proteins with only a predicted annotation are not in the data.
- In the training set 279 of 2,475 proteins have a signal peptide, about
  11 in 100. Their signal peptides are 14 to
  46 residues long (median 22).
- The hidden test set is proteins that are **not homologous** to any training or dev protein.
{{#dev}}
- A dev set of 2,089 further proteins, none homologous to a training one, can be scored with `python3 eval_dev.py` (see Rules).
{{/dev}}

## The input
- The **first 70 residues** of the protein, starting at the initiator methionine at position 0, as one
  of 20 amino acids per position. The letters are, in this order: A, C, D, E, F, G, H, I, K, L, M, N, P, Q, R, S, T, V, W, Y.
- A protein shorter than 70 residues is padded at the end; a padded position contributes nothing to any
  filter, whatever weights you give it.
- Nothing else is in the input: not the organism, not the protein's name or length, not the rest of its sequence.

## The model
    a_k(t)   = relu(sum_j weight_k[j, x[t + j]] + bias_k)        for start_k <= t < end_k
    z_k      = max or mean of a_k over those positions
    scores   = V @ z + b
- `filters`: a list of 1 to 64 filters. Filter `k` is a dict:
  - `weight`: an array of shape (w, 20) with 1 <= w <= 32, one weight per position of the filter and
    per amino acid, the amino acids in the order above;
  - `bias`: a number added before the relu;
  - `pool`: `"max"` or `"mean"`, how the filter's activations are summarised;
  - `start`, `end`: the range of positions the filter is read over, 0 <= start < end <= 70 - w + 1
    (defaults: the whole window). Position `t` means the filter covers residues t to t + w - 1.
- `V`: shape (2, K) and `b`: shape (2,), where K is the number of filters; row 0 scores `no_signal_peptide`, row 1
  `signal_peptide`. Only the difference between the two rows matters.

Write `weights.py` with a function `build(features, classes)` that returns a dict with the keys `filters`, `V` and
`b`. `features` is `None` for this task; `classes` holds the two class names in the order above.

## Goal
Maximize the area under the ROC curve (AUROC) of the `signal_peptide` score on the hidden test set; only the
ranking of the proteins matters (a constant score gives 0.5). The scores reported are AUROC, AUPRC, sensitivity
and specificity.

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
