# Task: hand-write a model of which residues of a protein are intrinsically disordered

Write, by hand, the weights of a small convolutional model that scores, **for every residue of a protein**, whether
it lies in an intrinsically disordered region: a stretch that has no fixed three-dimensional structure on its own.
The model is never trained: you set every weight yourself, from what you know about what makes a stretch of
sequence fold or stay disordered.

## Data (you never see it)
- Natural proteins of mammals (mostly human), from the CAID2 assessment of disorder prediction. A residue is
  labelled `disordered` where the DisProt database holds experimental evidence that it is, and `ordered` where it
  is resolved in an experimentally determined structure.
- **Most residues have neither kind of evidence. They are unknown, not ordered, and they are never scored**: not
  in the training set, not in the dev set, not in the test set. Your model still reads them, as sequence.
- The training set has 59 proteins with 21,079 labelled residues, of which 7,065
  (34 in 100) are disordered. Proteins are 75 to
  3,718 residues long (median 694).
- The hidden test set is proteins that are **not homologous** to any training or dev protein.
{{#dev}}
- A dev set of 35 further proteins (14,846 residues with a known label), none homologous to a training one, can be scored with `python3 eval_dev.py` (see Rules).
{{/dev}}

## The input
- The protein's whole sequence, one of 20 amino acids per residue. The letters are, in this order: A, C, D, E, F, G, H, I, K, L, M, N, P, Q, R, S, T, V, W, Y.
- Nothing else is in the input: not the organism, not the protein's name, not which residues are labelled.

## The model
One score per residue `t`:

    a_k(t)   = relu(sum_j weight_k[j, x[t - c + j]] + bias_k),   c = (w - 1) // 2
    z_k(t)   = a_k(t), or the max or the mean of a_k over the `window` residues centred on t
    scores(t) = V @ z(t) + b
- `filters`: a list of 1 to 64 filters. Filter `k` is a dict:
  - `weight`: an array of shape (w, 20) with 1 <= w <= 32: the filter is centred on residue t and
    reads the w residues around it, one weight per position and per amino acid, in the order above;
  - `bias`: a number added before the relu;
  - `pool`: `"none"`, `"max"` or `"mean"`, and `window`: an odd number from 1 to 65. With a pool,
    the filter's value at t is the max or the mean of its activations over the `window` residues centred on t.
- Residues past either end of the protein contribute nothing to a filter, and a pooling window is taken over the
  residues that exist.
- `V`: shape (2, K) and `b`: shape (2,), where K is the number of filters; row 0 scores `ordered`, row 1
  `disordered`. Only the difference between the two rows matters.

Write `weights.py` with a function `build(features, classes)` that returns a dict with the keys `filters`, `V` and
`b`. `features` is `None` for this task; `classes` holds the two class names in the order above.

## Goal
Maximize the area under the precision-recall curve for the `disordered` class over the residues with a known
label. Only the **ranking** of residues matters, across all proteins together. The scores reported are AUPRC,
AUROC, sensitivity and specificity.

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
