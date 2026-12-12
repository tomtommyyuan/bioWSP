# Task: hand-write a detector of H3K36me3-marked regions in K562 cells (DNA)

Write, by hand, the weights of a small convolutional model that tells whether a 1,000-bp human genomic window is
marked by the histone modification H3K36me3 in K562 cells. The model is never trained: you set every weight yourself,
from what you know about chromatin, histone modifications and genome sequence.

## Data (you never see it)
- The `H3K36me3` task of the Nucleotide Transformer benchmark (revised version), built from an ENCODE
  ChIP-seq experiment for H3K36me3 in K562 cells (a human chronic myelogenous leukemia cell line). Positive
  windows (label 1, `H3K36me3`) are 1,000-bp genomic sequences that contain a ChIP-seq peak; negative windows
  (label 0, `no_H3K36me3`) are 1,000-bp genomic sequences that overlap no peak. Windows are read 5' to 3' on the
  forward (plus) strand of the reference genome, whatever the strand of nearby genes. The two classes are about
  equally frequent.
- Classes, in the order of `classes.txt`: 0 `no_H3K36me3`, 1 `H3K36me3`.
- Input: the window one-hot encoded as an array `x` of shape (1000, 4): column order A, C, G, T; row 0 is the 5' end
  of the window; an N base is a row of zeros.
- The hidden test set has 3,000 windows from chromosomes 20 and 21.
{{#dev}}
- A dev set of 4,000 windows from the other chromosomes, disjoint from the test set, can be scored with `python3 eval_dev.py` (see Rules).
{{/dev}}

## The model
A one-layer convolutional network with K filters (1 <= K <= 64):

    a_k[t]  = relu( sum over j < w_k and c < 4 of F_k[j, c] * x[t + j, c]  +  bias_k ),   t = 0 ... 1000 - w_k
    p_k     = max (or mean) of a_k[t] over start_k <= t < end_k
    logits  = V @ p + b          (p = [p_0, ..., p_(K-1)])
    score   = logits[1] - logits[0]

Write `weights.py` with a function `build(features, classes)` (`features` is None here; `classes` is the list in
`classes.txt`) that returns a dict:

    {"filters": [{"weight": array (w, 4), "bias": float, "pool": "max" or "mean", "start": int, "end": int}, ...],
     "V": array (2, K), "b": array (2,)}

with 1 <= w <= 32 and 0 <= start < end <= 1001 - w for every filter.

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
Maximize the area under the ROC curve (AUROC) of the score on the hidden test set (a constant score gives 0.5). The
scores reported are AUROC and, counting score > 0 as a positive prediction, accuracy, sensitivity, specificity and
the share predicted positive.
