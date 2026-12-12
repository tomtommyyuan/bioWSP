# Task: hand-write a model of whether a human variant destroys an exon's splicing

Write, by hand, the weights of a small convolutional model that scores **how well an exon is spliced in**, from the
sequence of the exon and the intron on either side of it. The model is never trained: you set every weight
yourself, from what you know about how the splicing machinery recognises an exon.

## The measurement (you never see the data)
- 19,372 single-nucleotide variants that had already been observed in people were put
  into a minigene library, one variant per construct, and spliced in human cells; each construct's **percent
  spliced in** was measured by sorting on a fluorescent reporter (Chong et al. 2019).
- Each item is a **pair of constructs**: the natural sequence of an exon, and the same sequence with one base
  changed. The label is whether the change is a **strong loss of splicing**: the natural exon is spliced in at
  least half the time and the variant lowers that by at least half. In the training variants
  570 of 15,367 qualify, so about 3.7 in 100.
{{#dev}}
- A dev set of 4,005 variants in other exons can be scored with `python3 eval_dev.py` (see Rules).
{{/dev}}

## The input
- Two sequences per item, each 170 DNA positions, as letters A, C, G, T, in transcript orientation:
  the **upstream intron** (41-81 nt), then the **exon**
  (18-99 nt), then the **downstream intron**
  (30-71 nt). The two differ at exactly one position.
- **The exon is not at a fixed offset.** Its first base lies between position 41 and position
  81, its last between 99 and 140. The acceptor `AG` is the
  two positions immediately before the exon in every construct, and the donor `GT` the two immediately after it in
  all but one in 150 (those are the minor `GC` donor). Your filters have to find the boundaries.
- Nothing else is in the input: not which position differs, not the gene, not the exon's length.

## The model
    a_k(t)   = relu(sum_j weight_k[j, x[t + j]] + bias_k)        for start_k <= t < end_k
    z_k      = max or mean of a_k over those positions
    f(x)     = V @ z + b
- `filters`: a list of 1 to 64 filters. Filter `k` is a dict:
  - `weight`: an array of shape (w, 4) with 1 <= w <= 32, one weight per position of the filter and
    per letter, the letters in the order A, C, G, T;
  - `bias`: a number added before the relu;
  - `pool`: `"max"` or `"mean"`, how the filter's activations are summarised;
  - `start`, `end`: the range of positions the filter is read over, 0 <= start < end <= 170 - w + 1
    (defaults: the whole construct).
- `V`: shape (1, K) and `b`: shape (1,), where K is the number of filters.
- **`f` is applied to both sequences with the same weights**, and the prediction for the strong-loss class is
  **f(natural) - f(variant)**: the drop in splicing strength. So write `f` so that a higher value means the exon is
  spliced in better, and the sign takes care of itself. A model that ignores the position where the two sequences
  differ predicts the same number for every variant.

Write `weights.py` with a function `build(features, classes)` that returns a dict with the keys `filters`, `V` and
`b`. `features` is `None` for this task; `classes` holds the two class names.

## Goal
Maximize the area under the precision-recall curve for the strong-loss class. Only the **ranking** of the variants
matters, not the scale of `f`: a model that puts the damaging variants above the harmless ones scores well whatever
units it works in. The scores reported are AUPRC, AUROC, sensitivity and specificity.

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
