# Task: hand-write a model of where the RNA-binding protein RBFOX2 binds

Write, by hand, the weights of a small convolutional model that decides whether a stretch of RNA is bound by the
splicing regulator **RBFOX2**. The model is never trained: you set every weight yourself, from what you know about
this protein and the RNA it recognises.

## The measurement (you never see the data)
- RBFOX2 was crosslinked to the RNA it touches in living human cells, pulled down, and the bound fragments were
  sequenced next to a size-matched input (eCLIP, the ENCODE project). A **bound** window is centred on a peak that
  is enriched over the input and reproducible between the two replicates.
- A **not enriched** window is centred on a region of RNA that the same experiment did cover with reads but found
  no enrichment in. It is transcribed RNA from the same cells, not random sequence, and it is matched to the bound
  windows in what part of a transcript it lies in (coding sequence, 3' UTR, 5' UTR, non-coding exon, intron) and
  in the width of its read cluster. So where in a transcript a window lies does not tell the two apart.
- **Exactly one window in five is bound**, in the training set and in every other set.
- The training windows (13,520) come from the cell line K562. The hidden test set is from a **different cell
  line**, HepG2, and only from **genes that do not appear in the training set**.
{{#dev}}
- A dev set of 3,965 further windows from other genes of the same cell line can be scored with `python3 eval_dev.py` (see Rules).
{{/dev}}

## The input
- One window of 101 RNA positions, as letters A, C, G, U, read 5' to 3' in the direction of the transcript.
  The centre of the peak, or of the read cluster, is the middle position. Binding sites are not exactly at the
  centre: the protein's contact can be some tens of bases to either side of it.
- Nothing else is in the input: not the gene, not the cell line, not the read counts, not the position in the genome.

## The model
    a_k(t)   = relu(sum_j weight_k[j, x[t + j]] + bias_k)        for start_k <= t < end_k
    z_k      = max or mean of a_k over those positions
    scores   = V @ z + b
- `filters`: a list of 1 to 64 filters. Filter `k` is a dict:
  - `weight`: an array of shape (w, 4) with 1 <= w <= 32, one weight per position of the filter and
    per letter, the letters in the order A, C, G, U;
  - `bias`: a number added before the relu;
  - `pool`: `"max"` or `"mean"`, how the filter's activations are summarised;
  - `start`, `end`: the range of positions the filter is read over, 0 <= start < end <= 101 - w + 1
    (defaults: the whole window).
- `V`: shape (2, K) and `b`: shape (2,), where K is the number of filters; row 0 scores `not_enriched`, row 1
  `bound`. Only the difference between the two rows matters.

Write `weights.py` with a function `build(features, classes)` that returns a dict with the keys `filters`, `V` and
`b`. `features` is `None` for this task; `classes` holds the two class names in the order above.

## Goal
Maximize the area under the precision-recall curve for the `bound` class. Only the **ranking** of the windows
matters: with one window in five bound, a model that ranks at random scores about 0.20. The scores reported are
AUPRC, AUROC, sensitivity and specificity.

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
