# Task: hand-write a model of detected crossover-event density along the genome

Write, by hand, the weights of a small model that predicts, for a 10 Mb stretch of the human genome, the
**density of crossover events that a single-sperm sequencing assay detected there**, from 8 numbers measured on
the reference genome. The model is never trained: you set every weight yourself, from what you know about where
meiotic crossovers are found along human chromosomes.

## What the target is, exactly
- **Detected-event density**, in events per sperm per reference megabase. It is **not** a recombination rate and
  not a corrected rate: the denominator is the window's physical reference length, not the length that the assay
  could actually survey, which no public file measures. A window's value is therefore a lower bound on its true
  recombination rate by an unknown, position-dependent factor.
- For one donor and one window: the number of that donor's crossover events whose **entire** localization
  interval falls inside the window, divided by that donor's sperm cells that are euploid for the window's
  chromosome, divided by the window's length in Mb. The target is the plain average of that quantity over the
  20 donors, each donor weighted equally.
- Events whose localization interval straddles a window boundary are counted nowhere: 32,193
  of the 813,122 events are in that state and are reported separately, not placed by their midpoint.
  The depositors' own quality rule removes a further 1,404 events.
- A target of zero means no retained, unambiguously localized event was detected there, not that no recombination
  happens there.

## Data (you never see it)
- One published single-sperm sequencing study: 813,122 crossover events called in
  31,228 sperm from 20 donors.
- One item is **one 10 Mb window** of an hg38 autosome. Of the 300 windows,
  270 pass a fixed reference mask (at least 80% outside assembly gaps and at least 80%
  uniquely mappable); the rest are centromeres, acrocentric short arms and unmappable blocks and are not scored.
- Whole chromosomes go to one split only. The training set is 169 windows on 13
  chromosomes (chr1, chr2, chr3, chr4, chr5, chr6, chr8, chr16, chr17, chr18, chr19, chr21, chr22). The hidden test set is 60 windows on
  5 chromosomes (chr7, chr9, chr10, chr12, chr20) that no training window touches.
- Among the training windows the target runs from 0.00044 to 0.04487 events per
  sperm per reference Mb, with a median of 0.00604.
{{#dev}}
- A dev set of 41 windows on 4 further chromosomes (chr11, chr13, chr14, chr15)
  can be scored with `python3 eval_dev.py` (see Rules).
{{/dev}}

## The input
- A vector `x` of 8 numbers per window, in the order of `features.txt`. Every one is a measurement of the
  **reference genome**, with no missing values: each is given **standardized**, as
  `(value - training mean) / training standard deviation`, so a 0 is the training average of that measurement and
  a 1 is one training standard deviation above it. The table below gives the unstandardized range.
- Nothing measured in the sperm is an input: not any crossover count, not the number of events whose position was
  uncertain, not the number removed by the quality rule, not the number of cells, not the published crossover
  zones, and no recombination map derived from these or any other events. The window's own target is of course
  not an input.
- `chromosome_length_mb` does tell you which chromosome a window is on, and you may use what you know about the
  recombination of individual human chromosomes through it. That is allowed and disclosed.

| index | input | what it measures | training windows (before scaling): smallest, median, largest |
|---|---|---|---|
| 0 | `gc_fraction` | G+C bases divided by the non-N bases of the window, from hg38.2bit | 0.3506, 0.4021, 0.5433 |
| 1 | `cpg_obs_exp` | observed CpG dinucleotides times non-N bases, divided by (C count x G count) | 0.1779, 0.2173, 0.4025 |
| 2 | `prdm9_motif_hits_per_mb` | JASPAR MA1723.1 matches at relative score >= 0.80, both strands, per non-N Mb | 1568, 2786, 6812 |
| 3 | `prdm9_max_relative_score` | the best PRDM9 relative profile score in the window, in [0, 1] | 0.9427, 0.9611, 0.9931 |
| 4 | `chromosome_length_mb` | the physical length of the window's chromosome in hg38, in Mb | 46.71, 181.5, 249 |
| 5 | `distance_to_nearest_chromosome_end_mb` | min(window start, chromosome length - window end), in Mb | 0, 30, 112.2 |
| 6 | `non_gap_fraction` | the fraction of the window outside the UCSC hg38 assembly-gap intervals | 0.9256, 1, 1 |
| 7 | `unique100_fraction` | the fraction of the window covered by the corrected Bismap k100 single-read mask | 0.8165, 0.9945, 0.9986 |

## The model
    prediction = W0 @ x + b + W2 @ relu(W1 @ x + b1)
- `W0`: shape (1, 8), `b`: shape (1,). The prediction is a single number.
- Optional hidden layer: `W1`: (H, 8), `b1`: (H,), `W2`: (1, H), with 1 <= H <= 64. Leave these
  three keys out for a linear model.

Write `weights.py` with a function `build(features, classes)` that returns a dict of numpy arrays with these keys.
`features` is the list in `features.txt`, so inputs can be looked up by name, for example
`idx = {f: i for i, f in enumerate(features)}`; `classes` holds the one name of the target.

## Goal
Maximize the **Spearman rank correlation** between the prediction and the measured detected-event density over
the windows of the hidden test set. Only the ordering of the windows matters: any increasing rescaling of the
prediction scores the same, and a constant prediction scores 0. The scores reported are the Spearman and Pearson
correlations, R^2, and the mean absolute error in events per sperm per reference Mb.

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
