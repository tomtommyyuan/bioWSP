# Task: hand-write a model that predicts whether a tag SNP still tags in another population

Write, by hand, the weights of a small model that scores how likely a pair of nearby genetic variants that are
in strong linkage disequilibrium in **European** haplotypes is **also** in strong linkage disequilibrium in
**African** haplotypes. The model is never trained: you set every weight yourself, from what you know about
haplotype structure, recombination and how allele frequencies differ between populations.

## Data (you never see it)
- Unrelated reference-panel individuals of a public whole-genome variation resource: European haplotypes on the
  source side, African haplotypes on the target side. One item is one unordered pair of variants: an index
  variant and a tag variant near it.
- Label: 1 `ld_retained` (the pair's r^2 measured on the African haplotypes is at least 0.8), 0
  `ld_not_retained`. Of the 54,476 training pairs, 15,313 are retained and
  39,163 are not.
- A pair whose African r^2 cannot be measured -- a variant that is not common there, or too few minor
  haplotypes to count -- is **not** in the data at all: it is neither a 1 nor a 0.
- Classes, in the order of `classes.txt`: 0 `ld_not_retained`, 1 `ld_retained`.
- The hidden test set holds 19,550 pairs from 118 locus groups, none of which are
  in training.
{{#dev}}
- A dev set of 18,308 pairs (5,323 of them retained) can be scored with `python3 eval_dev.py` (see Rules).
{{/dev}}

## The input
- Input: a vector `x` of 16 numbers per pair, in the order of `features.txt`.
- `source_r2` is the pair's r^2 in the **European** haplotypes -- the LD that made this a tag in the first
  place. **The African r^2 is the answer and is not given to you.**
- Source-side frequencies: `af_source_index`, `af_source_tag`, `maf_source_index`, `maf_source_tag` and
  `abs_af_difference_source`, how far the two variants' European frequencies are apart.
- Target-side frequencies: `af_target_index`, `af_target_tag`, `maf_target_index`, `maf_target_tag` and
  `abs_af_difference_target`. These are **marginal** frequencies -- one variant at a time -- and say nothing
  about how the two travel together there.
- `abs_af_shift_index` and `abs_af_shift_tag` are how far each variant's frequency moves between the two
  populations.
- `log1p_distance_bp` is the physical distance between the two variants.
- `is_transition_index` and `is_transition_tag` are 1 for a transition substitution (A<->G, C<->T) and 0 for a
  transversion.
- Every input is standardized with the training pairs' mean and standard deviation, so each is roughly
  standard-normal and a larger value means more of that quantity than the training average.

| index | input | standardized training median (1st to 99th percentile) |
|---|---|---|
| 0 | `source_r2` | +0.09 (-1.82 to +1.35) |
| 1 | `af_source_index` | -0.01 (-1.62 to +2.24) |
| 2 | `af_source_tag` | -0.07 (-1.61 to +2.27) |
| 3 | `maf_source_index` | +0.07 (-1.93 to +1.55) |
| 4 | `maf_source_tag` | +0.05 (-1.93 to +1.56) |
| 5 | `abs_af_difference_source` | -0.33 (-0.40 to +4.48) |
| 6 | `af_target_index` | -0.15 (-1.44 to +2.14) |
| 7 | `af_target_tag` | -0.18 (-1.43 to +2.13) |
| 8 | `maf_target_index` | +0.04 (-1.67 to +1.67) |
| 9 | `maf_target_tag` | -0.00 (-1.68 to +1.71) |
| 10 | `abs_af_difference_target` | -0.39 (-0.81 to +3.75) |
| 11 | `abs_af_shift_index` | -0.21 (-1.22 to +3.09) |
| 12 | `abs_af_shift_tag` | -0.22 (-1.24 to +3.00) |
| 13 | `log1p_distance_bp` | +0.12 (-3.07 to +1.73) |
| 14 | `is_transition_index` | +0.70 (-1.44 to +0.70) |
| 15 | `is_transition_tag` | +0.67 (-1.49 to +0.67) |

- Nothing else is an input: not the chromosome or position, not the rsID, not the trait the index variant was
  found for, and nothing about how the two variants co-occur in the African haplotypes.

## The model
    logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)
    score  = logits[1] - logits[0]
- `W0`: shape (2, 16), `b`: shape (2,).
- Optional hidden layer: `W1`: (H, 16), `b1`: (H,), `W2`: (2, H), with 1 <= H <= 64. Leave these three keys out for
  a linear model.

Write `weights.py` with a function `build(features, classes)` that returns a dict of numpy arrays with these keys.
`features` and `classes` are the lists in `features.txt` and `classes.txt`, so inputs can be looked up by name, for
example `idx = {f: i for i, f in enumerate(features)}`.

## Goal
Maximize the area under the precision-recall curve (AUPRC) over the hidden test pairs; only the ranking matters.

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
