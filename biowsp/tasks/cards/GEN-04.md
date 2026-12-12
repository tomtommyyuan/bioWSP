# Task: hand-write a model that predicts whether a GWAS hit replicates in another ancestry

Write, by hand, the weights of a small model that scores how likely a genetic variant found in a
**European-ancestry** genome-wide association study shows the **same** association, in the same direction and
past a strict multiple-testing correction, in the **South Asian** participants of the same biobank. The model is
never trained: you set every weight yourself, from what you know about statistical power, linkage disequilibrium
and how association signals transfer between populations.

## Data (you never see it)
- Four fixed quantitative traits measured in one large biobank: standing height, LDL cholesterol, platelet count
  and systolic blood pressure. One item is one (trait, lead variant) pair.
- The leads are chosen in the European sample alone: genome-wide significant variants, thinned so that no two
  within 1 Mb are in linkage disequilibrium above r^2 = 0.1. Nothing about the South Asian sample took part in
  choosing them.
- Label: 1 `replicated` (the South Asian effect has the same sign **and** its P value passes the correction for
  the whole eligible set of that trait), 0 `not_replicated`. Of the 6,854 training leads,
  **7 replicated** and 6,847 did not: replication under
  this rule is **rare**, and the hidden test set is just as unbalanced.
- A lead whose South Asian row is low-confidence or has no usable standard error is **not** in the data at all:
  it is neither a 1 nor a 0.
- Classes, in the order of `classes.txt`: 0 `not_replicated`, 1 `replicated`.
- The hidden test set holds 2,713 leads from 130 locus groups, none of which are
  in training.
{{#dev}}
- A dev set of 2,402 leads (5 of them replicated) can be scored with `python3 eval_dev.py` (see Rules).
{{/dev}}

## The input
- Input: a vector `x` of 18 numbers per lead, in the order of `features.txt`.
- **Discovery side** (the European study the lead comes from): `beta_discovery`, `abs_beta_discovery`,
  `se_discovery`, `z_discovery`, `abs_z_discovery`, `neglog10_pval_discovery`, `af_discovery`, `maf_discovery`.
- **Target side, design only**: `af_target_marginal` and `maf_target_marginal` are the variant's frequency in
  the South Asian participants, `log10_n_target` their number, `log_effective_n_ratio` the log ratio of the two
  studies' effective sample sizes, and `abs_af_difference` how far the two frequencies are apart. **The South
  Asian effect size, standard error, Z and P value are the answer and are not given to you.**
- **Linkage context**: `ld_tag_count_r2_80` is how many other variants tag this one at r^2 >= 0.8 in the
  European reference panel, `ld_score_sum_r2` the sum of its r^2 with its neighbours,
  `n_significant_within_1mb` how many significant rows of the same trait sit within 1 Mb, and
  `log1p_distance_nearest_lead` the distance to the nearest other lead.
- `is_transition` is 1 for a transition substitution (A<->G, C<->T) and 0 for a transversion.
- A missing input is filled with that feature's **training** median before standardization.
- Every input is standardized with the training leads' mean and standard deviation, so each is roughly
  standard-normal and a larger value means more of that quantity than the training average.

| index | input | standardized training median (1st to 99th percentile) |
|---|---|---|
| 0 | `beta_discovery` | -0.27 (-2.38 to +2.41) |
| 1 | `abs_beta_discovery` | -0.32 (-0.94 to +3.43) |
| 2 | `se_discovery` | -0.42 (-0.86 to +3.42) |
| 3 | `z_discovery` | -0.62 (-2.12 to +2.06) |
| 4 | `abs_z_discovery` | -0.34 (-0.69 to +4.00) |
| 5 | `neglog10_pval_discovery` | -0.26 (-0.40 to +3.58) |
| 6 | `af_discovery` | -0.35 (-1.00 to +2.71) |
| 7 | `maf_discovery` | -0.25 (-1.18 to +2.01) |
| 8 | `af_target_marginal` | -0.34 (-0.97 to +2.69) |
| 9 | `maf_target_marginal` | -0.23 (-1.13 to +2.00) |
| 10 | `abs_af_difference` | -0.34 (-1.00 to +3.42) |
| 11 | `log_effective_n_ratio` | -0.55 (-0.55 to +3.66) |
| 12 | `log10_n_target` | +0.62 (-2.98 to +0.62) |
| 13 | `ld_tag_count_r2_80` | -0.30 (-0.33 to +3.90) |
| 14 | `ld_score_sum_r2` | -0.32 (-0.59 to +3.85) |
| 15 | `n_significant_within_1mb` | -0.29 (-0.48 to +5.03) |
| 16 | `log1p_distance_nearest_lead` | -0.01 (-2.50 to +2.47) |
| 17 | `is_transition` | +0.67 (-1.50 to +0.67) |

- Nothing else is an input: not the trait name, not the chromosome or position, not the rsID, and nothing
  measured in the South Asian sample other than the frequency and the sample size named above.

## The model
    logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)
    score  = logits[1] - logits[0]
- `W0`: shape (2, 18), `b`: shape (2,).
- Optional hidden layer: `W1`: (H, 18), `b1`: (H,), `W2`: (2, H), with 1 <= H <= 64. Leave these three keys out for
  a linear model.

Write `weights.py` with a function `build(features, classes)` that returns a dict of numpy arrays with these keys.
`features` and `classes` are the lists in `features.txt` and `classes.txt`, so inputs can be looked up by name, for
example `idx = {f: i for i, f in enumerate(features)}`.

## Goal
Maximize the area under the precision-recall curve (AUPRC) over the hidden test leads. Only the ranking matters,
and because replication is rare a constant score scores about the positive rate.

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
