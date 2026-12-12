# Task: hand-write a model that tells how early a knockout mouse embryo dies

Write, by hand, the weights of a small model that scores how likely a gene's homozygous knockout kills the mouse
embryo **before E9.5** (very early, around gastrulation and early organogenesis) rather than in a later window.
The model is never trained: you set every weight yourself, from what you know about mammalian development, gene
essentiality and the biology of the genes behind these measurements.

## Data (you never see it)
- One large mouse knockout screen's genes, each with its measured embryonic lethal window. Only lines that are
  **lethal before weaning** are in the comparison: every gene here kills the homozygote, and the question is only
  *when*. The window was read from live homozygous embryos at staged time points.
- One item is one gene, named by its human ortholog. Genes whose window the source could not resolve are not
  items at all, and neither is any gene that was never screened: an unmeasured gene is never a negative.
- Label: 1 `before_e9_5` the homozygous embryos die before E9.5, 0 `later_window` the source records a later
  lethal window (mid-gestation, late-gestation or after E18.5). Of the 227 training genes,
  108 die before E9.5 and 119 die later.
- Classes, in the order of `classes.txt`: 0 `later_window`, 1 `before_e9_5`.
- The hidden test set is 93 genes of 81 **paralog families** that share no
  family with the training or dev genes, so a gene's relatives are never split across sets.
{{#dev}}
- A dev set of 71 genes of other families (36 dying before E9.5) can be scored
  with `python3 eval_dev.py` (see Rules).
{{/dev}}

## The input
- Input: a vector `x` of 9 numbers per gene, in the order of `features.txt`. The first seven are measured
  numbers from the screen's own gene-feature table, each standardized on the training genes only, so **each is
  roughly standard-normal across genes and 0 means the typical training gene**. The last two are 0/1 masks.
- Where the source table had no value, the training median of that channel was filled in and the matching
  `measured_*` mask is 0. A mask of 1 means the value is a real measurement.
- The four `log1p_tpm_*` channels are **adult** human tissue expression as deposited (cortex, transformed
  fibroblasts, ovary, testis). They are not embryonic or developmental expression, and nothing here measures
  expression in the embryo.

| index | input | what the number is | a larger value means | measured in training genes | median in training genes, before the transform | the input itself (a mask is 0/1, the rest are standardized): median (1st to 99th percentile) |
|---|---|---|---|---|---|---|
| 0 | `avana_crispr_mean` | mean CRISPR (Avana) proliferation score of the human ortholog over 485 cell lines, DepMap 18Q3 | less growth defect when the gene is cut in cell culture (a lower, more negative score is more essential) | 100.0% | -0.233 (10th to 90th percentile -1.05 to 0.0522) | +0.33 (-2.53 to +1.21) |
| 1 | `log1p_tpm_brain_cortex` | log1p of adult human brain cortex expression, TPM (GTEx, as deposited) | more expressed in adult cortex | 99.6% | 14.2 (10th to 90th percentile 1.29 to 68.7) | +0.04 (-1.93 to +2.56) |
| 2 | `log1p_tpm_transformed_fibroblasts` | log1p of transformed human fibroblast expression, TPM (GTEx, as deposited) | more expressed in transformed fibroblasts | 99.6% | 23.9 (10th to 90th percentile 2.84 to 124) | +0.03 (-2.22 to +2.27) |
| 3 | `log1p_tpm_ovary` | log1p of adult human ovary expression, TPM (GTEx, as deposited) | more expressed in adult ovary | 99.6% | 26.3 (10th to 90th percentile 1.75 to 115) | +0.13 (-2.17 to +2.11) |
| 4 | `log1p_tpm_testis` | log1p of adult human testis expression, TPM (GTEx, as deposited) | more expressed in adult testis | 99.6% | 25.4 (10th to 90th percentile 4.06 to 98.1) | +0.06 (-2.46 to +2.27) |
| 5 | `log1p_paralogues_30aa` | log1p of the authors' count of paralogues aligning over at least 30 amino acids | more paralogues, so more potential genetic redundancy | 100.0% | 0 (10th to 90th percentile 0 to 3) | -0.66 (-0.66 to +3.56) |
| 6 | `log1p_transcript_length_max` | log1p of the authors' longest annotated transcript length, bases | a longer longest transcript | 100.0% | 3.92e+03 (10th to 90th percentile 1.69e+03 to 8.16e+03) | +0.06 (-2.97 to +2.08) |
| 7 | `measured_adult_tpm_panel` | 1 where the source table has a value for `log1p_tpm_brain_cortex` and `log1p_tpm_transformed_fibroblasts` and `log1p_tpm_ovary` and `log1p_tpm_testis`, 0 where the training median of that channel was filled in | the value is a real measurement | always 0 or 1 | - | +1.00 (+1.00 to +1.00) |
| 8 | `measured_transcript_length` | 1 where the source table has a value for `log1p_transcript_length_max`, 0 where the training median of that channel was filled in | the value is a real measurement | always 0 or 1 | - | +1.00 (+1.00 to +1.00) |

- Nothing else is an input: not the label, not the screen's viability call or essentiality category, not any
  window, stage or embryo-outcome field, not the gene's name or identifier, and not its family or split.

## The model
    logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)
    score  = logits[1] - logits[0]
- `W0`: shape (2, 9), `b`: shape (2,).
- Optional hidden layer: `W1`: (H, 9), `b1`: (H,), `W2`: (2, H), with 1 <= H <= 64. Leave these three keys out for
  a linear model.

Write `weights.py` with a function `build(features, classes)` that returns a dict of numpy arrays with these keys.
`features` and `classes` are the lists in `features.txt` and `classes.txt`, so inputs can be looked up by name, for
example `idx = {f: i for i, f in enumerate(features)}`.

## Goal
Maximize the area under the ROC curve (AUROC) of the score over the genes of the hidden test set; only the
ranking of the genes matters (a constant score gives 0.5). The scores reported are AUROC and, counting
score > 0 as a predicted death before E9.5, AUPRC, accuracy, sensitivity, specificity and the share predicted
early.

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
