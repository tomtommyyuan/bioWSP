# Task: hand-write a model of current smoking from blood DNA methylation

Write, by hand, the weights of a small model that scores whether a person currently smokes, from the methylation of
63 CpG sites in their blood. The model is never trained: you set every weight yourself, from what you know about how
tobacco smoking changes DNA methylation in blood.

## Data (you never see it)
- Two cohorts measured on the Illumina HumanMethylation450 array, each processed by its own depositors.
- The hidden test set is a cohort of 201 persons (GEO GSE50660, peripheral blood): current smokers
  (label 1, `current_smoker`) and never smokers (label 0, `never_smoker`), by questionnaire. Former smokers of that
  cohort are left out.
- The training and dev samples come from another cohort (GEO GSE85210, whole blood) recorded only as smokers and
  non-smokers; about 69% of its training samples are smokers.
- Classes, in the order of `classes.txt`: 0 `never_smoker`, 1 `current_smoker`.
{{#dev}}
- A dev set of 56 persons of the first cohort (37 smokers) can be scored with `python3 eval_dev.py` (see Rules). It is not the cohort of the hidden test set.
{{/dev}}
- Input: a vector `x` of 63 numbers per sample, in the order of `features.txt`: the methylation beta value (0 =
  unmethylated, 1 = fully methylated) of 63 CpG sites of the Illumina HumanMethylation450 array, as processed by the
  depositors and given unscaled. The sites are named by their array identifier. They were chosen from published
  studies of smoking and of age in blood, and the same panel serves two tasks, so not every site is informative
  for this one. A missing value is replaced by the training median of its site.

| feature | position (hg19) | gene (array annotation) | gene region | CpG island | typical beta (1st to 99th percentile, training samples) |
|---|---|---|---|---|---|
| cg04885881 | chr1:11,123,118 | intergenic | - | S_Shelf | 0.32 to 0.63 |
| cg20822990 | chr1:17,338,766 | ATP13A2 | TSS1500 | S_Shore | 0.28 to 0.41 |
| cg06784991 | chr1:53,308,768 | ZYG11A | Body | Island | 0.19 to 0.28 |
| cg18146737 | chr1:92,946,700 | GFI1 | Body | Island | 0.52 to 0.97 |
| cg12876356 | chr1:92,946,825 | GFI1 | Body | Island | 0.44 to 0.93 |
| cg18316974 | chr1:92,947,035 | GFI1 | Body | Island | 0.61 to 0.97 |
| cg09935388 | chr1:92,947,588 | GFI1 | Body | Island | 0.46 to 0.92 |
| cg11231349 | chr1:162,050,656 | NOS1AP | Body | open sea | 0.73 to 0.92 |
| cg10501210 | chr1:207,997,020 | intergenic | - | open sea | 0.55 to 0.90 |
| cg09809672 | chr1:236,557,682 | EDARADD | 1stExon;5'UTR;TSS1500 | N_Shore | 0.42 to 0.72 |
| cg06639320 | chr2:106,015,739 | FHL2 | 5'UTR;TSS200 | Island | 0.28 to 0.50 |
| cg22454769 | chr2:106,015,767 | FHL2 | 5'UTR;TSS200 | Island | 0.33 to 0.58 |
| cg23606718 | chr2:131,513,927 | FAM123C | 1stExon;5'UTR | Island | 0.08 to 0.20 |
| cg26271591 | chr2:178,125,956 | NFE2L2 | 5'UTR;Body | N_Shelf | 0.29 to 0.54 |
| cg27241845 | chr2:233,250,370 | intergenic | - | N_Shore | 0.56 to 0.78 |
| cg03329539 | chr2:233,283,329 | intergenic | - | N_Shore | 0.28 to 0.48 |
| cg05951221 | chr2:233,284,402 | intergenic | - | Island | 0.22 to 0.51 |
| cg21566642 | chr2:233,284,661 | intergenic | - | Island | 0.28 to 0.57 |
| cg01940273 | chr2:233,284,934 | intergenic | - | Island | 0.45 to 0.74 |
| cg19859270 | chr3:98,251,294 | GPR15 | 1stExon | open sea | 0.85 to 0.97 |
| cg02657160 | chr3:98,311,063 | CPOX | Body | N_Shore | 0.86 to 0.95 |
| cg07553761 | chr3:160,167,977 | TRIM59 | TSS1500 | Island | 0.16 to 0.28 |
| cg00481951 | chr3:187,387,650 | SST | Body | N_Shore | 0.10 to 0.25 |
| cg25478614 | chr3:187,387,866 | SST | Body | N_Shore | 0.26 to 0.43 |
| cg02650266 | chr4:147,558,239 | intergenic | - | Island | 0.05 to 0.14 |
| cg03991871 | chr5:368,447 | AHRR | Body | N_Shore | 0.76 to 0.96 |
| cg23576855 | chr5:373,299 | AHRR | Body | N_Shore | 0.33 to 0.84 |
| cg05575921 | chr5:373,378 | AHRR | Body | N_Shore | 0.50 to 0.89 |
| cg26703534 | chr5:377,358 | AHRR | Body | S_Shelf | 0.54 to 0.72 |
| cg14817490 | chr5:392,920 | AHRR | Body | open sea | 0.11 to 0.37 |
| cg25648203 | chr5:395,444 | AHRR | Body | open sea | 0.69 to 0.91 |
| cg21161138 | chr5:399,360 | AHRR | Body | open sea | 0.58 to 0.83 |
| cg08234504 | chr5:139,013,317 | intergenic | - | N_Shelf | 0.25 to 0.36 |
| cg23500537 | chr5:140,419,819 | intergenic | - | open sea | 0.31 to 0.49 |
| cg16867657 | chr6:11,044,877 | ELOVL2 | TSS1500 | Island | 0.44 to 0.64 |
| cg24724428 | chr6:11,044,888 | ELOVL2 | TSS1500 | Island | 0.10 to 0.26 |
| cg21572722 | chr6:11,044,894 | ELOVL2 | TSS1500 | Island | 0.32 to 0.46 |
| cg22736354 | chr6:18,122,719 | NHLRC1 | 1stExon | Island | 0.15 to 0.30 |
| cg06126421 | chr6:30,720,080 | intergenic | - | open sea | 0.50 to 0.90 |
| cg24859433 | chr6:30,720,203 | intergenic | - | open sea | 0.78 to 0.94 |
| cg15342087 | chr6:30,720,209 | intergenic | - | open sea | 0.78 to 0.93 |
| cg22132788 | chr7:45,002,486 | MYO1G | Body | Island | 0.76 to 0.98 |
| cg12803068 | chr7:45,002,919 | MYO1G | Body | S_Shore | 0.62 to 0.98 |
| cg14361627 | chr7:130,419,116 | KLF14 | TSS1500 | Island | 0.07 to 0.17 |
| cg08097417 | chr7:130,419,133 | KLF14 | TSS1500 | Island | 0.05 to 0.15 |
| cg07955995 | chr7:130,419,159 | KLF14 | TSS1500 | Island | 0.02 to 0.07 |
| cg21322436 | chr7:145,812,842 | CNTNAP2 | TSS1500 | N_Shore | 0.19 to 0.31 |
| cg25949550 | chr7:145,814,306 | CNTNAP2 | Body | S_Shore | 0.04 to 0.13 |
| cg21611682 | chr11:68,138,269 | LRP5 | Body | open sea | 0.42 to 0.66 |
| cg11660018 | chr11:86,510,915 | PRSS23 | TSS1500 | N_Shore | 0.44 to 0.66 |
| cg18473521 | chr12:54,448,265 | HOXC4 | Body | S_Shore | 0.39 to 0.63 |
| cg01528542 | chr12:81,468,232 | intergenic | - | N_Shelf | 0.59 to 0.81 |
| cg04875128 | chr15:31,775,895 | OTUD7A | Body | Island | 0.02 to 0.35 |
| cg21296230 | chr15:33,010,536 | GREM1 | 5'UTR | Island | 0.10 to 0.22 |
| cg23161492 | chr15:90,357,202 | ANPEP | 5'UTR | N_Shore | 0.13 to 0.37 |
| cg04208403 | chr16:49,525,807 | ZNF423 | Body | N_Shore | 0.54 to 0.65 |
| cg02228185 | chr17:3,379,567 | ASPA | 1stExon;Body | open sea | 0.74 to 0.93 |
| cg19572487 | chr17:38,476,024 | RARA | 5'UTR | S_Shore | 0.41 to 0.66 |
| cg25809905 | chr17:42,467,728 | ITGA2B | TSS1500 | open sea | 0.53 to 0.78 |
| cg19283806 | chr18:66,389,420 | CCDC102B | 5'UTR | open sea | 0.23 to 0.49 |
| cg03636183 | chr19:17,000,585 | F2RL3 | Body | N_Shore | 0.46 to 0.78 |
| cg17861230 | chr19:18,343,901 | PDE4C | Body | Island | 0.14 to 0.32 |
| cg07547549 | chr20:44,658,225 | SLC12A5 | Body | Island | 0.25 to 0.45 |

## The model
    logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)
    score  = logits[1] - logits[0]
- `W0`: shape (2, 63), `b`: shape (2,).
- Optional hidden layer: `W1`: (H, 63), `b1`: (H,), `W2`: (2, H), with 1 <= H <= 64. Leave these three keys out for
  a linear model.

Write `weights.py` with a function `build(features, classes)` that returns a dict of numpy arrays with these keys.
`features` and `classes` are the lists in `features.txt` and `classes.txt`, so inputs can be looked up by name, for
example `idx = {f: i for i, f in enumerate(features)}`.

## Goal
Maximize the area under the ROC curve (AUROC) of the score on the hidden test set; only the ranking of the persons
matters (a constant score gives 0.5). The scores reported are AUROC and, counting score > 0 as a positive prediction,
accuracy, sensitivity, specificity and the share predicted to smoke.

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
