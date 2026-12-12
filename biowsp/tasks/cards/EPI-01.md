# Task: hand-write a model of chronological age from blood DNA methylation

Write, by hand, the weights of a small model that predicts a person's recorded age in years from the methylation of
63 CpG sites in their blood. The model is never trained: you set every weight yourself, from what you know about how
DNA methylation changes with age.

## Data (you never see it)
- Whole-blood DNA of participants of a population study in northern Sweden, measured on the Illumina
  HumanMethylation450 array (GEO GSE87571). One sample per person; all participants are recorded as healthy.
- Target `age_years`: the person's recorded chronological age in years at sampling. In the training samples its mean
  is 44.6, its standard deviation 21.3 and its median 44; ages run from
  15 to 94.
- The hidden test set has 310 persons whose samples were run on the arrays a year later than the
  295 training samples.
{{#dev}}
- A dev set of 124 other persons whose samples were run in the same year as the training samples can be scored with `python3 eval_dev.py` (see Rules).
{{/dev}}
- Input: a vector `x` of 63 numbers per sample, in the order of `features.txt`: the methylation beta value (0 =
  unmethylated, 1 = fully methylated) of 63 CpG sites of the Illumina HumanMethylation450 array, as processed by the
  depositors and given unscaled. The sites are named by their array identifier. They were chosen from published
  studies of smoking and of age in blood, and the same panel serves two tasks, so not every site is informative
  for this one. A missing value is replaced by the training median of its site.

| feature | position (hg19) | gene (array annotation) | gene region | CpG island | typical beta (1st to 99th percentile, training samples) |
|---|---|---|---|---|---|
| cg04885881 | chr1:11,123,118 | intergenic | - | S_Shelf | 0.32 to 0.67 |
| cg20822990 | chr1:17,338,766 | ATP13A2 | TSS1500 | S_Shore | 0.28 to 0.44 |
| cg06784991 | chr1:53,308,768 | ZYG11A | Body | Island | 0.17 to 0.37 |
| cg18146737 | chr1:92,946,700 | GFI1 | Body | Island | 0.83 to 0.99 |
| cg12876356 | chr1:92,946,825 | GFI1 | Body | Island | 0.72 to 0.91 |
| cg18316974 | chr1:92,947,035 | GFI1 | Body | Island | 0.87 to 0.98 |
| cg09935388 | chr1:92,947,588 | GFI1 | Body | Island | 0.63 to 0.91 |
| cg11231349 | chr1:162,050,656 | NOS1AP | Body | open sea | 0.65 to 0.92 |
| cg10501210 | chr1:207,997,020 | intergenic | - | open sea | 0.33 to 0.96 |
| cg09809672 | chr1:236,557,682 | EDARADD | 1stExon;5'UTR;TSS1500 | N_Shore | 0.36 to 0.73 |
| cg06639320 | chr2:106,015,739 | FHL2 | 5'UTR;TSS200 | Island | 0.30 to 0.67 |
| cg22454769 | chr2:106,015,767 | FHL2 | 5'UTR;TSS200 | Island | 0.26 to 0.75 |
| cg23606718 | chr2:131,513,927 | FAM123C | 1stExon;5'UTR | Island | 0.06 to 0.29 |
| cg26271591 | chr2:178,125,956 | NFE2L2 | 5'UTR;Body | N_Shelf | 0.33 to 0.61 |
| cg27241845 | chr2:233,250,370 | intergenic | - | N_Shore | 0.58 to 0.79 |
| cg03329539 | chr2:233,283,329 | intergenic | - | N_Shore | 0.33 to 0.57 |
| cg05951221 | chr2:233,284,402 | intergenic | - | Island | 0.30 to 0.60 |
| cg21566642 | chr2:233,284,661 | intergenic | - | Island | 0.29 to 0.63 |
| cg01940273 | chr2:233,284,934 | intergenic | - | Island | 0.51 to 0.77 |
| cg19859270 | chr3:98,251,294 | GPR15 | 1stExon | open sea | 0.89 to 0.96 |
| cg02657160 | chr3:98,311,063 | CPOX | Body | N_Shore | 0.83 to 0.93 |
| cg07553761 | chr3:160,167,977 | TRIM59 | TSS1500 | Island | 0.14 to 0.46 |
| cg00481951 | chr3:187,387,650 | SST | Body | N_Shore | 0.13 to 0.36 |
| cg25478614 | chr3:187,387,866 | SST | Body | N_Shore | 0.32 to 0.54 |
| cg02650266 | chr4:147,558,239 | intergenic | - | Island | 0.03 to 0.23 |
| cg03991871 | chr5:368,447 | AHRR | Body | N_Shore | 0.75 to 0.95 |
| cg23576855 | chr5:373,299 | AHRR | Body | N_Shore | 0.33 to 0.86 |
| cg05575921 | chr5:373,378 | AHRR | Body | N_Shore | 0.57 to 0.90 |
| cg26703534 | chr5:377,358 | AHRR | Body | S_Shelf | 0.62 to 0.77 |
| cg14817490 | chr5:392,920 | AHRR | Body | open sea | 0.20 to 0.44 |
| cg25648203 | chr5:395,444 | AHRR | Body | open sea | 0.78 to 0.91 |
| cg21161138 | chr5:399,360 | AHRR | Body | open sea | 0.67 to 0.84 |
| cg08234504 | chr5:139,013,317 | intergenic | - | N_Shelf | 0.25 to 0.41 |
| cg23500537 | chr5:140,419,819 | intergenic | - | open sea | 0.34 to 0.59 |
| cg16867657 | chr6:11,044,877 | ELOVL2 | TSS1500 | Island | 0.39 to 0.80 |
| cg24724428 | chr6:11,044,888 | ELOVL2 | TSS1500 | Island | 0.09 to 0.45 |
| cg21572722 | chr6:11,044,894 | ELOVL2 | TSS1500 | Island | 0.32 to 0.56 |
| cg22736354 | chr6:18,122,719 | NHLRC1 | 1stExon | Island | 0.20 to 0.42 |
| cg06126421 | chr6:30,720,080 | intergenic | - | open sea | 0.55 to 0.89 |
| cg24859433 | chr6:30,720,203 | intergenic | - | open sea | 0.81 to 0.93 |
| cg15342087 | chr6:30,720,209 | intergenic | - | open sea | 0.82 to 0.93 |
| cg22132788 | chr7:45,002,486 | MYO1G | Body | Island | 0.68 to 0.95 |
| cg12803068 | chr7:45,002,919 | MYO1G | Body | S_Shore | 0.53 to 0.92 |
| cg14361627 | chr7:130,419,116 | KLF14 | TSS1500 | Island | 0.10 to 0.36 |
| cg08097417 | chr7:130,419,133 | KLF14 | TSS1500 | Island | 0.12 to 0.31 |
| cg07955995 | chr7:130,419,159 | KLF14 | TSS1500 | Island | 0.02 to 0.18 |
| cg21322436 | chr7:145,812,842 | CNTNAP2 | TSS1500 | N_Shore | 0.18 to 0.38 |
| cg25949550 | chr7:145,814,306 | CNTNAP2 | Body | S_Shore | 0.12 to 0.24 |
| cg21611682 | chr11:68,138,269 | LRP5 | Body | open sea | 0.53 to 0.68 |
| cg11660018 | chr11:86,510,915 | PRSS23 | TSS1500 | N_Shore | 0.50 to 0.68 |
| cg18473521 | chr12:54,448,265 | HOXC4 | Body | S_Shore | 0.39 to 0.77 |
| cg01528542 | chr12:81,468,232 | intergenic | - | N_Shelf | 0.50 to 0.84 |
| cg04875128 | chr15:31,775,895 | OTUD7A | Body | Island | 0.02 to 0.45 |
| cg21296230 | chr15:33,010,536 | GREM1 | 5'UTR | Island | 0.12 to 0.37 |
| cg23161492 | chr15:90,357,202 | ANPEP | 5'UTR | N_Shore | 0.18 to 0.48 |
| cg04208403 | chr16:49,525,807 | ZNF423 | Body | N_Shore | 0.48 to 0.67 |
| cg02228185 | chr17:3,379,567 | ASPA | 1stExon;Body | open sea | 0.57 to 0.92 |
| cg19572487 | chr17:38,476,024 | RARA | 5'UTR | S_Shore | 0.44 to 0.73 |
| cg25809905 | chr17:42,467,728 | ITGA2B | TSS1500 | open sea | 0.49 to 0.78 |
| cg19283806 | chr18:66,389,420 | CCDC102B | 5'UTR | open sea | 0.15 to 0.50 |
| cg03636183 | chr19:17,000,585 | F2RL3 | Body | N_Shore | 0.59 to 0.82 |
| cg17861230 | chr19:18,343,901 | PDE4C | Body | Island | 0.14 to 0.45 |
| cg07547549 | chr20:44,658,225 | SLC12A5 | Body | Island | 0.27 to 0.62 |

## The model
    prediction = W0 @ x + b + W2 @ relu(W1 @ x + b1)
- `W0`: shape (1, 63), `b`: shape (1,). The prediction is a single number, in years.
- Optional hidden layer: `W1`: (H, 63), `b1`: (H,), `W2`: (1, H), with 1 <= H <= 64. Leave these three keys out for
  a linear model.

Write `weights.py` with a function `build(features, classes)` that returns a dict of numpy arrays with these keys.
`features` is the list in `features.txt`, so inputs can be looked up by name, for example
`idx = {f: i for i, f in enumerate(features)}`; `classes` holds the one name of the target.

## Goal
Minimize the mean absolute error (MAE) of the predicted age on the hidden test set, in years. The scale of the
prediction matters, not only the ranking. For reference, predicting the training median for every person has an MAE
of about 17 years. The scores reported are MAE, the root-mean-square error, R^2 and the
Spearman and Pearson correlations.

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
