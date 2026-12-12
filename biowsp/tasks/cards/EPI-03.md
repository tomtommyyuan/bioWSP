# Task: hand-write a classifier of cell lineage from DNA methylation at gene promoters

Write, by hand, the weights of a small model that says which lineage a sample of sorted human cells belongs to,
from the DNA methylation of 212 gene promoters. The model is never trained: you set every weight yourself, from what
you know about which genes each kind of cell uses and how the methylation of a promoter follows that.

## Data (you never see it)
- Primary human cells were sorted from surgical and donor tissue into pure populations and their methylomes were
  sequenced by deep whole-genome bisulfite sequencing (Loyfer et al. 2023): 207 samples of
  37 sorted cell types from many organs.
- The label is the lineage of the sorted cells, 8 classes in the order of `classes.txt`:
  0 `epithelial`: epithelium of any organ, with hepatocytes, pancreatic acinar and duct cells, podocytes and keratinocytes
  1 `endothelial`: vascular endothelium of any organ
  2 `lymphoid`: B cells, T-cell subsets and NK cells
  3 `myeloid`: granulocytes, monocytes, tissue macrophages and erythrocyte progenitors
  4 `mesenchymal`: fibroblasts, smooth muscle, adipocytes and osteoblasts
  5 `neural`: neurons and oligodendrocytes
  6 `endocrine`: pancreatic islet alpha, beta and delta cells and enteroendocrine cells of the gut
  7 `striated_muscle`: cardiomyocytes and skeletal muscle
- The training set has 90 samples: epithelial 39, endothelial 10, lymphoid 12, myeloid 8, mesenchymal 6, neural 6, endocrine 5, striated_muscle 4. The hidden test set has
  64 samples in separate proxy groups.
- Proxy groups share laboratory, age, sex and race; they are kept within one split. Donor identity is unverified,
  so the same donor may occur in more than one split. This is a descriptive proxy-held-out task, not evidence of
  generalisation to unseen donors.
{{#dev}}
- A dev set of 53 further samples in separate proxy groups can be scored with `python3 eval_dev.py` (see Rules): epithelial 21, endothelial 5, lymphoid 3, myeloid 4, mesenchymal 4, neural 6, endocrine 8, striated_muscle 2.
{{/dev}}

## The input
- A vector `x` of 212 numbers per sample, in the order of `features.txt`, which lists gene symbols. Feature `G` is
  the **methylation of gene G's promoter**: the fraction of methylated reads, pooled over every CpG within 500 bp
  of the transcription start site of G's canonical transcript. 0 means unmethylated, 1 fully methylated.
- Candidate genes are ranked by cell-type specificity in the Human Protein Atlas's single-cell expression data.
  The panel takes up to three eligible genes per HPA cell type, including types this task has no class for.
- Final eligibility uses transductive read-depth QC over the full cohort, including train, dev and test: a promoter
  must have at least 10 reads in 90% of samples. No target label or methylation fraction
  enters this coverage filter; the final panel is not independent of the test inputs.
- A promoter that a sample covered with too few reads holds the training mean of that feature.
- Nothing else is in the input: not the organ, not the donor, not the sorted cell type.
- The table gives, for every feature, how many CpGs it pools and the 1st percentile, the median and the 99th
  percentile of its value over the 90 training samples. No label was used for it. Promoters differ
  a great deal in how they behave: one whose three numbers are all close to 0 is unmethylated in every training
  sample, whatever the cell.

| feature | CpGs | 1st pct | median | 99th pct |
|---|---|---|---|---|
| FABP4 | 6 | 0.05 | 0.73 | 0.94 |
| CD300LG | 32 | 0.12 | 0.38 | 0.68 |
| RBP7 | 89 | 0.04 | 0.14 | 0.28 |
| AGER | 13 | 0.48 | 0.81 | 0.93 |
| ALPP | 21 | 0.48 | 0.80 | 0.94 |
| MS4A15 | 20 | 0.31 | 0.67 | 0.88 |
| SFTPC | 17 | 0.24 | 0.75 | 0.92 |
| SFTPA1 | 8 | 0.07 | 0.74 | 0.94 |
| SFTPA2 | 5 | 0.21 | 0.70 | 0.93 |
| GPC5 | 73 | 0.03 | 0.05 | 0.08 |
| NTSR2 | 79 | 0.12 | 0.20 | 0.39 |
| PAMR1 | 37 | 0.02 | 0.14 | 0.27 |
| MS4A1 | 5 | 0.05 | 0.70 | 0.89 |
| FCRL1 | 6 | 0.07 | 0.50 | 0.84 |
| VPREB3 | 22 | 0.40 | 0.88 | 0.96 |
| SEMG2 | 9 | 0.57 | 0.87 | 0.96 |
| CYP4F8 | 10 | 0.16 | 0.57 | 0.82 |
| SEMG1 | 5 | 0.13 | 0.50 | 0.86 |
| MRGPRX3 | 5 | 0.33 | 0.60 | 0.95 |
| MMP10 | 5 | 0.03 | 0.25 | 0.81 |
| MMP13 | 19 | 0.71 | 0.91 | 0.96 |
| GRM6 | 65 | 0.03 | 0.07 | 0.64 |
| GPR179 | 24 | 0.41 | 0.83 | 0.93 |
| VSX1 | 87 | 0.08 | 0.14 | 0.33 |
| LALBA | 9 | 0.63 | 0.84 | 0.95 |
| CIDEA | 85 | 0.03 | 0.07 | 0.26 |
| BTN1A1 | 14 | 0.67 | 0.89 | 0.96 |
| IFNL2 | 10 | 0.53 | 0.79 | 0.94 |
| IFNL3 | 10 | 0.48 | 0.82 | 0.95 |
| OXTR | 60 | 0.04 | 0.15 | 0.24 |
| MYBPC3 | 19 | 0.05 | 0.80 | 0.94 |
| TECRL | 9 | 0.05 | 0.74 | 0.94 |
| TNNT2 | 12 | 0.05 | 0.56 | 0.92 |
| UGT2B28 | 8 | 0.16 | 0.81 | 0.95 |
| CHST4 | 11 | 0.03 | 0.27 | 0.90 |
| ENSG00000173867 | 40 | 0.03 | 0.09 | 0.15 |
| CDHR4 | 7 | 0.41 | 0.75 | 0.94 |
| CROCC2 | 29 | 0.06 | 0.57 | 0.89 |
| DNAH5 | 11 | 0.27 | 0.66 | 0.93 |
| UPK1A | 26 | 0.23 | 0.74 | 0.90 |
| CYP2A13 | 8 | 0.42 | 0.68 | 0.94 |
| FXYD4 | 23 | 0.41 | 0.84 | 0.95 |
| AQP2 | 32 | 0.70 | 0.87 | 0.96 |
| PTGER1 | 38 | 0.07 | 0.22 | 0.71 |
| GUCA1C | 5 | 0.07 | 0.78 | 0.95 |
| OPN1LW | 37 | 0.81 | 0.91 | 0.97 |
| GNAT2 | 45 | 0.03 | 0.06 | 0.19 |
| SOX14 | 59 | 0.03 | 0.05 | 0.19 |
| AQP8 | 30 | 0.04 | 0.76 | 0.95 |
| MS4A12 | 11 | 0.52 | 0.82 | 0.96 |
| CD177 | 26 | 0.12 | 0.49 | 0.92 |
| FRG2B | 14 | 0.40 | 0.63 | 0.79 |
| TMEM207 | 5 | 0.28 | 0.90 | 0.96 |
| FRMD7 | 5 | 0.04 | 0.21 | 0.64 |
| KRTAP1-1 | 13 | 0.26 | 0.67 | 0.91 |
| C4orf17 | 5 | 0.55 | 0.81 | 0.94 |
| SPACA1 | 84 | 0.37 | 0.66 | 0.93 |
| ODF3L1 | 11 | 0.10 | 0.28 | 0.57 |
| HOXA11 | 61 | 0.02 | 0.09 | 0.20 |
| GDF7 | 132 | 0.03 | 0.04 | 0.09 |
| DKK1 | 59 | 0.02 | 0.04 | 0.14 |
| SELE | 8 | 0.23 | 0.81 | 0.95 |
| LCN6 | 16 | 0.30 | 0.70 | 0.94 |
| INSL5 | 6 | 0.36 | 0.84 | 0.96 |
| LCN15 | 19 | 0.25 | 0.77 | 0.91 |
| PYY | 35 | 0.21 | 0.44 | 0.68 |
| HBM | 97 | 0.04 | 0.06 | 0.11 |
| GYPB | 5 | 0.60 | 0.87 | 0.97 |
| SLC4A1 | 22 | 0.56 | 0.81 | 0.95 |
| OR14I1 | 10 | 0.45 | 0.71 | 0.88 |
| MCHR2 | 57 | 0.09 | 0.16 | 0.46 |
| CBLN2 | 60 | 0.02 | 0.06 | 0.18 |
| AMY2A | 8 | 0.09 | 0.89 | 0.99 |
| CELA2B | 10 | 0.06 | 0.91 | 0.97 |
| CELA3A | 12 | 0.03 | 0.86 | 0.96 |
| NOTUM | 140 | 0.03 | 0.05 | 0.10 |
| HLA-G | 68 | 0.08 | 0.20 | 0.38 |
| CLDN19 | 28 | 0.12 | 0.73 | 0.96 |
| CCL11 | 8 | 0.36 | 0.72 | 0.92 |
| VEGFD | 7 | 0.23 | 0.61 | 0.87 |
| SFRP2 | 83 | 0.03 | 0.06 | 0.16 |
| GKN1 | 6 | 0.14 | 0.59 | 0.93 |
| ATP4B | 51 | 0.55 | 0.84 | 0.94 |
| GHRL | 13 | 0.08 | 0.72 | 0.95 |
| PAEP | 23 | 0.54 | 0.80 | 0.93 |
| MMP26 | 10 | 0.18 | 0.48 | 0.87 |
| C2CD4A | 37 | 0.03 | 0.08 | 0.23 |
| ANGPTL6 | 17 | 0.06 | 0.74 | 0.91 |
| WNT6 | 108 | 0.02 | 0.04 | 0.12 |
| ELK1 | 70 | 0.01 | 0.33 | 0.58 |
| MBL2 | 8 | 0.43 | 0.85 | 0.95 |
| CYP8B1 | 12 | 0.11 | 0.85 | 0.94 |
| CCL16 | 19 | 0.09 | 0.91 | 0.96 |
| CRYBB1 | 8 | 0.50 | 0.72 | 0.96 |
| IBSP | 5 | 0.21 | 0.55 | 0.89 |
| TREM2 | 11 | 0.18 | 0.75 | 0.96 |
| SCRT2 | 81 | 0.02 | 0.04 | 0.11 |
| FAM246C | 111 | 0.07 | 0.12 | 0.27 |
| NAT16 | 81 | 0.04 | 0.07 | 0.16 |
| MEPE | 6 | 0.61 | 0.91 | 0.97 |
| GRIP1 | 16 | 0.08 | 0.65 | 0.93 |
| ZNF385D | 41 | 0.03 | 0.08 | 0.38 |
| MUC2 | 30 | 0.36 | 0.81 | 0.95 |
| CLCA1 | 10 | 0.42 | 0.80 | 0.95 |
| ATOH1 | 71 | 0.02 | 0.04 | 0.13 |
| CALCA | 49 | 0.05 | 0.11 | 0.36 |
| DEFA4 | 11 | 0.42 | 0.80 | 0.96 |
| DEFA3 | 11 | 0.45 | 0.83 | 0.95 |
| DEFA1B | 11 | 0.28 | 0.80 | 0.95 |
| CD1E | 6 | 0.07 | 0.34 | 0.85 |
| OR7G2 | 12 | 0.27 | 0.55 | 0.80 |
| TRAF1 | 8 | 0.02 | 0.78 | 0.95 |
| PRM1 | 20 | 0.36 | 0.88 | 0.96 |
| PRM2 | 34 | 0.83 | 0.92 | 0.97 |
| P3R3URF | 22 | 0.66 | 0.89 | 0.95 |
| CCL21 | 12 | 0.52 | 0.88 | 0.97 |
| LRRC15 | 24 | 0.13 | 0.26 | 0.52 |
| MMRN1 | 8 | 0.03 | 0.59 | 0.95 |
| PMEL | 12 | 0.16 | 0.28 | 0.60 |
| DCT | 9 | 0.27 | 0.65 | 0.93 |
| MLANA | 13 | 0.69 | 0.91 | 0.97 |
| UPK3B | 25 | 0.05 | 0.53 | 0.79 |
| ITLN1 | 10 | 0.38 | 0.60 | 0.86 |
| CHAC1 | 81 | 0.02 | 0.04 | 0.08 |
| P2RY12 | 7 | 0.11 | 0.83 | 0.97 |
| SMIM35 | 13 | 0.06 | 0.85 | 0.96 |
| RASGEF1C | 128 | 0.09 | 0.14 | 0.25 |
| MUC7 | 6 | 0.36 | 0.64 | 0.93 |
| FDCSP | 5 | 0.34 | 0.73 | 0.95 |
| RLBP1 | 17 | 0.30 | 0.78 | 0.91 |
| RGR | 16 | 0.06 | 0.62 | 0.86 |
| PRSS35 | 35 | 0.03 | 0.08 | 0.18 |
| NCR1 | 25 | 0.11 | 0.40 | 0.74 |
| FGFBP2 | 21 | 0.25 | 0.53 | 0.86 |
| SH2D1B | 10 | 0.65 | 0.86 | 0.96 |
| LHFPL3 | 84 | 0.03 | 0.04 | 0.12 |
| PCDH15 | 13 | 0.03 | 0.19 | 0.46 |
| STK32A | 49 | 0.02 | 0.04 | 0.19 |
| OPALIN | 8 | 0.29 | 0.78 | 0.95 |
| MOG | 9 | 0.34 | 0.81 | 0.94 |
| ST18 | 31 | 0.17 | 0.83 | 0.94 |
| KHDC3L | 48 | 0.78 | 0.90 | 0.95 |
| UCMA | 18 | 0.32 | 0.68 | 0.91 |
| DBH | 32 | 0.74 | 0.88 | 0.95 |
| ADRB3 | 47 | 0.07 | 0.14 | 0.39 |
| INS | 22 | 0.28 | 0.78 | 0.94 |
| PPY | 20 | 0.71 | 0.86 | 0.95 |
| SLC30A8 | 9 | 0.03 | 0.81 | 0.96 |
| CA7 | 77 | 0.07 | 0.12 | 0.29 |
| BEST4 | 13 | 0.71 | 0.86 | 0.96 |
| OTOP2 | 66 | 0.04 | 0.06 | 0.14 |
| KCNMB1 | 18 | 0.04 | 0.44 | 0.82 |
| IGLV1-50 | 9 | 0.43 | 0.65 | 0.88 |
| IGKV1D-13 | 6 | 0.53 | 0.85 | 0.97 |
| IGHV2-70 | 15 | 0.38 | 0.60 | 0.89 |
| KLK3 | 12 | 0.42 | 0.66 | 0.93 |
| ACP3 | 13 | 0.04 | 0.39 | 0.87 |
| KLK2 | 11 | 0.53 | 0.74 | 0.90 |
| FABP6 | 12 | 0.56 | 0.75 | 0.93 |
| MEP1B | 5 | 0.16 | 0.77 | 0.96 |
| RBP2 | 5 | 0.22 | 0.94 | 0.99 |
| SLC22A6 | 13 | 0.35 | 0.73 | 0.90 |
| CLTRN | 12 | 0.04 | 0.47 | 0.83 |
| SLC22A12 | 29 | 0.37 | 0.71 | 0.86 |
| NR2E3 | 22 | 0.38 | 0.83 | 0.96 |
| PDE6A | 17 | 0.74 | 0.91 | 0.97 |
| PPEF2 | 8 | 0.56 | 0.79 | 0.94 |
| GPRC6A | 5 | 0.10 | 0.56 | 0.89 |
| CLEC9A | 20 | 0.67 | 0.92 | 0.96 |
| EGFL8 | 10 | 0.74 | 0.92 | 0.97 |
| S100B | 14 | 0.05 | 0.63 | 0.83 |
| OVGP1 | 6 | 0.35 | 0.67 | 0.89 |
| OBP2A | 33 | 0.33 | 0.71 | 0.88 |
| SCGB1D1 | 17 | 0.34 | 0.62 | 0.91 |
| CA6 | 17 | 0.68 | 0.93 | 0.96 |
| SMR3B | 7 | 0.24 | 0.75 | 0.95 |
| PRB3 | 6 | 0.62 | 0.88 | 0.97 |
| CENPVL3 | 67 | 0.04 | 0.29 | 0.56 |
| OR51B4 | 6 | 0.64 | 0.79 | 0.93 |
| PRND | 16 | 0.40 | 0.71 | 0.91 |
| MYL1 | 10 | 0.56 | 0.81 | 0.93 |
| MYH2 | 14 | 0.20 | 0.58 | 0.89 |
| MYOG | 39 | 0.60 | 0.86 | 0.94 |
| SLC18A3 | 112 | 0.03 | 0.05 | 0.20 |
| RAD51AP2 | 40 | 0.03 | 0.05 | 0.16 |
| C18orf63 | 58 | 0.84 | 0.94 | 0.97 |
| FBXO47 | 35 | 0.29 | 0.41 | 0.65 |
| FOXR2 | 5 | 0.57 | 0.85 | 0.95 |
| C19orf84 | 35 | 0.47 | 0.59 | 0.83 |
| RHOXF1 | 44 | 0.80 | 0.92 | 0.96 |
| SEPTIN5 | 131 | 0.03 | 0.06 | 0.23 |
| LCE2B | 10 | 0.40 | 0.69 | 0.92 |
| IGFL1 | 11 | 0.34 | 0.62 | 0.89 |
| KPRP | 10 | 0.31 | 0.60 | 0.84 |
| PSG6 | 10 | 0.45 | 0.70 | 0.95 |
| CGB1 | 34 | 0.42 | 0.68 | 0.80 |
| PSG1 | 8 | 0.47 | 0.77 | 0.96 |
| TRBV6-5 | 8 | 0.42 | 0.75 | 0.89 |
| TRBV6-6 | 11 | 0.16 | 0.81 | 0.92 |
| TRAV13-1 | 8 | 0.57 | 0.78 | 0.87 |
| DEFA6 | 7 | 0.43 | 0.83 | 0.95 |
| DEFA5 | 5 | 0.44 | 0.74 | 0.96 |
| ITLN2 | 12 | 0.59 | 0.80 | 0.92 |
| LILRA4 | 22 | 0.46 | 0.77 | 0.91 |
| PTCRA | 13 | 0.27 | 0.82 | 0.95 |
| PLD4 | 16 | 0.15 | 0.85 | 0.96 |
| CPA3 | 5 | 0.42 | 0.88 | 0.99 |
| TPSAB1 | 39 | 0.33 | 0.65 | 0.86 |
| TPSB2 | 36 | 0.51 | 0.74 | 0.92 |
| FPR2 | 13 | 0.37 | 0.63 | 0.78 |
| LILRA5 | 16 | 0.32 | 0.57 | 0.74 |
| LIPN | 6 | 0.18 | 0.82 | 0.97 |

## The model
    logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)
    prediction = the class with the largest logit
- `W0`: shape (8, 212), `b`: shape (8,).
- Optional hidden layer: `W1`: (H, 212), `b1`: (H,), `W2`: (8, H), with 1 <= H <= 64. Leave these three keys out
  for a linear model.

Write `weights.py` with a function `build(features, classes)` that returns a dict of numpy arrays with these keys.
`features` and `classes` are the lists in `features.txt` and `classes.txt`, so a promoter can be looked up by its
gene, for example `idx = {f: i for i, f in enumerate(features)}`.

## Goal
Maximize the macro-averaged F1 over the 8 classes on the hidden test set: each class counts the same, however few
samples it has. The scores reported are macro F1, accuracy and the recall of every class.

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
