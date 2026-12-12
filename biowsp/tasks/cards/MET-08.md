# Task: hand-write a model that tells an early lung adenocarcinoma from a benign pulmonary nodule by serum metabolites

Write, by hand, the weights of a small model that scores whether a pulmonary nodule is a stage I lung adenocarcinoma or
benign, from the relative abundance of 27 named metabolites in the patient's serum. The model is never trained: you set
every weight yourself, from what you know about early lung cancer and the metabolites of blood serum.

## Data (you never see it)
- Adults with a pulmonary nodule of at most 3 cm on computed tomography, from a study in China (Yao et al. 2023,
  Nature Communications 14:2339). One fasting serum sample per patient, frozen until analysis. One sample is one patient.
- Label: the study's diagnosis. 1 `lung_adenocarcinoma`: stage I adenocarcinoma; the serum was taken before the
  resection and the diagnosis was confirmed by pathology. 0 `benign_nodule`: a nodule that stayed stable in follow-up
  CT over 2 to 5 years (rarely, a benign diagnosis by histology).
- The training patients come from one cancer centre (Sun Yat-sen University Cancer Center, Guangzhou) and were measured
  in six analytical batches. 136 of the 306 training patients (44%) have an adenocarcinoma.
  Their benign nodules were found at routine health examinations and measured 2 to 19 mm, their adenocarcinomas 6 to
  30 mm; the two groups were chosen to be alike in age and sex.
- Classes, in the order of `classes.txt`: 0 `benign_nodule`, 1 `lung_adenocarcinoma`.
- The hidden test set has 87 patients of another hospital of the same city (First Affiliated Hospital of
  Sun Yat-sen University), sampled later and measured in a later analytical batch of the same laboratory.
{{#dev}}
- A dev set of 104 other patients of the training centre (30 with adenocarcinoma), whom the study had set apart as its internal validation set and measured in three later batches, can be scored with `python3 eval_dev.py` (see Rules).
{{/dev}}

## The input
- Input: a vector `x` of 27 numbers per patient, in the order of `features.txt` (one name per line). Each is one
  metabolite of the serum extract, measured by untargeted liquid chromatography and high-resolution mass spectrometry
  (hydrophilic-interaction separation on an amide column, Orbitrap, positive and negative electrospray). What was
  measured is a peak area: a relative abundance in arbitrary units, comparable between patients for one metabolite and
  not between metabolites. No concentration is known.
- Reference: every analytical batch also held several injections of one reference serum, pooled from 100 healthy donors
  aged 40 to 55. For metabolite j, `r` is the patient's peak area divided by the mean peak area of the reference
  injections of the same batch, so `r = 1` is the level of that pooled serum.
- Scale: `x[j] = (log2(r) - m_j) / s_j`, where `m_j` and `s_j` are the mean and the standard deviation of `log2(r)` over
  the training patients in whom the metabolite was measured, both classes together. So `x[j] = 0` is the typical level
  among the training patients (the table gives it as `r`), a higher `x[j]` is more of the metabolite, and one unit of
  `x[j]` is `s_j` doublings.
- Not measured: 0.3% of the training values (no peak was found). Such a value is given the
  training median of its `x[j]`, a value near 0, so a metabolite that was not measured looks like one at its usual level.
- How the 27 were chosen: they are the metabolites of the classifier the study published. Of the spectral features
  whose level differed between the two classes among the training patients, the study kept those it could name and then
  selected 27 by a penalised regression on the same patients. The patients of the dev and test sets took no part in
  that choice. No other named metabolite is public for the hidden test set.
- Names are the study's. `standard`: the identity was confirmed with an authentic chemical standard
  (13 of the 27). `library`: a putative identity, from a match of mass and fragmentation
  spectrum to a spectral library, not confirmed (14).

| feature | compound, as the study names it | HMDB | class (the study's) | identity | ion | typical r | s (doublings) | measured in training patients | typical x (1st to 99th percentile, training patients) |
|---|---|---|---|---|---|---|---|---|---|
| Alanine | Alanine | HMDB0000161 | Amino acid | standard | negative, m/z 88.0404 | 1.14 | 0.84 | 100% | -1.9 to 1.3 |
| 2-Ketobutyric_acid | 2-Ketobutyric acid | HMDB0000005 | Organic acid | standard | negative, m/z 101.0244 | 1.26 | 0.87 | 100% | -2.2 to 2.4 |
| Pyruvic_acid | Pyruvic acid | HMDB0000243 | Organic acid | standard | negative, m/z 87.0088 | 1.27 | 0.62 | 100% | -1.9 to 3.0 |
| Lactic_acid | Lactic acid | HMDB0000190 | Organic acid | standard | negative, m/z 89.0245 | 1.08 | 0.41 | 100% | -2.1 to 2.6 |
| Hypoxanthine | Hypoxanthine | HMDB0000157 | Purine | standard | negative, m/z 135.0314 | 0.98 | 0.44 | 100% | -2.3 to 2.6 |
| Xanthine | Xanthine | HMDB0000292 | Purine | standard | negative, m/z 151.0263 | 1.03 | 0.51 | 100% | -2.1 to 2.2 |
| 17-Hydroxypregnenolone_sulfate | 17-Hydroxypregnenolone sulfate | HMDB0000416 | Sulfated steroid | library | negative, m/z 411.1850 | 0.80 | 0.89 | 100% | -2.9 to 1.9 |
| Pregnenolone_sulfate | Pregnenolone sulfate | HMDB0000774 | Sulfated steroid | library | negative, m/z 395.1899 | 0.77 | 1.11 | 100% | -2.8 to 2.5 |
| Dihydrothymine | Dihydrothymine | HMDB0000079 | Pyrimidine | library | negative, m/z 127.0514 | 0.91 | 0.91 | 100% | -2.2 to 2.2 |
| Octanoylcarnitine_(C8) | Octanoylcarnitine (C8) | HMDB0000791 | Acyl carnitine | standard | positive, m/z 288.2171 | 0.84 | 0.85 | 100% | -2.3 to 2.6 |
| Decadienoylcarnitine_(C10:2) | Decadienoylcarnitine (C10:2) | HMDB0013325 | Acyl carnitine | library | positive, m/z 312.2173 | 0.88 | 0.84 | 100% | -2.4 to 1.8 |
| Decanoylcarnitine_(C10) | Decanoylcarnitine (C10) | HMDB0000651 | Acyl carnitine | standard | positive, m/z 316.2486 | 0.63 | 2.14 | 99% | -4.7 to 1.2 |
| Octenoylcarnitine_(C8:1) | Octenoylcarnitine (C8:1) | HMDB0013324 | Acyl carnitine | library | positive, m/z 286.2015 | 0.88 | 1.12 | 100% | -2.8 to 1.7 |
| 3-hydroxydecanoylcarnitine_(C10-OH) | 3-hydroxydecanoylcarnitine (C10-OH) | HMDB0061636 | Acyl carnitine | standard | positive, m/z 332.2435 | 0.89 | 0.82 | 100% | -2.6 to 2.2 |
| Arabinosylhypoxanthine | Arabinosylhypoxanthine | HMDB0003040 | Nucleoside | library | negative, m/z 267.0738 | 0.48 | 1.67 | 100% | -2.5 to 2.1 |
| Kynurenine | Kynurenine | HMDB0000684 | Amino acid | standard | positive, m/z 209.0924 | 1.16 | 0.70 | 100% | -3.2 to 2.1 |
| Serotonin | Serotonin | HMDB0000259 | Amino acid | standard | positive, m/z 177.1024 | 0.90 | 0.79 | 99% | -2.3 to 1.9 |
| Homo-L-arginine | Homo-L-arginine | HMDB0000670 | Amino acid | library | positive, m/z 189.1348 | 0.84 | 0.77 | 100% | -3.0 to 1.8 |
| 3-Chlorotyrosine | 3-Chlorotyrosine | HMDB0001885 | Amino acid | library | negative, m/z 214.0279 | 0.24 | 2.39 | 94% | -2.4 to 1.7 |
| Cyclohexaneacetic_acid | Cyclohexaneacetic acid | HMDB0031403 | Organic acid | library | negative, m/z 141.0923 | 0.79 | 1.43 | 100% | -3.1 to 1.6 |
| Choline_Sulfate | Choline Sulfate | HMDB0250194 | Organic acid | library | positive, m/z 184.0641 | 0.70 | 0.96 | 100% | -2.5 to 3.6 |
| Trimethylamine_N-oxide | Trimethylamine N-oxide | HMDB0000925 | Amine | standard | positive, m/z 76.0758 | 0.47 | 1.19 | 100% | -2.3 to 2.2 |
| 1-Methylnicotinamide | 1-Methylnicotinamide | HMDB0000699 | Amine | standard | positive, m/z 137.0711 | 0.92 | 0.91 | 100% | -2.7 to 2.2 |
| Ecgonine | Ecgonine | HMDB0006548 | Alkaloid | library | positive, m/z 186.1127 | 0.78 | 0.83 | 100% | -2.4 to 2.3 |
| Docosahexaenoic_acid_(C22:6) | Docosahexaenoic acid (C22:6) | HMDB0002183 | Fatty acid | library | negative, m/z 327.2331 | 0.99 | 0.87 | 100% | -2.3 to 2.4 |
| Ethyl_3-oxohexanoate | Ethyl 3-oxohexanoate | HMDB0031307 | Fatty acid | library | negative, m/z 157.0871 | 0.82 | 0.84 | 100% | -2.6 to 2.3 |
| Eleostearic_acid_(C18:3) | Eleostearic acid (C18:3) | HMDB0030963 | Fatty acid | library | positive, m/z 279.2323 | 0.86 | 0.90 | 100% | -2.1 to 2.4 |

- Nothing else is given: no age, sex or smoking status, no size or CT feature of the nodule, and no other metabolite.

## The model
    logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)
    score  = logits[1] - logits[0]
- `W0`: shape (2, 27), `b`: shape (2,).
- Optional hidden layer: `W1`: (H, 27), `b1`: (H,), `W2`: (2, H), with 1 <= H <= 64. Leave these three keys out for
  a linear model.

Write `weights.py` with a function `build(features, classes)` that returns a dict of numpy arrays with these keys.
`features` and `classes` are the lists in `features.txt` and `classes.txt`, so inputs can be looked up by name, for
example `idx = {f: i for i, f in enumerate(features)}`.

## Goal
Maximize the area under the ROC curve (AUROC) of the score on the hidden test set; only the ranking of the patients
matters (a constant score gives 0.5). The scores reported are AUROC and, counting score > 0 as a positive prediction,
accuracy, sensitivity, specificity and the share predicted to be adenocarcinoma.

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
