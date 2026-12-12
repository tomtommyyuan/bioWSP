# Final model: hand-set linear score, viral vs bacterial evidence

`weights.py` builds a linear model (no hidden layer). The score is a weighted sum of four gene modules. Within each
module, a gene's weight is divided by the total weight of the module's genes found in the feature list. Missing genes
are skipped. Each module's average is then multiplied by the module's weight:

| module | genes (present on the array) | module weight |
|---|---|---|
| Type I interferon-stimulated genes | ~40 ISGs. IFI27, IFI44L and RSAD2 get weight 2; ISG15, SIGLEC1, IFI44, IFIT1, MX1, HERC5 and IFI6 get 1.5; the rest (IFIT2/3/5, MX2, OAS1-3, OASL, HERC6, LY6E, USP18, XAF1, SERPING1, LAMP3, RTP4, DDX60, ...) get 0.5 to 1 | +1.0 |
| Other genes higher in viral infection (Sweeney 2015) | JUP, LAX1 | +0.3 |
| Neutrophil activation, emergency granulopoiesis, acute phase | HK3, TNIP1, GPAA1, CTSB (Sweeney's bacterial genes), CD177, MMP8, ARG1, ANXA3, IL1R2, HP, ORM1, MMP9, S100A12, ALPL, LCN2, CEACAM8, OLFM4, LTF, CAMP, DEFA4, CD24, and others | -1.0 |
| Antigen presentation and naive lymphocyte genes (lower in bacterial sepsis) | HLA-DRA, CD74, HLA-DPA1, HLA-DMB, CCR7, KLRB1, CD3E | +0.3 |

`W0[viral] = w/2`, `W0[bacterial] = -w/2`, `b = 0`, so `score = w · x`.

## Why I expect it to work
- Respiratory viruses trigger a strong type I interferon response in blood leukocytes. This is the most consistent
  finding in published host-response signatures (Zaas, Herberg, Sweeney, Tsalik). Bacterial pneumonia mostly lacks it.
  The ISGs rise and fall together, so averaging about 40 of them gives a stable estimate of that one signal.
- Bacterial infections instead activate neutrophils and push immature granulocytes into the blood (LCN2, CEACAM8,
  DEFA4, LTF), and they lower HLA class II expression. This signal is largely separate from the interferon signal, so
  it adds information.
- Only the ranking within the test set matters, and all test patients come from one batch and one project. A leftover
  per-gene batch offset adds the same constant to every test score, so it does not change the ranking. Because many
  genes are averaged, no single gene's batch artefact dominates.
- Nothing was fitted. All weights are round numbers set from the literature, so there is nothing to overfit to the
  training data's project confound.

## Dev results (36 patients, 55.6% viral)
- Final model (sha c645e71640ce): **AUPRC 0.943**, AUROC 0.931, accuracy 0.889, sensitivity 0.850, specificity 0.938,
  predicted viral 50%.
- Diagnostic run, ISG module alone: AUPRC 0.874, AUROC 0.881.

So the bacterial (neutrophil) module improved the dev score. In the dev set, class and laboratory project go together,
so part of that gain could come from the project difference rather than biology. I kept the module anyway because the
biology behind it is well established, and I did no further tuning on the dev set (2 of the 10 evaluations used).
