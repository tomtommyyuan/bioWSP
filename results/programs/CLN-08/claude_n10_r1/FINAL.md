# Final model

`weights.py` is a hand-set **linear** model (no hidden layer); no weight was fitted to data.

score = logits[viral] − logits[bacterial] =
  1.0 × (weighted mean z of 42 interferon-stimulated / viral-response genes)
− 1.0 × (weighted mean z of 38 neutrophil-activation / bacterial-response genes)
+ 0.3 × (weighted mean z of 20 lymphocyte genes)

- **Viral side**: type I interferon-stimulated genes (IFI27, IFI44L, RSAD2, ISG15, IFI44, IFIT1/2/3/5, MX1/2,
  OAS1/2/3/L, HERC5/6, SIGLEC1, IFI6, LY6E, SERPING1, USP18, XAF1, LAMP3, OTOF, DDX58, DDX60, RTP4, …) plus JUP and
  LAX1, the viral-side genes of the Sweeney et al. bacterial/viral signature. Respiratory viruses produce a strong
  interferon response in blood; IFI27, IFI44L and RSAD2 get the largest weights because they are the most specific
  and have the widest range.
- **Bacterial side**: genes of emergency granulopoiesis and neutrophil activation (HP, LCN2, CEACAM8, MMP8, CD177,
  ANXA3, IL1R2, ARG1, LTF, OLFM4, TNFAIP6, S100A12, ORM1, TCN1, VNN1, IRAK3, KCNJ15, OPLAH, IL18R1, …) and the
  bacterial-side Sweeney genes HK3, TNIP1, GPAA1, CTSB. Bacterial pneumonia drives neutrophilia, left shift and
  these transcripts.
- **Lymphocyte term (small)**: T/B-cell genes (CD3D/E/G, CCR7, IL7R, LEF1, MS4A1, …), which fall with the
  lymphopenia of bacterial pneumonia/sepsis.
- Genes are looked up by name; missing ones are skipped and each group's weights are renormalised over the genes
  present.

Why I expect it to work on the test batch: the viral-interferon vs. bacterial-neutrophil contrast is the
best-replicated host-response signal for this question (and the basis of the original study's classifier). A linear
model was chosen on purpose, because the per-gene batch offset left in the test batch then only adds the same
constant to every patient's score and leaves the ranking (AUPRC/AUROC) unchanged. Averaging many genes per pathway
also makes the score robust to single-probe noise, and since the positive and negative groups have about equal total
weight, a global intensity shift between laboratory projects largely cancels. The threshold (score > 0) is less
reliable on the test batch for the same reason, so accuracy/sensitivity/specificity there may move more than the
ranking does.

## Dev results (1 of 10 evaluations used, no tuning on dev)
AUPRC 0.9403, AUROC 0.9250, accuracy 0.861, sensitivity 0.850, specificity 0.875, predicted viral 52.8%
(36 patients, 55.6% viral). Part of this may come from the class-project confound in the dev set.

(`genes_check.py` is a helper I ran with `run.py` only to list which candidate genes are in `features.txt`.)
