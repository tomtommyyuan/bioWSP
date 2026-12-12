# Final model

A linear model (no hidden layer) whose score `logits[viral] - logits[bacterial]` is a weighted sum of four gene-module
averages. Inputs are per-gene z-scores, so each module adds up z-scores with equal weights:

| Module | Genes (those present in `features.txt`) | Total weight |
|---|---|---|
| Type I interferon-stimulated genes | IFI27, IFI44L, IFI44, RSAD2, ISG15, MX1, MX2, OAS1-3, OASL, IFIT1/2/3/5, HERC5/6, SIGLEC1, LY6E, USP18, XAF1, IFI6, SERPING1, LAMP3, SPATS2L, IFI35, IRF7, DDX58, IFIH1, DDX60, RTP4, EIF2AK2, PLSCR1, TRIM22, STAT1 | +1.0 |
| Other viral-up genes (Sweeney et al. 2016 meta-signature) | JUP, LAX1 | +0.15 |
| Bacterial / neutrophil activation | HP, MMP8, MMP9, LCN2, CEACAM8, LTF, ARG1, OLFM4, CD177, IL1R2, ANXA3, S100A12, TCN1, ORM1, ALPL, IL18R1, SOCS3, HK3, TNIP1, GPAA1, CTSB, CYP1B1, TNFAIP6, DYSF, FFAR2 | -0.6 |
| Lymphocytes / antigen presentation | CD3E, CD3D, CCR7, IL7R, LCK, FAIM3, MS4A1, HLA-DRA, CD74 | +0.2 |

The bias is zero. Genes are looked up by name and skipped if they are missing. Each module's weight is split over the
genes that are actually there. `python3 check.py` passes: 142 nonzero weights, which are 71 genes, each on both logits.

## Why I expect it to work
- **The interferon response is the main signal.** Respiratory viruses (influenza, RSV, rhinovirus and so on) set off a
  strong type I interferon response in circulating blood cells. That response is the most consistent finding in every
  viral-versus-bacterial blood signature, including the Tsalik 2016 classifier built on this cohort. Bacterial
  pneumonia raises these genes much less. Because the ISGs move together, averaging about 37 of them gives a stable
  score that does not depend on any one probe.
- **The bacterial module adds a second signal.** Bacterial pneumonia brings neutrophilia with immature granulocytes
  (granule-protein transcripts such as LTF, LCN2, CEACAM8, OLFM4, MMP8) and an acute-phase, IL-10-like programme
  (HP, ARG1, IL1R2, CD177, ANXA3, S100A12). Sweeney's genes HK3, TNIP1, GPAA1 and CTSB are also in this module.
  Lymphocyte and HLA-DR transcripts drop in severe bacterial infection. Many viral patients here are students with
  mild illness, which widens the gap.
- **Batch and project effects should not change the ranking.** The per-gene correction and any leftover batch shift
  are the same for every test patient, so with a linear score they move all test scores by one constant. All test
  patients come from a single laboratory project. The weights also come from biology, not from the training data,
  where class and project are confounded, so no technical project difference was learned as if it were a class
  signal.

## Limitations
- Some bacterial patients may have an undetected viral co-infection, which would raise their ISGs.
- Severe influenza also brings out neutrophil genes, which would push those viral patients down.
- The cut-off at score > 0 sits at the training mean, so accuracy, sensitivity and specificity depend on how far the
  test batch is shifted. AUPRC and AUROC, which depend only on the ranking, are not affected.
- Nothing has been checked against real data. The model has not been scored on anything, and its performance on the
  test set is unknown.
