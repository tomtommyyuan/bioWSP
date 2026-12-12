# Final model: hand-set viral vs. bacterial host-response score

## What it does
This is a linear model with no hidden layer. Every weight was set by hand. No weight was fitted to any data, real or synthetic.
`score = Σ_module (module weight × weighted mean of the module genes' z-scores)`, with W0[viral] = +w/2,
W0[bacterial] = −w/2, and a small bias (+0.1 toward viral) that only moves the threshold. Every gene is looked up by name, and a gene that is missing is simply skipped (each module's weights are renormalised over the genes that are present).

| Module | Genes (those present) | Weight |
|---|---|---|
| Type I interferon-stimulated genes | IFI27, IFI44L, RSAD2, ISG15 (heaviest), IFIT1/3, IFI44, HERC5, OAS1-3, OASL, MX1, SIGLEC1, IFI6, EPSTI1, LY6E, USP18, plus about 20 more ISGs | +1.00 |
| Neutrophil activation, emergency granulopoiesis and acute phase | LCN2, LTF, MMP8, CEACAM8, OLFM4, CD177, ARG1, ANXA3, S100A12, MMP9, IL1R2, TLR5, HP, ORM1, ALPL, KCNJ15, PFKFB3, DEFA4, CAMP, TNFAIP6, SOCS3, CD163, etc. | −0.60 |
| Sweeney et al. bacterial genes | HK3, TNIP1, GPAA1, CTSB | −0.35 |
| Herberg et al. bacterial gene | FAM89A (not in this array's gene list, so it contributes nothing here) | −0.20 |
| Sweeney et al. viral genes | JUP, LAX1 | +0.25 |
| Lymphocytes | CD3E, CD247, LCK, CCR7, IL7R, MS4A1, CD79A, KLRB1, GZMK, FCER1A | +0.20 |

## Why I expect it to work
- **The interferon response is the strongest and most consistently reproduced blood marker of acute viral infection.** It has been shown for influenza, RSV, rhinovirus and other viruses, in the Tsalik/Zaas cohorts and in the meta-analyses by Sweeney and by Herberg. The genes are strongly co-regulated, so their mean is a stable index that resists noise from any single probe. I left out genes driven mainly by IFN-gamma (GBP1, STAT1, CXCL10, FCGR1A) because they also rise in bacterial infection.
- **Bacterial pneumonia and sepsis bring neutrophilia, a left shift and an acute-phase response.** The left shift and the release of immature neutrophils show up as granule-protein transcripts (LCN2, LTF, MMP8, CEACAM8, OLFM4); the acute-phase response shows up as genes such as HP, ARG1, IL1R2, CD177 and ANXA3. These genes are much less induced in viral respiratory infection, and especially little in the mildly ill students who make up much of the viral class. Lymphopenia is also more marked in bacterial sepsis, so lymphocyte genes get a small positive weight.
- **The model is robust to the batch and project problems in the task.** The residual batch offset is one number per gene, the same for every test patient. That shifts all test scores by the same constant and cannot change their ranking, and averaging over many genes damps any scale effects that remain. Because nothing was fitted, the confound between class and laboratory project in the training batch cannot leak into the weights.

## Known risks
- Viral patients who present late or have a weak interferon response will be missed.
- Bacterial patients with a viral co-infection may score as viral.
- Severely ill viral patients seen in the emergency department can have strong neutrophil activation.
