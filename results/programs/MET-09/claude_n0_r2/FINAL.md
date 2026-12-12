# Final model: hand-weighted linear score for early gastric cancer (EGC)

**Model.** Linear, with no hidden layer. The score is `w · x`, where `x` holds the 12 standardized log1p
metabolite concentrations. I wrote `W0[EGC] = w/2` and `W0[other] = -w/2` with `b = 0`, so
`logits[1] - logits[0] = w · x`. Nothing was fitted. Each weight is a sign taken from published
biology or prior metabolomics findings, scaled by how confident I am in that sign.

| metabolite | weight | rationale |
|---|---|---|
| 5'-Methylthioadenosine | +0.5 | polyamine/MTAP pathway by-product; tumours release it, so it is raised in cancer serum |
| Niacinamide | -0.5 | NAD+ precursor that tumours use up; lower in cancer |
| 12-HETE | +0.4 | 12-LOX eicosanoid that promotes tumours and inflammation |
| Hypoxanthine | +0.4 | purine turnover and hypoxia signal |
| Azelaic acid | -0.4 | dicarboxylic acid that studies report lower in cancer patients |
| Sphingosine | +0.3 | sphingolipid remodelling in gastric cancer |
| Phenylacetylglutamine | +0.3 | gut-microbe co-metabolite; rises with dysbiosis and age |
| Traumatic acid | -0.3 | diet- and plant-derived oxylipin |
| 9,12,13-TODEA | -0.2 | oxylipin made from linoleate (weak prior) |
| Taurine | +0.2 | taurine metabolism is up in gastric cancer (weak prior) |
| Monoethylhexyl phthalic acid | +0.2 | from outside the body; weak prior tied to hospital exposure |
| Glycyl-Phenylalanine | +0.2 | dipeptide from protein breakdown (weak prior) |

**Why it should rank reasonably well.** The depositors picked these 12 metabolites because they
separate the groups, so each one probably carries signal. A linear model with no intercept, small
weights and no interactions holds up well on an external cohort: it has no fitted parameters to
overfit, and only the ranking affects AUROC.

**Caveats.** There was no feedback before the hidden test. My sign choices come from general
cancer-metabolism knowledge, not from this study's own reported fold changes. If a sign is wrong,
that weight adds noise or works against the score. Also, the negative class includes advanced
gastric cancer, which partly cancels markers that are simply "cancer vs healthy". AUROC could
therefore be only modestly above 0.5, and could fall below it if the main signs are wrong. Because
the bias is zero, the 0 threshold may not be calibrated, so accuracy, sensitivity and specificity
at that cut-off are less meaningful than AUROC.
