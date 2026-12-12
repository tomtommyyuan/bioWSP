# Final model

**What it is:** a linear model. It uses no hidden layer. The score is `w · x + c`, written as `logits[1] = +score/2` and `logits[0] = -score/2`. I picked every weight by hand from what the literature says about gastric cancer. Nothing was fitted.

| metabolite | weight | rationale |
|---|---|---|
| Hypoxanthine | +0.45 | Purine turnover and hypoxia go up in gastric tumours |
| 5'-Methylthioadenosine | +0.40 | Polyamine/methionine salvage by-product, often high in cancer |
| 12-HETE | +0.35 | Pro-inflammatory, pro-tumour eicosanoid from the lipoxygenase pathway |
| Sphingosine | +0.30 | Sphingolipid signalling is disturbed in gastric cancer |
| Phenylacetylglutamine | +0.25 | Gut-microbial co-metabolite; reported high in GI cancers |
| 9,12,13-TODEA | +0.20 | Linoleic-acid oxylipin linked to inflammation |
| Taurine, MEHP, Glycyl-Phe | +0.15 | Weak or uncertain associations, given small positive weights |
| Traumatic acid | -0.10 | Uncertain, given a near-zero weight |
| Azelaic acid | -0.30 | Dicarboxylic acid; its left-skewed distribution suggests it drops in a subgroup |
| Niacinamide | -0.35 | NAD precursor; cancer tends to use it up |

**Threshold:** the intercept is set so that a participant at the training medians quoted in TASK.md scores 0. About half the training set is positive, so 0 sits roughly at the class split. The threshold only changes accuracy, sensitivity and specificity, not AUROC.

**Why it might work, and the caveats:**
- The panel was picked because these metabolites separate early gastric cancer from the other groups. The sign is what matters most, and I tried to get each sign right from biology.
- The weights are small and spread over many features, so a single wrong sign costs only part of the signal. That suits an external cohort, where effects tend to shrink.
- The signs are educated guesses. The negative group includes advanced gastric cancer, and that may share or even exceed some of the "cancer-up" signals. If so, those features would separate the classes poorly.

**Testing:** `python3 check.py` passes. It only checks shapes and runs the model on random synthetic inputs, so the model has not been tested on any real data.
