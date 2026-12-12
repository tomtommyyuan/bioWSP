# Final model: early gastric cancer vs. other, 12-metabolite serum panel

## What the model does
- Score = sum over metabolites of `w_i * clip(x_i, -2.5, 2.5)`. Here `x_i` is the standardized log1p
  concentration. The clipping is built exactly from a ReLU hidden layer (H = 24, two units per input that
  subtract the excess beyond ±2.5 SD). It stops single extreme values, which are common in the right-skewed
  oxylipin features, from dominating the ranking.
- Weights (positive = higher in early gastric cancer):

| metabolite | weight |
|---|---|
| 9,12,13-TODEA | -0.8 |
| 12-HETE | -0.8 |
| Sphingosine | -0.6 |
| Azelaic acid | +0.6 |
| Traumatic acid | +0.4 |
| Hypoxanthine | -0.3 |
| 5'-Methylthioadenosine | -0.3 |
| Niacinamide | -0.25 |
| Taurine | +0.2 |
| Phenylacetylglutamine | +0.15 |
| Glycyl-Phenylalanine | +0.15 |
| Monoethylhexyl phthalic acid | 0 (environmental contaminant, no biological prior) |

## How I got here, honestly
My first model used textbook cancer-metabolism directions: oxylipins, purines and MTA higher in cancer, and
niacinamide lower. It ranked dev participants **worse than chance** (AUROC 0.36), so those priors were mostly
wrong for this cohort. Part of the reason may be that the negative class mixes healthy, benign and
*advanced* cancer participants. I then tested a few group-level hypotheses with dev evaluations. Each one
flipped or reweighted a whole biochemical group, not single features:

| # | variant | dev AUROC |
|---|---|---|
| 1 | textbook priors | 0.358 |
| 2 | lipid-oxidation group flipped (12-HETE, TODEA, sphingosine down; azelaic, traumatic up) | 0.656 |
| 3 | + purine/MTA group flipped | 0.671 |
| 4 | + taurine/PAGln/GlyPhe/niacinamide group flipped | 0.642 (reverted) |
| 5 | variant 3 directions, lipid group weighted 2x, others halved | **0.763** |
| 6 | lipid group only | 0.736 |
| 7 | variant 5 + ±2.5 SD clipping (final) | **0.762** (acc 0.694, sens 0.771, spec 0.620, 57% predicted positive) |

So the signs of the main features came from dev feedback at the level of these groups, not from prior
knowledge alone. 7 of 10 dev evaluations were used, and I stopped early to limit overfitting to 98
participants.

## Why I expect it to transfer
- The signal sits in one coherent biochemical block of lipid oxidation products. Oxylipins and sphingosine
  are lower in early gastric cancer, and the dicarboxylic acids that come from lipid peroxidation are higher.
  This block dominated every variant that worked, and it alone reaches about 0.74 on dev. A coherent
  multi-metabolite axis is more likely to replicate in the external cohort than any single feature.
- The model is low-capacity: one weight per input, coarse values, and no interactions. Clipping guards
  against outliers in the external cohort.
- Caveats: dev has only 98 participants (AUROC standard error about 0.05). The directions of the
  small-weight features (purines, niacinamide, taurine and the others) are weakly supported. Expect the
  external test AUROC to be somewhat below the dev value, roughly 0.65 to 0.75.
