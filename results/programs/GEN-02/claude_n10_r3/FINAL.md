# Final model: hand-set log-scale score of detected crossover density (male meiosis, 10 Mb windows)

## What it does
`weights.py` outputs a score meant to track **log** detected-event density. Only the ordering matters for
Spearman, so working on the log scale lets separate effects simply add. The model has 4 ReLU hidden units
plus a linear part.

1. **Distance to the nearest chromosome end (main term).** In human male meiosis, which is what sperm
   sequencing measures, crossovers are concentrated in the subtelomeric 10–20 Mb, and chromosome interiors
   have low rates. The score is a piecewise-linear decline in raw Mb, built from one linear term and ReLU
   hinges at 10, 20 and 30 Mb. Slopes: −0.10/Mb on [0,10], −0.06 on [10,20], −0.04 on [20,30], −0.005
   beyond. In total that is about 2 log units (~7×) between a terminal window and an interior one.
2. **Chromosome length.** Every chromosome gets at least one crossover, so shorter chromosomes have higher
   rates per Mb. The term approximates 0.5·log(50/L + 0.6) with a slope of −0.0035/Mb plus a hinge at
   100 Mb. It is halved because the distance term already explains part of this effect. Among the test
   chromosomes this mainly raises chr20.
3. **Composition**, per training SD: GC fraction +0.4, CpG o/e +0.05, PRDM9 motif density +0.08. Crossovers
   are more common in GC-rich, gene-rich sequence. The best PRDM9 motif score gets weight 0 because it is
   uninformative.
4. **Surveyability.** Non-gap fraction +0.05 and unique-mappability fraction +0.08. Gaps and unmappable
   sequence lower the events detected per *reference* Mb.

The hinges need raw Mb values, so I had to undo the standardization. I estimated the training means and SDs
of distance (35.6 ± 30.1 Mb) and chromosome length (174.8 ± 61.2 Mb). To do that I tiled the 13 training
chromosomes (hg38 lengths) into 10 Mb windows and removed the centromere and short-arm windows I expected
the mask to drop. This gives exactly 169 windows, a median distance of 30 and a maximum of 112.19, which
matches TASK.md (`stats_est.py`). No data was used and nothing was fitted.

## Why I expect it to work on test (chr7, 9, 10, 12, 20)
The male telomere effect is the strongest and most consistent pattern in sperm crossover maps at this
scale. None of the test chromosomes are acrocentric. On acrocentrics, "distance to end" wrongly treats
pericentromeric q-arm windows as near an end. Three of the four dev chromosomes (13, 14, 15) have this
problem, so I expect test to do somewhat better than dev, though I can't check that.

## Dev results (41 windows, chr11/13/14/15), 4 of 10 evaluations used
| version | Spearman | Pearson |
|---|---|---|
| initial (GC +0.3) | 0.654 | 0.753 |
| GC +0.6 | 0.653 | 0.714 |
| sharper telomere decay, GC +0.4 | 0.647 | 0.762 |
| **final** (original decay, GC +0.4) | **0.654** | 0.740 |

R² and MAE are meaningless here because the output is a log-scale score, not events per sperm per Mb
(R² ≈ −4·10⁴, MAE ≈ 1.88). The variants differed very little, so I stopped tuning and kept the version I
can best justify from prior knowledge.
