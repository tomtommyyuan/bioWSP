# Hand-set model: promoter–enhancer contact detection (monocyte PCHi-C, CHiCAGO ≥ 5)

The weights were set by hand from prior knowledge. Nothing was trained or fitted, and nothing has been tested on real data.
`check.py` passes; that only checks the array shapes and runs on synthetic inputs.

## What it does
The score is the log-odds that a pair is `detected` (the `not_detected` logit is held at 0). It adds up:

1. **Genomic distance (largest effect).** The weight is −0.6 per scaled unit, which is about 0.37 log10 units. Two hidden ReLUs change the shape of the distance curve:
   - Below about 150 kb the curve gets steeper. Contact frequency follows a power law, so the closest pairs have the most reads and CHiCAGO has the most power to call them.
   - Above about 700 kb the curve flattens. Pairs with no reads, which are mostly far apart, were removed from the set, so the remaining far pairs form a weak, roughly flat tail.
   - Overall, a pair at 20 kb scores about 2.6 logits higher than a pair at the median distance (about 460 kb).
2. **How active the enhancer is.** H3K27ac signal gets +0.35 and H3K4me1 signal +0.15. Strongly acetylated enhancers are the ones most often seen looping to promoters. The coverage fractions get only small weights (+0.08). Broad coverage can mean a super-enhancer-like domain, but high coverage also tends to mean a short HindIII fragment, which gets fewer reads.
3. **How active the promoter is.** Having an H3K27ac peak on the promoter adds +0.45, and its signal adds +0.15. An H3K4me1 peak adds +0.2. Active promoters take part in more detectable interactions than poised or silent ones.
4. **One interaction term.** A small extra bonus goes to a strongly acetylated enhancer that is also close to the promoter.
5. **Bias of −3.6.** This puts an average pair near the 4% base rate. AUPRC depends only on the ranking, so the bias only matters for accuracy, sensitivity and specificity at the score > 0 cutoff. Very few pairs will pass that cutoff.

## Why I expect it to work
In promoter-capture Hi-C, whether a pair is called depends mostly on read depth, and read depth is set mostly by genomic distance. So distance is the main ranking signal. Enhancer and promoter activity are the next best-documented predictors of contact in this kind of data, so they come next. The weights are modest and mostly linear to keep the model robust when applied to chromosomes it has never seen.

## Limits
- I couldn't measure performance, because there was no data or feedback before the hidden test.
- The steepness of the distance effect and its shape at the very shortest distances are guesses.
- The biggest unseen factor is how efficiently each promoter fragment was captured, and the inputs don't include it. That limits how high the AUPRC can go.
