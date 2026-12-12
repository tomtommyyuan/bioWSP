# Hand-set promoter-enhancer contact model (monocyte PCHi-C, CHiCAGO >= 5)

All weights go on the `detected` logit, and `not_detected` stays at zero. That makes the score a hand-written log-odds:
a linear part plus 4 ReLU units. Nothing was fitted to data.

## What drives the score
1. **Distance (the biggest effect).** The weight is -1.0 per scaled unit, which is about 0.4 log10 units, so the
   score falls roughly as distance^-1 to distance^-2. Contact frequency decays with genomic distance, and nearby
   pairs also get more reads, which gives CHiCAGO more power to call them. Two hinges shape the curve:
   - an extra boost below about 150 kb, where most called promoter-enhancer contacts lie;
   - a milder slope at the far end, because pairs with no reads (mostly long-range ones) were removed from the data.

   The curve is still monotone overall.
2. **How active the enhancer is.** H3K27ac signal gets the most weight (0.45) and H3K4me1 signal gets 0.20. Strongly
   acetylated enhancers are the most likely to be real, active elements that loop to promoters.
3. **How active the promoter is.** An H3K27ac peak on the promoter adds 0.6, and its signal strength adds 0.25.
   H3K4me1 adds a little. Active promoters in monocytes have many more called contacts than poised or inactive
   ones.
4. **Coverage fractions get small weights.** A high fraction can mean a broad mark, but it can also just mean a
   short HindIII fragment, which gets fewer reads and less detection power. The two effects pull in opposite
   directions, so these weights are 0 to 0.1.
5. **Interactions between features.**
   - An active promoter paired with a strong H3K27ac enhancer gets a bonus.
   - A strong enhancer at short range gets a bonus.

## Why I expect it to work
Genomic distance and the activity of both ends are the best-established, cell-type-independent predictors of
significant PCHi-C contacts. Ranking by distance alone should already beat the 4% base rate by a wide margin on
AUPRC, and the chromatin-activity terms should improve the ranking further. Only the ranking is scored, so the
exact bias (-3.2, about the 4% base rate) doesn't matter.
