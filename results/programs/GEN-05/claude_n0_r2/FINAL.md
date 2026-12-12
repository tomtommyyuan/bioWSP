# Hand-set model: does a European tag pair stay at r^2 >= 0.8 in African haplotypes?

`weights.py` holds a linear term plus 7 ReLU hidden units. I set every weight by hand; nothing was
fitted. The hidden units are written in raw units (allele frequencies, base pairs, r^2). They are
converted to the standardized inputs using my guesses of each feature's training mean and SD. I
worked those guesses out from the percentile table in TASK.md (`RAW_STATS` in `weights.py`).

## Parts of the score (logit of "retained")
1. **A frequency ceiling on African r^2 (hidden units, the main signal).** Two variants with
   MAFs p < q can reach at most r^2 = p(1-q) / (q(1-p)). So r^2 >= 0.8 is impossible once
   |logit p - logit q| > 0.223. Because the African frequencies come from the same haplotypes the
   label is measured on, this ceiling is close to exact. With v ≈ m(1-m), approximated linearly
   as 0.025 + 0.5·m (m is the mean MAF), the units are:
   - `relu(±(p_t - p_i) - c·v)` at c = 0 and c = 0.12: soft penalties. Among pairs that can still
     pass, closer frequencies make it more likely that the same haplotype is shared.
   - The same unit at c = 0.28: a very steep penalty (-800 per unit of frequency), which acts as a
     near-hard gate for pairs that cannot reach 0.8.
   - An oriented version for pairs in coupling in Europe:
     `relu(|af_t,i - af_t,tag| - 2.5·|af_s,i - af_s,tag| - 0.28·v)`. A coupled pair must keep its
     alt-allele frequencies matched in Africa. This catches alleles that straddle 0.5 there
     (e.g. 0.45 vs 0.55, which can reach only r^2 = 0.67), a case the MAF check misses. Pairs in
     repulsion in Europe have a large source difference, which switches this unit off.
2. **Distance** (-0.9 per SD of log distance). African LD blocks are much shorter than European
   ones, so distant tags break down first.
3. **European r^2** (+0.7 per SD). Pairs that are perfect proxies in Europe (r^2 ≈ 1, one shared
   haplotype) are much more likely to stay above 0.8 than pairs only just above 0.8.
4. **Small priors:** large frequency shifts between the populations (-0.1 each) point to a
   different haplotype history. Transitions (-0.03 each) are slightly more likely to be recurrent
   CpG mutations.

## Checks
`python3 check.py` passes (W0 is 2×16, H = 7). I also scored hand-built pairs with
`try_cases.py`:
- Matched frequencies at 1 kb: +2.3. The same pair at 50 kb: -0.2.
- A 0.30 vs 0.36 MAF pair (ceiling 0.76): -8.6.
- A 0.05 vs 0.06 pair (ceiling 0.82, still possible): +1.8. A 0.05 vs 0.07 pair: -3.7.
- A coupling pair with 0.45 vs 0.55 African alt frequencies: -3.8.

These are all as intended. The model has not been tested on any real data.

## Why I expect it to work, and its limits
Ranking depends mostly on the frequency ceiling, which is a mathematical bound rather than a
guess. Only about 28% of pairs are retained, so pushing the pairs that cannot pass to the bottom
should raise precision a lot. Distance and source r^2 then order the pairs that are still possible,
following the known pattern of LD decaying faster in Africa.

The main risk is that my guessed means and SDs are off. That would move the ceiling thresholds
somewhat, but the order of pairs by frequency mismatch would stay the same. A small number of
repulsion pairs with European frequencies near 0.5 could be penalized by mistake.
