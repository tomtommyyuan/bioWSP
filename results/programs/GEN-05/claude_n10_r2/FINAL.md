# Final model: does a European tag SNP still tag in African haplotypes?

`weights.py` gives a hand-set model with one hidden layer (H = 8 ReLU units). Nothing was trained. Every weight is a
constant chosen from population-genetics reasoning, and the dev evaluations were used only to compare a few
hand-picked settings. score = logit[ld_retained] - logit[ld_not_retained].

## What it does and why

1. **The African allele frequencies cap r^2 (the main signal).** For two variants whose minor alleles travel
   together, with frequencies p <= q, r^2 <= p(1-q) / (q(1-p)). The African r^2 and the African frequencies come
   from the same haplotypes, so this cap is exact. A pair can reach r^2 >= 0.8 only if its two African MAFs are
   nearly equal (log odds within about 0.22). The hidden layer builds:
   - |maf_target_index - maf_target_tag| from two ReLUs (weight -20 per standardized unit);
   - two "wedge" hinges, relu(|dz| - k*(0.25 + 0.05*(z_i + z_t))) with k = 0.5 (weight -10) and k = 1 (weight
     -24). Their tolerance grows with the mean African MAF, which approximates the odds-ratio form of the cap: the
     same gap in frequency is worse for rarer variants.
   I used MAF rather than alt-allele frequency because it doesn't depend on which alleles are coupled, and the MAF
   difference is never larger than the coupled-allele difference.
2. **African LD decays over shorter distances.** African populations have an older, larger history and more
   recombination, so closer pairs keep their LD: `log1p_distance_bp` has weight -0.8.
3. **Higher European r^2** suggests the alleles sit on one shared haplotype with little recombinant background:
   `source_r2` has weight +0.9.
4. **Small terms:** the alt-allele frequency difference in Africans (-0.5), each variant's frequency shift between
   the populations (-0.15 each), the European MAF difference (-0.3 per unit), and transitions (-0.08 each, for
   recurrent mutation at CpG sites).

## Dev results (AUPRC; the base rate is 0.29)

| # | change | AUPRC | AUROC |
|---|---|---|---|
| 1 | first version (frequency-gap weights -2.5 / -3) | 0.8041 | 0.9121 |
| 2 | frequency-gap weights x2 | 0.8501 | 0.9387 |
| 3 | x2 again | 0.8781 | 0.9528 |
| 4 | x2 again (-20 / -24) | 0.8891 | 0.9576 |
| 5 | MAF-scaled ladder of wedges at lower total strength | 0.8860 | 0.9573 |
| 6 | #4 with alt-allele difference weight -3 | 0.8820 | 0.9492 |
| 7 | #4 with r^2 and distance weights x2 | 0.8832 | 0.9556 |
| 8 | #4 with r^2 and distance weights x0.5, alt-allele weight 0 | 0.8841 | 0.9561 |
| 9 | **#4 plus a tighter wedge (k = 0.5, -10): final** | **0.8900** | **0.9580** |

I used 9 of the 10 dev evaluations. The frequency-match term carries most of the ranking. The side features
mainly break ties among pairs whose frequencies match, and their weights from version #4 did better than either
doubling or halving them. A large weight on the alt-allele difference hurt, probably because some pairs are
coupled alt-to-ref, which makes that feature noisy. The scale of the standardized MAF (mean about 0.275, sd about
0.135) is an assumption I inferred from the percentiles in TASK.md, so the wedge tolerances are approximate.

`equiv_test.py` is a helper I ran with `run.py` to confirm that a refactored `weights.py` reproduced model #4
exactly. It is not part of the model, and since the final model adds the k = 0.5 wedge, it would now show a
difference.
