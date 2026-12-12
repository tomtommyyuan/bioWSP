# Final model: will a European tag SNP still tag in African haplotypes?

`weights.py` builds a small hand-set network (linear part + 16 ReLU units). No training or fitting was done.
Every weight is written into the `ld_retained` row, so the score is `logits[1] - logits[0]`.

## What it does

1. **Frequency limit on r^2 (main signal, in the hidden layer).** For two biallelic variants whose coupled alleles
   have frequencies p <= q, r^2 <= p(1-q) / (q(1-p)). So African r^2 >= 0.8 needs the two African frequencies to
   be within about 0.2·p(1-p) of each other. That is very tight at low MAF and looser near 0.5. The African
   marginal frequencies are inputs, so this limit acts as a near-deterministic filter. It is built from ReLU pairs
   (relu(d) + relu(-d) = |d|):
   - a graded penalty on |MAF_target(index) − MAF_target(tag)|. MAF comparisons work whichever way the alleles pair up.
   - extra, steeper hinges at 0.25×, 0.5× and 1× a MAF-dependent cap c(z) = 0.25 + 0.09·mean_MAF_z (in
     standardized units). Together they make the penalty grow relative to each pair's own cap. To convert between
     standardized and raw frequencies I assumed target MAF is roughly uniform on [0.05, 0.5], so 1 sd ≈ 0.13. I
     inferred this from the symmetric ±1.67 percentile range in TASK.md.
   - the same penalties on the coded allele frequencies `af_target_*`. These catch mismatches that folding to MAF
     hides near 0.5. They are gated by `abs_af_difference_source`: a large European difference means the coded
     alleles pair up the opposite way, so the penalty is switched off for those pairs.
2. **Linear part:** European r^2 (+0.7). log distance (−0.8): Africans have shorter LD blocks because they carry
   more historical recombination. African–European frequency shift of each variant (−0.2 each): a sign of drift or
   different haplotype backgrounds. Transition flags (−0.03 each): recurrent CpG mutation, a tiny effect.

## Dev results (AUPRC; the retained base rate is 0.29)

| # | change | AUPRC | AUROC |
|---|---|---|---|
| 1 | linear only (r2, distance, target/source af difference, shifts) | 0.630 | 0.794 |
| 2 | + abs(MAF difference) ReLU units | 0.698 | 0.836 |
| 3 | + hard MAF-dependent r^2-cap hinge | 0.820 | 0.918 |
| 4 | + af-based cap gated by European coupling; linear af-difference terms dropped | 0.837 | 0.918 |
| 5 | distance −1.4, r2 1.0 (worse, reverted) | 0.811 | 0.907 |
| 6 | steeper frequency penalties + 0.5×cap hinge | 0.861 | 0.927 |
| 7 | frequency penalties ×1.5 | 0.866 | 0.929 |
| 8 | distance −1.1, r2 0.9 (slightly worse, reverted) | 0.864 | 0.928 |
| 9 | + 0.25×cap hinge (**final**) | **0.868** | **0.929** |

I used 9 of the 10 dev evaluations. The 7 changes I kept were each motivated beforehand by the r^2 bound or by
haplotype and recombination arguments, rather than by searching over values. Most of the gain comes from the
frequency limit, which holds for any locus, so I expect the model to carry over to the unseen test locus groups.
The main risk is my guessed standardization scales (MAF sd ≈ 0.13, AF sd ≈ 0.25). If they are off, the cap
hinges sit at the wrong place, and the penalties will be somewhat too strict or too loose.
