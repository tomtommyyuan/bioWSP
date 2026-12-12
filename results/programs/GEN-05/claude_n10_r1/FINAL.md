# Hand-set model: does a European tag pair stay in LD (r^2 >= 0.8) in Africans?

No training or fitting. Every weight is a constant I chose or a value worked out from a formula,
using piecewise-linear interpolation through fixed knots. `weights.py` builds a ReLU network with
one hidden layer of H = 36 units. The score goes into `logits[1]`; `logits[0]` is always 0.

## What the model scores

1. **The African frequency bound. This is the main term.** If two variants have African minor-allele
   frequencies p < q, the r^2 between them can be at most p(1-q)/(q(1-p)). Equivalently,
   log r2max = logit(p) - logit(q), which is about -|q-p| / (m(1-m)). An African MAF mismatch of
   only a few percent rules out r^2 >= 0.8, and the effect is stronger for rarer variants. Because
   comparing MAFs ignores which allele is counted, the bound works whichever way the alleles are
   coded. The model scores `-2*log(|d| + 0.005) - 4*d_std + log m_a(1-m_a) + log m_b(1-m_b)`, where
   d is the MAF difference.
   - The log-ratio part is additive in d and in each MAF. That lets each piece be a 1-D
     piecewise-linear function built from ReLU hinges: 22 units for |d| and 14 for the two MAF terms.
   - To get raw frequencies back from the standardized inputs, I assumed African MAF has mean about
     0.275 and SD about 0.13, i.e. common variants between 0.05 and 0.5. This fits the percentile
     table in TASK.md.
2. **European r^2:** weight +1.6 per SD. Stronger LD at the source gives a margin before falling
   below 0.8.
3. **Distance:** weight -0.6 per SD of log distance. African LD blocks are shorter, so distant
   pairs are more likely to have recombined.
4. **Source-side D′ proxy:** +3 × |European MAF difference|. At a fixed European r^2, a larger
   frequency mismatch means the r^2 is limited by frequencies (D′ close to 1, no recombinant
   haplotypes) rather than by recombination. That suggests an intact haplotype.
5. **Transitions:** -0.05 each, a tiny allowance for CpG recurrence. The frequency-shift weights
   ended at 0.
6. **Bias +10:** a constant offset. It doesn't change the ranking, only where the 0/1 cut falls,
   so about 30% of dev pairs are predicted retained.

## Dev results (all 10 allowed evaluations)

| # | change | AUPRC | AUROC |
|---|---|---|---|
| 1 | linear: r2 +1, dist -1, abs. MAF difference -4 | 0.7572 | 0.8897 |
| 2 | MAF difference weight -7, African MAF +0.6 | 0.7806 | 0.9090 |
| 3 | dist -1.6 | 0.7594 | 0.8981 |
| 4 | dist -0.6 | 0.7876 | 0.9137 |
| 5 | log frequency-bound term (log d − log m(1−m)) | 0.8712 | 0.9531 |
| 6 | bound term weight 3 instead of 2 | 0.8659 | 0.9540 |
| 7 | weight 2 again, + source D′ proxy | 0.8714 | 0.9550 |
| 8 | European r^2 weight 1.6 | 0.8744 | 0.9524 |
| 9 | frequency-shift weights -0.5 | 0.8570 | 0.9428 |
| 10 | frequency-shift weights 0, + bias (**final**) | **0.8807** | **0.9551** |

Dev prevalence is 0.29. The large gain came from encoding the r^2 bound from population genetics,
not from adjusting weights. The other weights were set with fewer than ten dev checks. That is
mild selection on dev, so the hidden-test score may come in a little lower.

`probe.py` is a helper of mine. It runs the built network on constructed inputs to check that the
hinge units reproduce the intended function. It is not part of the model.
