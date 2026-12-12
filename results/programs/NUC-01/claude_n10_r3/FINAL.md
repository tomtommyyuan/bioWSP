# Hand-written splice donor detector

## What the model does
`weights.py` builds a 9-filter, one-layer convolutional model. No weight was trained.

1. **Donor motif PWM (width 11, positions -4..+7 around the exon|intron boundary).** Position frequencies come
   from the textbook human 5' splice-site consensus `MAG|GTRAGT` (Shapiro & Senapathy; Burge et al.). +1 G and
   +2 T are near-invariant (GC introns are allowed at about 1%). They are turned into log2-odds against human base
   composition (A/T 0.29, C/G 0.21), with a 0.003 floor. A non-GT site loses about 13 bits, so a missing GT acts
   as a gate.
2. **Both strands.** Windows are on the plus strand, so donors of minus-strand genes appear reverse-complemented.
   The reverse-complement filter is the PWM with rows reversed and columns complemented.
3. **Exact position.** Each filter is max-pooled over one position:
   - Forward-strand donors have the intron's +1 G at index 301.
   - Reverse-strand donors have its complement C at index 299.
   
   This is the same rule for both strands: the window is centered on the last exon base, at index 300.
4. **Strand combination.** For each strand, four copies of the PWM with different biases make a convex,
   increasing hinge function of the PWM score s: `0.05·relu(s+20) + relu(s+2) + relu(s-3) + 2·relu(s-7)`. A
   strand with no GT/AC at the site scores below -2 and adds almost nothing. Summing the two strands therefore
   acts like max(forward, reverse), so noise from the wrong strand stays out.
5. **GC context.** The model adds 10 × (window GC fraction − 0.41) from a width-1 mean-pooled filter. This
   strand-symmetric term uses the fact that windows around exons are GC-richer. Its effect was small.
6. **Threshold.** The bias puts the decision at s ≈ 0 on the best strand, which is posterior odds 1 under the
   PWM-vs-background model.

## Why it should work
A donor site is defined almost entirely by its 9-bp core motif at a known place in the window. Negative windows
behave like background sequence. Only the roughly 12% that happen to have a GT/AC at the exact site can score
high at all, and most of those still fail on the rest of the motif. Nothing in the model depends on the
chromosome, so it should carry over to chromosomes 20/21.

## Dev results (4,000 windows; 7 of 10 evaluations used)
| # | change | AUROC | acc | sens | spec |
|---|--------|-------|-----|------|------|
| 1 | PWM, both strands, max over ±6 bp of 300, linear sum | 0.9280 | 0.849 | 0.928 | 0.769 |
| 2 | ±2 bp | 0.9614 | 0.860 | 0.763 | 0.957 |
| 3 | exact G/C at 300 (wrong offset) | 0.5766 | 0.496 | 0.000 | 0.998 |
| 4 | exact: forward G at 301, reverse C at 299 | 0.9829 | 0.683 | 0.374 | 0.995 |
| 5 | gated hinge combination of strands, threshold s=0 | 0.9947 | 0.9645 | 0.991 | 0.938 |
| 6 | + window GC-content term (**final**, sha 89548b569053) | **0.9952** | 0.9637 | 0.993 | 0.934 |
| 7 | + exon-side GC context inside the motif filter (reverted) | 0.9944 | 0.9637 | 0.993 | 0.935 |

The final `weights.py` is byte-identical to evaluation 6: dev AUROC 0.9952, accuracy 0.964, 53.2% predicted
positive.

Note: evaluations 2–4 used the dev set to choose the exact center offset (2 bp). That is a single structural
choice, made from a small set of plausible coordinate conventions, and should transfer to the test set. The
weights themselves come from literature knowledge.
