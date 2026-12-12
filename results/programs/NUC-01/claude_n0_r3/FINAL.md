# Hand-written splice donor detector

## What the model does
`weights.py` builds 5 filters. No weights were trained or fitted.

1. **Donor position weight matrix (9 bp, positions -3..+6, consensus MAG|GTRAGT).** Each entry is
   log2(f / background). The frequencies f are the published human donor nucleotide frequencies
   (Shapiro & Senapathy; Zhang 1998), and the background is a genome with 41% GC. Penalties are capped at -6 bits.
   Because the +1 G and +2 T are nearly invariant, any site without GT drops by about 12 bits. With a bias of +4, the
   relu then sets it to zero. A real donor scores about 7–8 bits plus the bias, and the score rises with how well the
   site matches the consensus.
2. **Reverse-complement copy of the same matrix.** Windows are always read on the plus strand, so donors of
   minus-strand genes show up as `ACTTAC|CTK`.
3. **Two pooling ranges for each strand (4 max-pooled filters):**
   - a wide range, with the +1 G (or its complementary C) at about 288–312, weight 0.5. This copes with an unknown
     centering convention.
   - a narrow range, about 297–303, weight 1.0. This adds a positional prior, so a strong site right at the window
     center counts the most.
4. **GC fraction of positions 150–450** (mean-pooled, weight 4, adding roughly 1.6–2.2 to the score). This breaks
   ties lightly: windows in exons and genes are GC-richer than random genomic sequence.

The score is a weighted sum of these features. The intercept of -16 puts the threshold about halfway between the
typical score of a real donor and the typical score of a background window.

## Why I expect it to work
Donors are defined mainly by the GT dinucleotide and its surrounding 9-bp consensus, which is the strongest local
signal at a splice site. Positive windows have this motif in a fixed place (the center) on one of the two strands.
Most negative windows have no strong donor-like GT within a few bases of the center.

I sanity-checked the model with `run.py sim.py`. It used random sequences with a GC fraction of 36–55%, some of them
with a donor sampled from the frequency matrix planted near the center on either strand. The result was AUROC ≈ 0.96
and accuracy ≈ 0.90. These are synthetic data only, so they are not an estimate of performance on the real test set.

## Risks
- **Decoy GT sites in the negatives.** If the negatives are deliberately centered on GT sites that look like donors,
  the motif alone separates the classes less well. The narrow-window weighting and the matrix grading still help.
- **Centering convention.** If the true boundary is more than about 3 bp from position 300, only the wide filters
  catch the site, and those carry half the weight.
- **Threshold.** The cutoff was chosen by reasoning, not tuned, so accuracy at score > 0 may be off even when the
  AUROC is good.
