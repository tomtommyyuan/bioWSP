# Hand-written TATA-promoter detector

There are 6 filters. None of the weights were trained; they come from published promoter motifs and known genome
composition. The score is a sum in log2-odds "bits".

| # | Filter | Window (filter start) | Pool | Weight |
|---|--------|-----------------------|------|--------|
| 1 | TATA box PWM (`S TATAWAWR S`, 12 bp, Bucher/JASPAR TBP-like), plus strand | 8–27 (core at TSS −39…−20, TSS = index 49) | max | 1.0 |
| 2 | Same PWM reverse-complemented, minus strand | 21–40 (core ~ upstream −22…−37 of TSS at index 10) | max | 1.0 |
| 3 | Initiator (BBCA₊₁BW), plus strand, +1 at index 49 ±2 | 45–49 | max | 0.5 |
| 4 | Initiator, reverse complement, +1 at index 10 ±2 | 5–9 | max | 0.5 |
| 5 | CpG dinucleotide indicator | whole window | mean | 299×0.3 (≈0.3 bit per CpG) |
| 6 | G+C indicator | whole window | mean | 8 |

The PWM log-odds are computed against a human background of A/T 0.29 and C/G 0.21. The class-1 logit is the weighted
sum minus 12, and the class-0 logit is 0. The constant 12 only sets the cut-off for accuracy; it does not change
AUROC.

## Why I expect it to work
- **Exact positioning.** Every positive window is anchored to the EPD promoter, so the TSS sits at index 49 (plus
  strand) or index 10 (minus strand, reverse-complemented). The TATA box sits about 30 bp upstream of the TSS, so it
  falls in a known ~20-bp window for each strand. Positives were chosen because EPD's motif annotation found a TATA
  box, so nearly all of them should give a strong PWM match (~8–11 bits) in one of the two windows. A random genomic
  sequence rarely matches that strongly inside such a narrow window.
- **Composition.** Bulk human DNA is CpG-depleted (~1% CpG, ~41% GC). Promoter-proximal DNA, including the first
  exon and intron downstream of the TSS, has more CpG and GC, even at TATA promoters. This helps rank windows that
  have no clear TATA match.
- **Inr** adds a small, position-locked bonus at the TSS.

## Testing
- `check.py` passes.
- Sanity test (`sanity.py`) on sequences I generated myself, which is not real data: uniform random 41%-GC
  backgrounds averaged −1.6 ± 3.8. Windows with a planted TATAAAAG and Inr averaged about +10.5 on either strand.
- These synthetic numbers only confirm that the windows and strand handling are right. They say nothing about
  accuracy on real data.
- The cut-off (bias −12) is a guess. Real negatives have fewer CpGs than my random sequences and real TATA matches
  are weaker than a planted consensus, so the share predicted positive may differ from 50%.

## Expected weak points
- Negatives that happen to contain an AT-rich TATA-like stretch in the window.
- Positives whose TATA box is a weak or off-position match.
- Repeats such as Alu, which are GC- and CpG-rich, can push negatives up.
