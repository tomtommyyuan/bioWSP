# H3K4me3 (K562) hand-written detector

## Final model (`weights.py`)
Two filters, both mean-pooled over the whole 1,000-bp window:

1. **CpG counter**: width 2, weights C at position 0 = 1 and G at position 1 = 1, bias -1. It gives 1 at each CpG
   dinucleotide, so its mean is the window's CpG fraction. Coefficient 100.
2. **GC content**: width 1, C = G = 1. Its mean is the window's GC fraction. Coefficient 4.

score = 100·CpG_frac + 4·GC_frac − (100·0.016 + 4·0.45). The score is positive when a window has more than about
1.6% CpG at 45% GC. Genome-wide background is about 1% CpG; CpG islands are about 5–10%.

## Why it should work
H3K4me3 marks active promoters. In human cells most active promoters, including housekeeping promoters active in
K562, are CpG-island promoters. Elsewhere the genome is strongly CpG-depleted because methylated CpGs are lost
through deamination. CpG density is therefore the single strongest sequence-level marker of H3K4me3. GC content
adds a little: GC-rich isochores are gene-dense. CpG carries far more weight than GC (one standard deviation of
the CpG term is about 10× one of the GC term), so the model ranks mainly by CpG and uses GC as a weak tiebreaker.

## Dev results (4,000 windows; 9 of 10 evaluations used)
| # | Model | AUROC |
|---|-------|-------|
| 1 | CpG (100) + GC (4) | **0.8667** |
| 2 | + promoter motifs (Sp1, NRF1, ETS, NFY, CRE, YY1, ZNF143, E-box) + local 24-bp GC peak + Alu penalty | 0.8520 |
| 3 | as 2 without the Alu penalty | 0.8636 |
| 4 | as 3 with GC coefficient 12 | 0.8580 |
| 5 | GC coefficient −6 (an approximation of CpG obs/exp), no GC peak | 0.8314 |
| 6 | GC 6 + GC peak + Alu as *positive* evidence | 0.8519 |
| 7 | CpG + GC + extra weight on central-500-bp CpGs | 0.8623 |
| 8 | CpG + GC + promoter motifs only | 0.8647 |
| 9 | **final** = model 1 with a slightly lower threshold | **0.8667**, accuracy 0.790, sensitivity 0.720, specificity 0.860, predicted positive 43.0% |

## What the dev results show
- The Alu filter (4 mismatches allowed) fires in a large share of windows. As either penalty or bonus it mainly added
  noise, so it was dropped.
- GC belongs in the model with a modest positive weight. A negative weight was clearly worse, and a large positive
  weight was also worse.
- Extra weight on central CpGs hurt, so peaks do not seem to sit at the window centre.
- Promoter motif counts were neutral to slightly harmful. Their signal mostly duplicates the CpG count, and they are
  rare per window. They were left out to keep the model simple.

I expect a test AUROC of about 0.86–0.87. The test set is smaller (776 windows), so expect roughly ±0.02 sampling
noise. The model cannot separate unmarked CpG islands (Polycomb-repressed or methylated in K562) from active ones, and
it misses non-CpG-island H3K4me3 peaks. These cases set its ceiling.
