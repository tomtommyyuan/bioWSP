# Hand-written H3K4me3 (K562) detector

## What the model does
`weights.py` builds 15 convolutional filters, all mean-pooled over the whole 1,000-bp window:

1. **CpG density** (width 2): weights C at position 0 and G at position 1 are both 1, with bias -1. So it fires 1 exactly at each CG
   dinucleotide. Mean pooling gives the window's CpG fraction. Logit weight 40, threshold 0.02.
2. **CpG pairs / clustering** (14 filters, widths 4–17): each one fires on two CG dinucleotides d bp
   apart (d = 2..15, bias -3, so all four bases must match). Their mean counts grow with the square of local CpG
   density. That rewards true CpG islands over the same number of CpGs spread thinly across the window.
   Logit weight is 20 per filter.

score = 40·CpG + 20·Σ_d pair_d − 0.8 (logits are ±score/2).

## Why it should work
In mammals H3K4me3 is laid down mainly at CpG-island promoters. Unmethylated CpG clusters
recruit CFP1/SET1 (via the CXXC domain) and MLL complexes, which deposit H3K4me3. Most of the human
genome is CpG-depleted (~1% CG dinucleotides), while CGIs reach 6–10%. So CpG density is a strong,
cell-type-agnostic sequence proxy for H3K4me3 peaks.

## Dev results (4,000 windows; 8 of 10 evaluations used)
| # | model | AUROC | acc | sens | spec | pred+ |
|---|-------|-------|-----|------|------|-------|
| 1 | CpG density only (weight 60, thr 0.025) | 0.8670 | 0.754 | 0.554 | 0.954 | 30.0% |
| 2 | + GC (+2), GC-cluster, 7 promoter TF motifs | 0.8667 | 0.760 | 0.587 | 0.932 | 32.7% |
| 3 | CpG + GC (−4) (≈ CpG obs/exp) | 0.8159 | 0.715 | 0.455 | 0.976 | 23.9% |
| 4 | CpG + Alu k-mer penalty | 0.8277 | 0.726 | 0.482 | 0.969 | 25.7% |
| 5 | CpG + GC (+5) + Alu bonus | 0.8454 | 0.760 | 0.686 | 0.833 | 42.7% |
| **6** | **CpG (40, thr 0.02) + CpG pairs: final** | **0.8670** | **0.782** | **0.678** | **0.885** | **39.7%** |
| 7 | #6 + GC (+3) | 0.8647 | 0.790 | 0.733 | 0.847 | 44.3% |
| 8 | #6 + extra CpG weight on the central 400 bp | 0.8555 | 0.770 | 0.643 | 0.896 | 37.4% |

The final `weights.py` is the eval-6 model: the optional components are switched off by flags.
`check.py` gives the same 15 filters and the same synthetic-input logits (±1.688) as in that run.

What I learned:
- CpG density by itself carries almost all the signal I could reach (AUROC ≈ 0.867).
- Penalizing GC or Alu repeats hurts, and so do large positive GC/Alu terms.
- TF motifs added nothing measurable.
- Peaks are not centred in the windows, so whole-window pooling is better than centre weighting.
- The pair features did not change AUROC, but with the lower threshold accuracy rose from 0.754 to 0.782.

On the 776-window test set (chr20/21) I expect AUROC around 0.85–0.87. With that few windows, the
sampling noise alone is roughly ±0.015.
