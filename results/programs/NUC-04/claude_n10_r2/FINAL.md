# Hand-written TATA-box promoter detector

## What the model does
Six hand-set filters (`weights.py`); score = weighted sum of pooled filter outputs minus a fixed background offset.

| # | Filter | Width | Pool / positions | Weight | Rationale |
|---|--------|-------|------------------|--------|-----------|
| 0 | TATA box PWM (S-TATAWAWR, TBP/Bucher-style log2-odds) | 9 | max, starts 9–27 | 0.6 | Plus-strand promoters: TSS at pos 49, TATA's first T at about −31 → pos ~18 |
| 1 | Reverse complement of the TATA PWM | 9 | max, starts 27–45 | 0.6 | Minus-strand promoters: TSS at pos 10, the TATA box shows up reverse-complemented at about pos 34–42 |
| 2 | Initiator YYANWYY | 7 | max, starts 43–51 | 0.15 | Inr at the plus-strand TSS (A+1 at pos 49) |
| 3 | Reverse-complement Inr | 7 | max, starts 2–10 | 0.15 | Inr at the minus-strand TSS (pos 10) |
| 4 | G+C indicator | 1 | mean, whole window | 6 | Promoter-proximal DNA is GC-richer than the genome (~41%) |
| 5 | CpG dinucleotide | 2 | mean, whole window | 40 | Promoters carry more CpG than CpG-depleted bulk genomic DNA |

Each PWM is log2(p / 0.25) with probabilities from the TBP and Inr consensus written from memory (floor 0.02). For the
TATA filters, the bias makes ReLU output start at 8 bits below the best possible match. That keeps the output graded:
weaker TATA variants still count, and random sequence rarely fires in the narrow position windows. Mean pooling of
the composition filters gives the GC fraction and the CpG frequency. The offset sets the decision threshold near the
expected background level.

## Why it should work
Because the windows are anchored at the EPD promoter region, every positive's TATA box sits at a nearly fixed
position (pos ~18 forward, or pos ~34–42 reverse-complemented). A strong TATA match at exactly those positions is rare
by chance in a random genomic window. GC/CpG content adds a weaker, independent signal that separates promoters from
bulk genome.

## Dev results (1,000 windows; 7 of the 10 dev evaluations used)
| Eval | Change | AUROC |
|------|--------|-------|
| 1 | TATA threshold 6 bits below consensus | 0.8906 |
| 2 | Threshold 8 bits | 0.9156 |
| 3 | Threshold 10 bits | 0.9137 (reverted to 8) |
| 4 | CpG weight 25 → 40 | 0.9158 |
| 5 | Minus-strand TATA window moved to starts 24–42 | 0.9128 (reverted) |
| 6 | GC weight 6 → 10 | 0.9147 (reverted) |
| 7 | **Final** = eval 4 + higher offset (offset affects only the threshold) | **0.9158** |

At the final setting, dev accuracy is 0.813, sensitivity 0.874, specificity 0.752 and 56.1% of windows are predicted
positive. All changes were a handful of hand adjustments to a few knowledge-based constants, so I expect test AUROC
near 0.90–0.92.

`probe.py` is a helper I used to check filter responses on synthetic sequences (no data).
