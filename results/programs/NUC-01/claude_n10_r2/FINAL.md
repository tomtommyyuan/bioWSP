# Hand-written splice donor detector

## What the model does
`weights.py` builds 4 filters, each 15 bp wide. Every filter uses the same position weight matrix (PWM) for the human
5' splice site, covering exon positions -7..-1 and intron positions +1..+8 (consensus `MAG|GTRAGT`). The values are
log2(p / background), with p taken from published donor frequency tables (Shapiro & Senapathy; Burge). Background is
A/T 0.29 and C/G 0.21. The invariant `GT` at +1/+2 gets nearly fixed probabilities. GC donors (about 1%) get a small
probability, so they are penalised but still allowed.

- **Forward-strand filter.** This filter only looks at the single alignment where the intron's +1 base is at window
  index 301.
- **Reverse-complement filter.** This is the same PWM reverse-complemented, for genes on the minus strand. It only
  looks at the alignment where the +1 base is at forward index 299.
- For each strand there are two copies of the filter:
  - **Thresholded copy** (bias +1, weight 1). It outputs about the motif log-odds when a donor-like motif is present,
    and 0 otherwise. Because of the threshold, the strand that has no GT at the site adds almost nothing.
  - **Tie-breaker copy** (bias +40, weight 0.01). It stays positive, so windows that fall below the threshold still
    get a small ranking signal instead of all tying.
- The score is roughly the donor log-odds at the site plus a small tie-breaker term. b sets the decision point at
  about +4 bits.

## Why I expect it to work
Positive windows have a real donor at one exact position, which nearly always has GT plus a consensus-like context.
Negative windows only score high by chance: they would need a GT and a strong motif at exactly that spot, on either
strand. The alignment matters a great deal. Pooling over ±12 bp gave AUROC 0.903. Using the exact index gave 0.994.

## Dev results (7 of 10 evaluations used)
| # | change | AUROC | acc |
|---|---|---|---|
| 1 | PWM fwd+rc, max over ±12 bp around 300, no threshold | 0.9029 | 0.591 |
| 2 | ±2 bp, threshold 3 bits + tie-breaker | 0.9742 | 0.859 |
| 3 | exact position 300 on both strands (wrong offset) | 0.5649 | 0.495 |
| 4 | exact: fwd +1 at 301, rc +1 at 299 | 0.9916 | 0.850 |
| 5 | threshold lowered to -1 bit, b recalibrated | 0.9941 | 0.957 |
| 6 | + mean GC content feature (200–400) | 0.9936 | 0.947 |
| 7 | GC feature removed, tie-breaker weight 0.05 → 0.01 (**final**) | **0.9942** | 0.958 |

Final dev scores: AUROC 0.9942, accuracy 0.958, sensitivity 0.929, specificity 0.987, 47.3% predicted positive.

The dev evaluations were used to choose the motif offset (301 forward, 299 reverse), the threshold and to drop the GC
feature. Every weight value comes from known donor-site statistics; none was fitted.
(`mytest.py` is only a sanity script I ran on synthetic sequences. Its planted motif positions predate the final
offsets.)
