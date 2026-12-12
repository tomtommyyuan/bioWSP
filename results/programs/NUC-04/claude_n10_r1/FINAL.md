# Hand-written TATA-box promoter detector

## What the model does (10 filters, all weights set by hand in `weights.py`)
The window geometry is known: the TSS is at index 49 for plus-strand promoters, and at index 10
(reverse-complemented) for minus-strand promoters. The model checks for core-promoter elements at
exactly those positions.

1. **TATA box, plus strand** (main signal, weight 1.0). An 8-bp PWM for the consensus TATAWAWR, scored like log-odds
   (TATA core ±1.6 per base, flanks weaker). It fires when a match is within 5.5 units of the best possible score
   (best = 9.9) and is max-pooled only over motif starts at 26–33 bp upstream of the TSS (indices 16–23). The
   canonical TATA box sits at about −30.
2. **TATA box, minus strand** (weight 1.0). The same PWM reverse-complemented, max-pooled over forward indices 29–36,
   which is the same −33..−26 spacing measured from the TSS at index 10.
3. **Initiator (YYANWYY)** at the TSS on each strand (weight 0.4 each), max-pooled within ±3 bp of the expected position.
4. **Background TATA-like density** (weight −3 per strand). This is the mean of the TATA filter over the whole window.
   It penalises AT-rich genomic windows (for example L1 repeats) where TATA-like words show up by chance.
5. **GC content over indices 0–119** (weight 3). This region is the core promoter or proximal region in either
   orientation, and promoters are GC-richer than bulk genome.
6. **CpG dinucleotide frequency** over the whole window (weight 25).
7. **Sp1 GC box (GGGCGG)** on either strand, max-pooled (weight 0.3 each).

score = Σ coef·feature − 3.3. The intercept only changes accuracy and the share called positive, not AUROC.

## Why I expect it to work
Every positive has an annotated TATA box at a fixed distance from a TSS whose position in the window is known.
A strong TATA match in that ~8-bp slot is rare in random genomic DNA, so position-restricted TATA matching gives
most of the separation. The other features (Inr, GC/CpG, GC boxes, and the AT-richness penalty) add smaller,
general promoter-versus-background signals.

## Dev results (9 of 10 evaluations used)
| # | change | AUROC | acc | sens | spec |
|---|--------|-------|-----|------|------|
| 1 | initial: TATA threshold 4, TATA start −36..−19 | 0.9007 | 0.815 | 0.916 | 0.714 |
| 2 | looser TATA threshold 6 (penalty −2) | 0.8801 | 0.727 | 0.984 | 0.470 |
| 3 | stricter threshold 3 | 0.8718 | 0.788 | 0.804 | 0.772 |
| 4 | threshold 4 + soft graded TATA term | 0.8935 | 0.780 | 0.966 | 0.594 |
| 5 | narrower TATA window −35..−24 | 0.9214 | 0.830 | 0.916 | 0.744 |
| 6 | narrower window −33..−26 | 0.9321 | 0.847 | 0.910 | 0.784 |
| 7 | + threshold 5 | 0.9481 | 0.841 | 0.972 | 0.710 |
| 8 | + threshold 5.5, intercept −3.0 | **0.9486** | 0.869 | 0.960 | 0.778 |
| 9 | GC over the whole window (weight 4) | 0.9465 | 0.872 | 0.934 | 0.810 |

The final `weights.py` is model 8 with the intercept moved from −3.0 to −3.3 to bring the share called positive
closer to 50%. Its dev AUROC is therefore 0.9486. Accuracy, sensitivity and specificity at score > 0 will differ
slightly from row 8, and I did not re-score this exact file. These settings were chosen by looking at dev scores,
so the test AUROC may come out a little lower than the dev figure.
