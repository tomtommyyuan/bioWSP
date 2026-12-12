# Hand-written splice acceptor detector

## What the model does
Four filters, all set by hand from what is known about human 3' splice sites. Nothing was trained.

1. **Plus-strand acceptor matrix** (width 29, from intron position -26 to exon position +3). Each weight is
   log(f / background) in nats. The f values are approximate human acceptor base frequencies:
   - a polypyrimidine tract that gets richer in C/T (and poorer in G) as it nears the site;
   - position -4 close to random, and -3 mostly C, otherwise T;
   - the AG at -2/-1, which is almost always present (a wrong base costs about -5 to -6 nats);
   - a G bias at +1.

   The filter is max-pooled over placements that put the AG's G within ±15 bp of the window center (position 300).
   This allows for some doubt about exactly where the site sits in the window.
2. **Minus-strand acceptor matrix**: the reverse complement of filter 1 (exon | CT followed by purines). It is
   max-pooled over the mirrored positions, because minus-strand genes appear reverse-complemented in the windows.
3. **Upstream pyrimidine fraction** (mean pool, -45..-24 from the center, plus strand). This covers the branch-point
   region and long pyrimidine tracts.
4. **Mirrored purine fraction**: the same feature for the minus strand.

Score = the matrix match from both strands (in nats, floored at 0 by the ReLU) + 6 × the pyrimidine/purine
fractions − a threshold. The threshold is 7 nats plus the expected value of the fraction terms, so a typical real
acceptor (about 9–12 nats) comes out positive and most background windows come out negative.

## Why it should work
Positive windows have a real acceptor at the center: an AG with a C/T just before it and a pyrimidine-rich stretch
upstream. Negative windows rarely have a strong match close to the center, on either strand. Real sites vary, but a
log-odds matrix with max pooling over a narrow position range is the standard way to score splice sites (as in
MaxEnt and other PWM scorers).

## Testing
- `check.py` passes.
- On synthetic data only (random background windows vs windows with a site drawn from the same frequency table I
  used to build the filters, on either strand), the AUROC was 0.97. That test is optimistic because it uses my own
  table. I expect real negatives to score higher than random sequence, since intronic DNA is T-rich and contains
  decoy AGs. So I expect a lower but still clearly useful AUROC on the real test set, and a higher share of
  predicted positives than the synthetic run suggests.
