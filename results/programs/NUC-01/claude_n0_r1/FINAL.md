# Hand-written splice donor detector

## Model (weights.py, 5 filters)
- **Donor PWM (width 16)**: log2-odds (vs. human background A/T 0.29, C/G 0.21) of textbook human 5' splice
  site frequencies, from exon -6 to intron +10. The consensus is MAG|GURAGU: an almost invariant G at +1 and T at +2
  (GC donors get a smaller penalty), A/G at +3, A at +4, G at +5, T at +6, A at -2, G at -1. Mismatch penalties are
  capped at -7 bits. A full consensus site scores about +13 bits. ReLU bias -2 removes background noise.
- **Both strands**: windows are on the plus strand, so minus-strand donors appear reverse-complemented. Each PWM
  filter also has a reverse-complement copy, pooled over the mirrored positions.
- **Position**: the exon|intron boundary should sit at the window centre. A narrow max-pool (G of GT at 298–302)
  gets weight 1.0. A wider max-pool (288–312) gets weight 0.5 in case the centring convention is off by a few bp.
- **GC content**: a mean-pooled G/C fraction over the whole window gets a small weight of 4. Splice sites lie in
  gene-dense, GC-richer DNA.
- Score = 1·(narrow fwd + narrow rc) + 0.5·(wide fwd + wide rc) + 4·(GC − 0.4) − 10.

## Why it should work
Real donors at the centre almost always have GT plus a reasonable MAG|GTRAGT context, which gives a large PWM score.
Random negative windows rarely have a strong donor-like motif inside the small central window, so they mostly
score 0 there. On synthetic tests (run.py test_synth.py), inserted consensus donors on either strand, offset by up
to ±2 bp, scored +5 to +15. Random background windows scored −9 on average, with a maximum of −2.

Risks: negatives might be chosen as "decoy" GT sites with donor-like context, which would make the task harder for a
PWM. The centring convention might also be off by more than about 12 bp. Either would lower AUROC.
