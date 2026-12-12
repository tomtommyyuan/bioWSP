# Hand-written splice donor detector

## What the model does
- **Donor PWM (13 bp, exon −5 … intron +8).** Base frequencies of the human 5' splice site, consensus
  `MAG|GTRAGT`, taken from the textbook numbers (Shapiro & Senapathy, Burge): −3 C/A, −2 A (0.60), −1 G (0.79),
  +1 G and +2 T (≈0.99; GC donors allowed with a penalty), +3 A/G, +4 A (0.70), +5 G (0.79), +6 T (0.50), plus
  weak flanks. Each base is scored as a log-odds in nats against the human background base mix (A/T 0.295, C/G 0.205),
  with the lowest value capped at −5.
- **Both strands.** Windows are on the plus strand, so a donor from a minus-strand gene shows up
  reverse-complemented (`ACYTMC|CTK`). The model scans with the PWM and with its reverse complement.
- **Position.** Positive windows put the exon–intron boundary at the centre, so max-pooling only covers
  start positions that place the first intron base (or its reverse-complement partner) within 300 ± 6. A second,
  weaker copy (weight 0.35) pools over 300 ± 30 in case the boundary convention is off by a few bp.
- **Combining evidence.** For each strand and band, the best match goes through 5 ReLUs with knots at
  t0 + {−4, −2, 0, 2, 4} and slope steps that follow the sigmoid. Together they approximate softplus(LLR − t0).
  Adding the two strands therefore approximates log(1 + e^(LLR_fwd−t0) + e^(LLR_rev−t0)), the Bayesian log
  posterior odds that a donor sits near the centre. The prior t0 = log(number of candidate positions × 2 strands).
  That makes 20 filters.
- **G+C content** (1 filter, mean over the whole window, small weight): positive windows contain an exon and lie
  in gene-dense DNA, which tends to be GC-richer than average.
- **Bias:** score > 0 when the posterior odds go above 1 (−log 2), with G+C centred at 0.42.

## Why I expect it to work
The donor motif is the strongest local signal for this task. A real donor has the obligatory GT plus several
conserved positions, so it scores well above random positions. Because the true site sits at a known place (the
centre), only about 13 positions per strand are checked, which keeps false hits from random GT dinucleotides low.

On self-made data (random sequence with motifs drawn from the PWM placed at the centre on either strand;
`sim_test.py`), AUROC is about 0.93 when the boundary is within ±5 bp of the centre and 0.74 at +15 bp. On the
real data I expect a lower AUROC (maybe 0.8–0.9):
- Some real donors are weak.
- Genomic negatives may include sequences that look like donors.
- The exact boundary offset is a guess.

The 0.5 cutoff for accuracy is a prior-based guess and was not calibrated. On random sequence, about 25% of
negatives score above it.
