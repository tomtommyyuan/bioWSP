# Hand-written TATA-promoter detector

## What the model does (8 filters, all weights set by hand)
Score = sum of the features below, each times a hand-set weight, minus a fixed offset.

1. **TATA box, plus strand** (width 10: TATAWAWR with mild G/C flanks; each weight is the log-odds of the base against
   the human genome's base composition, floored at -2.5; bias -2; max-pooled). The search covers only the starts where
   the core T falls at -37..-23 from the TSS (TSS = position 49), i.e. window positions 11–25. Weight 1.
2. **TATA box, minus strand**: the same matrix, reverse-complemented, over the matching positions for a TSS at
   position 10 (starts 25–39, so a box at -31 sits at about positions 33–42). Weight 1.
3. **Initiator** (YYANWYY), plus and minus strand, ±4 bp around the TSS (A+1 at 49, or a T at 10 on the forward
   strand). It is a weak motif, so it gets a high threshold (bias -2.5) and weight 0.5.
4. **BREu** (SSRCGCC) just upstream of the TATA box, on both strands. Threshold -2.5, weight 0.3.
5. **GC fraction** of the whole window (mean pool). Weight 20 per unit of fraction.
6. **CpG density** (mean pool of a CG detector). Weight 60.
7. **Offset** b = -(20·0.45 + 60·0.018 + 1.5). With this offset, a typical genomic window (41% GC, about 1% CpG, no
   TATA box at the right spot) scores around -3. A TATA promoter scores positive.

## Why I expect it to work
- Every positive was chosen because EPD's motif scan found a TATA box. Because of how the windows are cut, that box
  should sit at a fixed spot: around positions 18–25 on the plus strand, or as the reverse complement around 34–41 on
  the minus strand. A negative window would need a strong TATAWAWR match by chance inside about 15 specific positions.
  Even AT-rich genomic DNA rarely has one, and runs of A or T are penalised at the core T/A positions. So the two
  position-locked TATA filters should carry most of the signal.
- Promoter-proximal DNA has more GC and much more CpG than the genome average. These two features help with positives
  whose TATA match is weak, and they push down AT-rich negatives. Their weights are kept modest because GC varies a
  lot across the genome (isochores, Alu repeats).
- Initiator and BREu add small, mostly position-locked bonuses.

## Testing and limits
- `python3 check.py` passes.
- My own synthetic test (`sanity.py`) gave AUC 0.975. The TATA filters fire only at the expected position on each
  strand, not elsewhere, and not on a run of A.
- That test is not evidence about real data: its random sequences have far more CpG than real DNA, and I invented the
  GC levels for each class.
- All weights and the offset are prior guesses with no tuning, so accuracy at threshold 0 is less reliable than the
  ranking (AUROC).
