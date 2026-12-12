# Hand-written non-TATA promoter detector

## What the model does (17 filters, score = logit[promoter]; logit[no_promoter] = 0)
1. **CpG density (main signal).** A width-2 filter that fires exactly at `CG` (output 1, else 0), mean-pooled
   over the whole window (weight 30), plus a second copy mean-pooled over positions 0–120 (weight 15).
   That region contains the TSS on both strands (position 49 for plus-strand promoters, 10 for minus-strand ones),
   where CpG density peaks.
2. **G+C content.** A width-1 filter on C/G, mean-pooled (weight 4).
3. **Core-promoter / proximal TF motifs**, max-pooled over positions 0–170 (near the TSS), both orientations,
   weights 0.3–0.6: Sp1 GC box `GGGGCGGGG` (1 mismatch tolerated), NRF1 `GCGCATGCGC` (1 mismatch), ETS/GABPA
   `CCGGAAGT`, CRE `TGACGTCA` (1 mismatch), NF-Y CCAAT box `RRCCAATSR`, YY1 `AAGATGGCG`, E2F-like `TTCCCGCC`.
4. **Background evidence.** Runs of 12 A or 12 T (Alu/L1 poly-A tails, AT-rich intergenic DNA), weight −0.4 each.
5. Bias −3.3. This puts the decision threshold between typical genomic background (score ≈ −1) and CpG-island
   promoters (score ≈ +3). Non-CpG-island promoters fall near zero.

## Why I expect it to work
- Most human promoters without a TATA box sit in CpG islands. In bulk genomic DNA, CpG is depleted to about 1% of
  dinucleotides and G+C is about 41%. In CpG-island promoters, CpG is about 6–10% and G+C about 60–65%. A 300-bp
  window that starts at, or just upstream of, the TSS is almost entirely island sequence for these promoters, so
  CpG frequency on its own should separate the classes well. GC content adds a little more.
- The motifs are the main activators of TATA-less promoters (Sp1, NRF1, ETS, CREB, NF-Y, YY1, E2F). They give
  small extra evidence, which mainly helps the minority of promoters that are not CpG islands.
- Negatives are random non-promoter genomic windows, which are CpG-depleted, AT-richer and often hold repeat
  poly-A tracts.
- I tested the model only on synthetic sequences (`mytest.py`, run with `run.py`). Background-like sequences
  (GC 41%, CpG depleted) scored −1.4 ± 0.3; CpG-island-like sequences scored 3.1 ± 0.8. No weights were fitted;
  every value is a hand-set prior.
