# Hand-written promoter detector

`weights.py` builds a 28-filter, one-layer CNN. No weight was trained or fitted. Each filter is a relu
feature, and V gives it a hand-chosen weight in rough log-odds units (score = logits[1], logits[0] = 0).
The window runs from about -50 to +250 around the TSS.

## Features (contribution to the score)
1. **CpG density (main signal).** A 2-bp filter fires exactly at each CG step and is mean-pooled.
   The score adds +0.2 per CpG anywhere in the window and another +0.1 per CpG in -50..+100.
   About 60% of human promoters sit in CpG islands (often 25-35 CpGs per 300 bp). Bulk genomic DNA is
   CpG-depleted, at about 3 per 300 bp.
2. **GC content.** +6 × the G+C fraction. Promoters, even CpG-poor ones, are GC-richer than background.
3. **Strand skew.** +5 × (G − C fraction) over +20..+250. Promoter windows are oriented with
   transcription, which causes a G>C excess on the sense strand. The negative windows have no fixed
   orientation.
4. **Core-promoter elements at fixed positions.** TATA box `TATAWAWR` near -30 (+1.5), Initiator
   `BBCABW` at the TSS (+0.6) and DPE near +30 (+0.2). Each fires at full strength for a perfect match,
   less for one mismatch, and is max-pooled only over its expected positions.
5. **Common promoter TF sites, both strands, max-pooled:** Sp1 GC box, ETS (GABPA/ELK), NRF1, CRE,
   NF-Y CCAAT, YY1 and the ZBED1 palindrome (+0.4 to +0.6 each). GGGCGG/CCGCCC occurrences are also
   counted (+0.15 each).
6. **Alu penalty.** Alus are the most common GC/CpG-rich non-promoter sequence. Three conserved
   32-bp Alu segments, each on both strands, fire at ≥75% identity, and each match counts up to −3.
7. **Bias.** b = −4.3, which puts typical background (≈ GC 0.40, 3 CpGs) below 0 and CpG-island
   promoters well above it.

## Why I expect it to work
CpG density alone is known to separate promoters from random genomic windows well. GC content, the
oriented G/C skew and the positional TATA/Inr/TF motifs add signal for CpG-poor promoters. The Alu
penalty removes the main source of CpG-rich false positives.

## What I tested
`python3 check.py` passes. With `probe.py` (`python3 run.py probe.py`), I scored hand-made synthetic
sequences; nothing was fitted to them. Mean scores:
- CpG-depleted background at GC 0.38, 0.45 and 0.52: −1.4, −0.7 and 0.0
- CpG-poor GC 0.48 with a TATA box: +0.9
- CpG-island-like sequence: +8.1
- the Alu consensus: about −1.6 (forward) and −1.9 (reverse complement)

## Limits
- CpG-poor, TATA-less promoters will be hard to tell from GC-rich background.
- The decision threshold (score > 0), and with it the accuracy, sensitivity and specificity, is a
  guess. AUROC does not depend on it.
- None of this has been checked on real sequences.
