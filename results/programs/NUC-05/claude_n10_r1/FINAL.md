# Hand-written TATA-less promoter detector

## What the model does
A one-layer CNN with 33 hand-set filters. The score is a weighted sum of what the filters measure (V[0] = 0, so the
score is just V[1] @ p + b). No weights were trained or fitted.

**Composition (the main signal).** Most human promoters without a TATA box are CpG-island promoters.
- CpG frequency: a width-2 filter that fires only on "CG", mean-pooled. One copy covers the whole window
  (weight 40) and one covers positions 0-120, where the TSS and core promoter fall on either strand (weight 20).
- GC fraction: mean over the whole window (weight 6) and over positions 0-110 (weight 3).
- GC-rich stretches: a 32-bp filter that fires when the stretch has more than 20 G/C, mean-pooled (weight 1.5).
- TpG and CpA frequency (weight -3 each). These dinucleotides build up where methylated CpGs have decayed, which
  happens outside CpG islands.

**Promoter motifs (both strands, max-pooled, 1 mismatch allowed, weights 0.2-0.6).**
- Sp1 GC box GGGGCGGGG.
- NRF1 GCGCATGCGC.
- ETS/GABPA CCGGAAGT.
- NF-Y CCAAT box.
- CREB TGACGTCA.
- YY1 AAGATGGCGGC.
- E-box CACGTG.
- The M8 element TCTCGCGAGA.
- ZNF143 SBS and the THAP11/ZNF143 ACTACA motif.

GGGCGG/CCGCCC sites are also counted with mean pooling, so several GC boxes add up.

**Position-specific Initiator (weight 0.3).**
- On the plus strand the TSS sits at window position 49, so YYANWYY is searched at starts 44-51.
- On the minus strand the TSS sits at position 10 and the motif reads reverse-complemented, so RRWNTRR is searched
  at starts 3-9.

**Negative evidence (weight -0.8 each).** Alu repeats are GC- and CpG-rich but are not promoters. Three Alu
consensus fragments are scored against, on both strands: TGTAATCCCAGCA, GGAGGCTGAGG and GCCTGTAATCC.

The offset b = -5.3 sits roughly halfway between the expected scores of typical genomic DNA (about 41% GC, about
1% CpG) and CpG-island DNA (about 60% GC, about 6-8% CpG).

## Why I expect it to work
CpG islands mark most TATA-less promoters, and plain genomic negatives are mostly CpG-depleted and AT-rich, so
composition alone should give AUROC around 0.9. The motifs and Alu penalties add small gains. The hardest positives
are CpG-poor promoters, and they make up most of the false negatives.

## Dev results (4,000 windows; 7 of 10 evaluations used)
| version | AUROC | acc | sens | spec |
|---|---|---|---|---|
| 1. composition + motifs | 0.9085 | 0.827 | 0.686 | 0.968 |
| 2. + Alu penalty, TSS Inr, lower offset | 0.9196 | 0.844 | 0.732 | 0.955 |
| 3. + core GC, M8/ZNF143 motifs | 0.9234 | 0.854 | 0.792 | 0.916 |
| 4. + simple-repeat/poly-A penalty (reverted) | 0.9211 | 0.854 | 0.788 | 0.919 |
| 5. + GC-box counting | 0.9235 | 0.854 | 0.793 | 0.915 |
| 6. CpG weights x1.5 (reverted) | 0.9196 | 0.847 | 0.748 | 0.946 |
| **7. GC weights x1.5 (final)** | **0.9241** | 0.859 | 0.811 | 0.906 |

The final model, version 7, predicts 45.2% of dev windows as positive. I stopped tuning once the changes were
moving AUROC by less than 0.003, so that I would not overfit the dev set.
