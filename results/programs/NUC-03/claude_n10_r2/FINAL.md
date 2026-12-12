# Hand-written promoter detector: final model

`weights.py` builds a one-layer CNN with 55 filters (widths 1–14). Nothing was trained: every weight is
a published value or a constant I chose from what is known about promoters. The score is a linear sum of
pooled features minus a constant offset (`V[1] = s/2`, `V[0] = -s/2`, so `score = s·p - offset`).

## Features
1. **CpG-island Markov log-odds (the main signal).** There are 16 width-2 filters, one per dinucleotide.
   Each fires 1 on an exact match and is mean-pooled over the whole window, which gives the dinucleotide
   frequencies. Their coefficients are the log2 ratios of the CpG-island "+" and non-island "−"
   first-order Markov transition tables from Durbin et al. (*Biological Sequence Analysis*). The sum is
   the textbook CpG-island log-likelihood ratio, scaled down by 0.025 per transition because neighbouring
   positions are far from independent evidence. About 60–70 % of human promoters are CpG-island
   promoters, and random genomic DNA is CpG-depleted (CpG ≈ 1 % vs ≈ 8 % in islands), so this one
   feature separates most of the classes.
2. **Extra weight on CpG density in positions 0–150**, around the TSS (at ~50), where CpG and GC peak.
3. **Core-promoter elements at fixed positions relative to the TSS:**
   - an exact TATAWAWR at −30 (window positions 10–40)
   - Inr YYANWYY at the TSS
   - BREu upstream of TATA
   - DPE at about +30
4. **Promoter-enriched TF sites, max-pooled, small weights:** Sp1 GC box, NRF1, ETS/GABPA, CREB/ATF,
   NF-Y CCAAT, the ZBED1 "M8" palindrome TCTCGCGAGA, E-box, YY1 and ZNF143.
5. **Alu penalty.** Alus are the most common GC- and CpG-rich non-promoter sequence in random genomic
   windows. Nine characteristic Alu-consensus substrings, on both strands and tolerating 2 mismatches,
   each subtract from the score.
6. **Downstream GC skew.** Mean G minus mean C over positions 60–300. Positive windows are oriented in
   the direction of transcription, and G exceeds C on the coding strand downstream of CpG-island TSSs.

The offset only sets the decision threshold, so it affects accuracy but not AUROC. It is a rough midpoint
and leaves about 42 % of windows predicted positive, so the model leans towards specificity.

## Dev results (8 of 10 evaluations used)
| # | change | AUROC | acc | sens | spec | pred+ |
|---|--------|-------|-----|------|------|-------|
| 1 | CpG freq + GC content + motifs | 0.8930 | 0.811 | 0.657 | 0.966 | 34.6 % |
| 2 | + Alu penalty, + G/C and T/A skew | 0.9009 | 0.833 | 0.723 | 0.944 | 39.1 % |
| 3 | more Alu substrings | 0.9024 | 0.831 | 0.716 | 0.946 | 38.6 % |
| 4 | CpG/GC replaced by Durbin Markov log-odds | **0.9095** | 0.829 | 0.702 | 0.957 | 37.3 % |
| 5 | extra motifs, motif weights ×2 | 0.9070 | 0.833 | 0.758 | 0.908 | 42.6 % |
| 6 | motifs ×1, skew weights 4→10 | 0.8933 | 0.812 | 0.760 | 0.865 | 44.9 % |
| 7 | skew back to 4, T/A skew removed | 0.9081 | 0.834 | 0.758 | 0.910 | 42.5 % |
| 8 | TATA: exact match only, weight 1.5 (**final**) | 0.9084 | 0.833 | 0.756 | 0.911 | 42.4 % |

The final model is run 8 (only comments changed after it). Runs 4, 7 and 8 differ by less than the
dev-set noise (about ±0.005 AUROC), so I kept the version whose extra parts are best supported by
biology rather than chasing the 0.001 gap. I expect about 0.90–0.91 AUROC on the chromosome 20/21 test
set.

## Limits
Most of the remaining errors are probably promoters without a CpG island. Their composition looks like
background DNA, and a linear model on pooled features can only pick them up through sparse motifs such
as TATA and Inr. The other likely errors are GC-rich non-promoter DNA, such as orphan CpG islands and
GC-rich exons, which this model cannot tell apart from promoters.
