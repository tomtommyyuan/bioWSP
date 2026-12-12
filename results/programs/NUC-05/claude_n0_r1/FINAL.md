# Hand-set TATA-less promoter detector

`weights.py` builds a 1-layer CNN with 30 hand-written filters and no training. Score = logit[promoter] − logit[no_promoter],
which is a weighted sum of the features below minus a bias of 4.3.

## Features and weights
1. **CpG density** (the main signal). A width-2 "CG" filter with mean pooling counts CpGs: +0.18 per CpG in the
   whole window and another +0.08 per CpG in rows 0–120, where the TSS sits (row 49 for plus-strand promoters,
   row 10 for minus-strand ones). Most TATA-less promoters are CpG-island promoters: about 20+ CpGs per
   300 bp, against about 3–5 in bulk human DNA, where CpG is depleted.
2. **GC content**: +5 per unit of GC fraction. Also +1.5 × the fraction of 20-bp windows with ≥70% GC. That
   second feature is an indicator built as relu(g−13) − relu(g−14), and it is bounded at 1.
3. **Promoter TF motifs** on both strands, counted with mean pooling: Sp1 GC box GGGCGG, ETS CCGGAAG, NRF1
   GCGCAYGCGC, CREB TGACGTCA and its half site, NF-Y RRCCAATSR, YY1 AANATGGCG, E-box CACGTG and ZNF143
   CCCAGAATG. Each scores +0.15 to +0.5 per site.
4. **Inr (YYANWYY) at the expected TSS position**: rows 47–49 for the plus strand, and the reverse complement near
   row 10 for the minus strand. This has a small weight of +0.3.
5. **Background-DNA penalties**: −2.5 for an exact Alu-specific 18–19-mer (three Alu segments, matches with up to 4
   mismatches count), so old Alus are caught too. Alus are the most common GC-rich, CpG-bearing repeat in random
   windows. There is also −0.6 for poly-A/T tracts.

## Why I expect it to work
CpG-island status separates TATA-less promoters from random genomic windows better than anything else, and GC
content and promoter TF motifs add to it. On synthetic sequences (`sim.py`, a scale check only, no fitting) the
mean scores were:

| Sequence type | Mean score |
|---|---|
| AT-rich background | −2.0 |
| Average background | −1.6 |
| GC-rich background | −1.1 |
| Non-CGI promoter-like | −0.1 |
| Weak CpG island | +2.1 |
| CpG island | +5.4 |

These are the measured means (bias −6.6) shifted by +2.3 for the final bias of −4.3.

The bias puts score 0 between GC-rich background and weak CpG islands. Expected weaknesses: TATA-less promoters
outside CpG islands look like background DNA and will often score below 0. Non-promoter CpG islands (orphan or
intragenic) in the negatives will score high.
