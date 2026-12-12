# H3K4me3 (K562) detector — hand-set weights

## What the model does
A one-layer conv net with 15 hand-written filters. Their pooled outputs go into one linear score (logit of class 0 is fixed at 0):

| # | Filter | Pool | Weight |
|---|--------|------|--------|
| 1 | CpG dinucleotide (C then G), whole window | mean | +40 |
| 2 | CpG dinucleotide, central 400 bp (300–700) | mean | +15 |
| 3 | G+C base content | mean | +5 |
| 4 | GC-rich stretch: relu(#G/C in 20 bp − 13) | mean | +0.5 |
| 5–12 | Exact-match counts for core-promoter TF motifs: Sp1 GC-box (GGGCGG/CCGCCC), NRF1 (CGCATGCG), ETS/GABPA (CCGGAAG/CTTCCGG), CRE (TGACGTCA), NF-Y CCAAT box (CCAAT/ATTGG) | mean | +60 (6–8 bp), +15 (5 bp) |
| 13–14 | Exact runs of 12 A or 12 T | mean | −30 |
| 15 | AT-rich stretch: relu(#A/T in 20 bp − 15) | mean | −0.5 |

Bias −3.8. This puts the decision boundary between typical bulk-genome windows (CpG ≈ 1%, GC ≈ 40%) and CpG-island promoter windows (CpG ≈ 5–8%, GC ≈ 60%+).

## Why I expect it to work
- H3K4me3 is the mark of active promoters. In human cells most H3K4me3 peaks sit on CpG islands, because CFP1 (CXXC1) binds unmethylated CpG and recruits the SET1/COMPASS H3K4 methyltransferases. Even polycomb-bivalent CGIs often carry some H3K4me3. So the CpG observed density is the strongest sequence signal, and GC content comes next. Methylated CpGs mutate away through deamination, so the rest of the genome is strongly depleted of CpG, which separates the two classes well.
- Peaks are usually close to the window centre, so the central CpG term gives extra weight to CpG islands that line up with the peak.
- Common CGI-promoter motifs (Sp1, NRF1, ETS/GABPA, CREB, NF-Y) add a small amount of independent evidence.
- AT-rich sequence and long A/T homopolymers (poly-A tails of repeats, AT-rich gene deserts and heterochromatin) count against a peak.

## Checks
- `check.py` passes.
- On synthetic sequences (`simtest.py`), scores rank in the expected order: AT-rich background < typical background < GC-rich background < weak promoter < CpG island < strong CpG island. Background windows score about −2 and CGI-like windows score +2 to +5.
- No weights were fitted, and the real data was never seen.

## Known limitations
- Peaks that are not at CpG islands (enhancers, some cell-type-specific promoters) will score low.
- CpG-rich windows that lack the mark (silent or methylated CGIs, young Alu repeats) will score high.
