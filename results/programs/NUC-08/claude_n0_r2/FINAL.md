# Hand-set H3K36me3 (K562) detector

## Biology
H3K36me3 is laid down by SETD2, which travels with elongating RNA polymerase II. So the mark covers the
bodies of actively transcribed genes, is strongest toward their 3' ends and in exons, and is missing at
CpG-island promoters, where H3K4me3 sits instead. Marked 1-kb windows therefore come from gene bodies of
expressed genes, which sit mostly in gene-dense, GC-rich, Alu-rich isochores. Unmarked windows are mostly
intergenic or silent DNA, which is more often AT-rich, gene-poor and rich in L1 elements.

## Model (14 filters, linear readout, score = sum of coef × pooled feature − offset)
| # | filter | pool | coef | why |
|---|--------|------|------|-----|
| 0 | G or C indicator (w=1) | mean → GC fraction | +16 (≈ +1 per GC standard deviation) | Gene-rich, transcribed regions are GC-rich. This is the main signal. |
| 1 | `CG` dinucleotide (w=2, fires only on C then G) | mean → CpG density | +15 | Gene-dense regions keep more CpG |
| 2 | 32-bp stretch with >75% G+C | mean | −6 | CpG-island promoter cores carry H3K4me3, not H3K36me3 |
| 3 | ≥11 of 12 bases A/T | mean | −8 | AT-rich gene deserts and L1-rich DNA |
| 4–11 | four 24-bp Alu consensus fragments (both monomers), each on both strands, fire at ≥17/24 matches | max | +0.05 each (full Alu ≈ +1.2) | Alus are concentrated in introns of gene-rich regions |
| 12–13 | splice-acceptor PWM (pyrimidine tract + `CAG|G`), both strands | max | +0.25 each | Weak proxy for exon boundaries, where H3K36me3 is enriched |

The readout is V[1] = coef/2 and V[0] = −coef/2. The bias centres the score on a typical window (about
43% GC and the genome-average CpG density), so that score > 0 roughly means "more gene-body-like than
average". Every motif filter is used on both strands, so the score does not depend on which strand the
gene is on. That matters because the windows are always read on the + strand.

## Why I expect it to work, and its limits
In the benchmark, negatives are random non-peak genomic windows and positives are windows with a peak.
Most of what separates them in sequence is the large-scale composition of genic versus intergenic DNA:
GC content, Alu density and the scarcity of long AT runs. All of these are captured here. On synthetic
inputs the score rises steadily with GC (about −2 at 35% GC and about +3 at 60%), and an inserted Alu on
either strand adds about +1 to +2 even at 10–20% divergence. Random sequence does not trigger the motif
filters.

The weights are educated guesses and nothing was fitted to data. I expect a moderate AUROC, around
0.65–0.75. The model cannot tell expressed genes from silent ones that have similar sequence, which
depends on the cell type. It also only roughly detects exons and 3' ends. Accuracy at the threshold of 0
depends on how well the 43%-GC centring point matches the test set.
