# Hand-written H3K4me3 (K562) detector

## What the model does (19 filters, all weights set by hand)
Score = sum of the weighted features below minus a fixed threshold.

1. **CpG density (main feature).** A width-2 filter fires exactly on `CG` (C=1 at position 0, G=1 at
   position 1, bias −1). It is mean-pooled over the whole window (weight 50) and again over the central
   500 bp (weight 25), since the peak is usually near the middle of the window.
2. **G+C content** mean-pooled over the window (weight 4).
3. **Local GC run:** a 24-bp filter (S=+1, W=−1) that fires only on stretches of at least 22/24 G/C bases,
   max-pooled (weight 0.5).
4. **Promoter TF motifs**, on both strands and max-pooled. Each one is near-binary, firing on a perfect
   or almost perfect match. Weights are 0.15–0.5:
   SP1/KLF GC-box `GGGGCGGGG`, NRF1 `GCGCAYGCGC`, ETS/GABPA `CCGGAAGT`, NF-Y `RRCCAATSR`,
   CREB/ATF `TGACGTCA`, YY1 `AAGATGGCGGC`, ZNF143 `ACTACAATTCCC`, E-box `CACGTG`.
5. **AT-rich stretches** (16-bp windows that are at least 15/16 A/T), mean-pooled with a negative weight
   (−3), to push down intergenic, L1 and poly-A-rich DNA.

The threshold puts the decision boundary at about 0.025 CpG/bp and about 52% GC.

## Why I expect it to work
H3K4me3 marks the nucleosomes around the start sites of active and poised genes. In mammals, most of
those promoters (roughly 60–70%, and most housekeeping genes, which K562 expresses) sit in CpG islands.
H3K4me3 is also recruited to unmethylated CpG islands themselves through CFP1's CXXC domain. CpG
islands have about 5–10× the genome-wide CpG frequency (≈0.05–0.1/bp vs ≈0.01/bp) and are GC-rich. So
CpG density alone should separate peak windows from random non-peak windows well. GC content and
local GC runs add a little more signal, and the promoter motifs help with peaks at promoters that are
not CpG islands. Weighting CpG density much more than GC content means that GC-rich DNA without CpG
islands, such as isochores and some repeats, scores well below real CpG islands.

## Testing
- `python3 check.py` passes: 19 filters with widths 1–24.
- I ran the model on synthetic sequences I generated (`mytest.py`, run with `python3 run.py`). I set the
  scores by hand and did not fit anything. The scores come out in the expected order:
  - bulk DNA (40% GC, CpG o/e 0.22): about −2
  - AT-rich DNA: about −2.6
  - GC-rich DNA without CpG islands: about −0.6
  - weak CpG islands: about +0.8
  - strong CpG islands (65% GC, CpG o/e 0.8): about +5

## Expected weak spots
- Peaks at enhancers or promoters without CpG islands will be missed, and unmarked or methylated CpG
  islands (for example silenced or tissue-specific genes) will be false positives.
- The positive/negative cut-off was set from general knowledge, not from data, so accuracy and
  sensitivity may be off even if AUROC is good.
