# Hand-written H3K4me3 (K562) detector — final model

## What the model does
`weights.py` builds a one-layer CNN with 51 hand-set filters. No weights were trained or fitted. Only class 1 gets
non-zero weights in `V`, so score = logit[1] = a weighted sum of the pooled features + bias.

| Filters | Pool | Weight | Why |
|---|---|---|---|
| CpG dinucleotide (`C` then `G`, bias -1 so it fires only on an exact CpG), whole window | mean | +60 | H3K4me3 sits mainly at CpG-island promoters. CpG is depleted in bulk DNA (about 1%) and enriched in CGIs (6–10%). |
| Same CpG filter, central 400 bp | mean | +30 | Peaks tend to sit near the window centre. |
| G/C content | mean | +4 | Mild support for GC-rich regions. Dev tests showed both larger (+15) and negative (-4) weights did worse. |
| CpG pairs: CpG at offset 0 and at offset k, k = 2..30 (29 filters, bias -3) | mean | +80 each | The mean grows roughly with the **square** of local CpG density. This adds the nonlinearity a linear CpG count can't give: dense CpG clusters (islands) score far above the same number of scattered CpGs. |
| Longest GC-rich stretch (24 bp with ≥20 G/C) | max | +0.15 | CGI core. |
| Promoter motifs on both strands, exact match: SP/KLF GC box, NRF1, ETS (GABPA/ELK), CREB/ATF, YY1, NF-Y CCAAT | max | +0.15 to +0.5 | Common core-promoter binding sites. |
| Alu consensus segments (4 segments × 2 strands, firing with up to 2 mismatches) | max | -0.25 | Alus are GC/CpG-rich repeats that are mostly unmarked, so this offsets the false CpG signal they give. |

The bias is set by hand so that roughly half of the dev windows score > 0.

## Why I expect it to work
H3K4me3 is the promoter mark, and in mammals active promoters are dominated by CpG islands. Most CGI promoters
carry H3K4me3 in nearly every cell type, K562 included. So unmethylated, CpG-dense DNA is the strongest
sequence-only predictor. Clustered CpG density (the pair filters) separates islands from GC-rich DNA without
islands better than raw GC content does. Motifs and the Alu correction add small refinements. The main limit is
the K562 peaks that are not at CpG islands (non-CGI promoters, strong enhancers). Their sequence looks like
background, so sensitivity at high specificity is capped.

## Dev results (4,000 windows, `eval_dev.py`; 9 of 10 runs used)
| # | Change | AUROC | Acc | Sens | Spec | %pos |
|---|---|---|---|---|---|---|
| 1 | CpG (whole + centre) + GC content | 0.8604 | 0.724 | 0.482 | 0.965 | 25.9 |
| 2 | + promoter motifs + GC-stretch filter | 0.8613 | 0.729 | 0.491 | 0.966 | 26.3 |
| 3 | GC weight 4 → 15 | 0.8535 | 0.736 | 0.516 | 0.955 | 28.1 |
| 4 | GC back to 4; + CpG-pair filters (×20) | 0.8631 | 0.738 | 0.511 | 0.965 | 27.4 |
| 5 | GC weight → -4 | 0.8453 | 0.775 | 0.690 | 0.861 | 41.4 |
| 6 | GC back to 4; + Alu penalty -0.25 | 0.8651 | 0.753 | 0.553 | 0.953 | 30.0 |
| 7 | Alu penalty -0.5 | 0.8482 | 0.777 | 0.631 | 0.921 | 35.5 |
| 8 | Alu back to -0.25; pair weight 40 | 0.8667 | 0.780 | 0.642 | 0.918 | 36.2 |
| **9** | **pair weight 80, bias lowered (final)** | **0.8679** | **0.782** | **0.809** | **0.753** | **52.8** |

The final `weights.py` is run 9. Each dev run was used only to choose the direction of a single hand-set
constant. The gains after run 1 are small (+0.008 AUROC in total), so I expect test AUROC near 0.86. The test set
is only 776 windows, so the result may vary by about ±0.015.

`probe.py` is a helper that only checks feature sizes on synthetic sequences I generated (via `run.py`). It
does no fitting.
