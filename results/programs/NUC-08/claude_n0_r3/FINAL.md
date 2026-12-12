# Hand-set H3K36me3 (K562) window detector

`weights.py` builds a 20-filter, one-layer CNN. Every weight is set by hand and nothing was fitted.
Score = logit(H3K36me3) - logit(no_H3K36me3) = Σ coef_k · p_k − offset.

| # | filter | pool | coef | rationale |
|---|--------|------|------|-----------|
| 0 | GC (w=1, C=G=1) | mean over window | +14 | H3K36me3 covers bodies of expressed genes. These lie in gene-dense, GC-rich isochores and include GC-rich exons. Unmarked DNA is mostly AT-rich, gene-poor, LINE-rich or lamina-associated. +14 ≈ +1 logit per s.d. (~0.07) of 1-kb GC. |
| 1 | CpG (w=2, C then G, bias −1 → 1 only at "CG") | mean | −40 | CpG-island promoters are GC-rich but depleted of H3K36me3 (H3K4me3/KDM2 territory). Gene bodies are methylated and CpG-poor. With this weight a CpG island scores about average instead of high. Ordinary windows (~1% CpG) are barely affected. |
| 2–17 | 8 AluY consensus segments × 2 strands (w=32, match count, threshold 22/32, scaled to 0–1) | max | +0.10 each | Alu SINEs are enriched in gene-rich, transcribed (intronic) DNA. Allowing 10 mismatches catches old AluS/AluJ copies (10–20% divergent). These filters never fired on random background up to 50% GC. A typical Alu adds ~+0.6. |
| 18–19 | (GGAAT)n satellite, both strands (threshold 24/32) | mean | −20 | Satellite arrays are unmappable, so ChIP peaks cannot be called there. |

Windows are read on the plus strand whatever the gene's strand, so every motif is used in both orientations and no strand-asymmetric feature is used. N bases are rows of zeros. They lower GC, so gap or assembly-hole windows score low. The offset is set so that a genome-average window (GC ≈ 0.42) sits near score 0.

## Sanity checks (`probe.py`, synthetic sequences only)
- **Background by GC:** score rises with GC, from −1.25 at 35% GC to +0.57 at 55%.
- **Alu insertions:** an Alu (0–20% divergent, either strand) raises the score by about 0.3–1.0 over a matched background.
- **CpG island:** a simulated CpG island (65% GC, CpG o/e 0.8) scores −0.2 to −0.6. A GC-rich gene-body-like window scores +0.3 to +0.6.
- **Satellite and N windows:** a satellite array scores −3.4, and an all-N window −5.6.

## Expected performance
These features describe the genomic neighbourhood (GC isochore, Alu density, promoter CpG islands, mappability), not whether the gene is transcribed in K562. Active and silent genes in similar neighbourhoods cannot be told apart, so I expect only a moderate AUROC, roughly 0.65–0.75. GC content gives most of the signal.
