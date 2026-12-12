# Hand-written enhancer detector

`weights.py` builds a 46-filter, one-layer CNN. No weight was trained or fitted. Every weight is set by hand.
The score is a hand-weighted sum of three kinds of evidence. Only the `enhancer` row of V is non-zero, so
`score = logits[1] - logits[0]` is that sum plus an intercept.

## 1. Base composition (main signal; mean pooling over the whole window)
- **GC fraction**: a width-1 filter (C = G = 1), weight +10 per unit of GC fraction.
- **CpG frequency**: a width-2 filter that outputs exactly 1 at each `CG`, weight +50 per CpG per bp.

SCREEN enhancer-like elements are DNase-accessible and H3K27ac-marked regions. These are clearly richer in GC
and CpG than the bulk genome, which is about 41% GC with CpG strongly depleted. Proximal ELS (within 2 kb of a TSS)
are often next to CpG islands. The intercept puts the decision threshold near 46% GC and 0.015 CpG/bp.

## 2. Transcription-factor sites (max pooling = "is a site present"; both strands)
Each motif filter has weight 1 on every base its IUPAC consensus allows. Its bias is set so the output is 1 for an
exact match and 1/(m+1) for a site with m mismatches (up to the allowed number), and 0 otherwise. Short motifs
must match exactly; longer ones may have 1–2 mismatches. Weights range from +0.15 to +0.7. They cover TFs that are
widely used at enhancers across cell types:
- AP-1 (strongest weight)
- ATF/CREB, ETS, SP/KLF GC-box, KLF, NRF1, YY1, CTCF
- C/EBP, TEAD, RUNX, FOX, GATA, NF-κB, STAT, MEF2, HNF1, OCT, E-box, NF-Y

Including AT-rich lineage motifs (FOX, GATA, HNF1, MEF2, OCT) helps a little with enhancers that are not GC-rich.

## 3. Penalties for sequence that rarely holds cCREs
- **Alu repeats**: four Alu consensus segments of 24–32 bp, on both strands. Each tolerates about 30% divergence,
  and each has weight −0.8. Alus are GC- and CpG-rich, so on composition alone they look like enhancers. But they
  are common in background windows and seldom called cCREs (partly because reads map poorly to them). In my tests
  on synthetic sequences, a diverged Alu placed in AT-rich background first raised the score from about −1 to
  +0.5. With the penalty it now scores about the same as plain background.
- **Poly-A / poly-T tracts and (CA)n / (TG)n microsatellites**: weight −0.3 each.

## Why I expect it to work, and what I checked
GC/CpG content alone is a well-known strong baseline for telling cCREs from random genomic windows. The motif and
repeat terms add smaller, mostly independent evidence.

I tested with `run.py` on sequences I built myself (`sanity.py`, `sanity2.py`):
- **Composition**: scores rise steadily with GC and CpG. Background-like windows (38–42% GC, depleted CpG) score
  about −1.4 to −0.9. Windows like distal enhancers (52% GC) score about +1.1. CpG-island-like windows score
  about +5.
- **Motifs**: each inserted site raises the score by its intended amount.
- **Repeats**: Alu, poly-A and (CA)n inserts lower the score.

The model has never seen real data, so I can't estimate its real AUROC. Score > 0 is only a rough cut-off: the
accuracy, sensitivity and specificity figures depend on how well the hand-set intercept matches the real GC
distribution of the test windows.
