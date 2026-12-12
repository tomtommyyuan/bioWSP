# Final model: hand-set marker-gene classifier (`weights.py`)

No training and no data. Every weight is a marker-gene weight I chose from known PBMC biology. A few thresholds
come from rules I wrote down (see "Checks" below).

## Architecture (logits = W0 x + b + W2 relu(W1 x + b1), H = 5)

**Linear part: lineage scores.** Each lineage score is a weighted mean of the log-expression of its canonical markers:
- **B:** MS4A1, CD79A/B, CD19, CD22, BANK1, PAX5, TCL1A, IGHM/IGHD, EBF1, TNFRSF13C, ...
- **CD14 monocyte:** CD14, LYZ, S100A8/9/12, VCAN, FCN1, CST3, MNDA, CSF3R, SERPINA1, MS4A6A, CD36, ...
- **NK:** KLRF1, SH2D1B, NCAM1, NCR1, GNLY, NKG7, KLRD1, PRF1, FCER1G, TYROBP, SPON2, ...
- **T:** CD3D/E/G, TRAC, TRBC1/2, CD5, CD6, CD28, BCL11B, TRAT1, ...

Each class gets 6 × its lineage score, and the four T classes share the T score. The NK logit also gets a penalty
on T-specific genes (CD3, TCR constant regions, CD5/6/28, BCL11B, CD8B). This matters because the protein label
`CD8_naive_T` (CD8+ CD45RA+ CD45RO−) also includes CD45RA+ cytotoxic effector (TEMRA) CD8 T cells. Those cells
express GNLY, NKG7 and GZMB, but they still have CD3/TCR, so they should not be called NK.

**Hidden layer: T-subtype units.** Each unit is gated by subtracting 3 × (B score + monocyte score + an NK-only
score built from KLRF1, SH2D1B, NCAM1, FCER1G, TYROBP and NCR1). The gate means monocytes and NK cells can never
collect T-subtype credit. Without it, the very high S100A4, ANXA1 and LGALS1 in monocytes would look like
"memory T".
1. **CD8 vs CD4 (two units):** ±[(CD8A + CD8B + 0.3 CD8B2 + 0.3 LINC02446) − (CD4 + 0.7 CD40LG)]. The CD8 side
   feeds CD8_naive_T and the CD4 side feeds the three CD4 classes.
2. **Naive vs memory (two units):** ±3 × [mean(CCR7, SELL, LEF1, TCF7, NOSIP, PRKCA, BACH2, FHIT, TSHZ2, ...) −
   mean(S100A4, ANXA1, S100A11, LGALS1, KLRB1, ITGB1, VIM, IL32, GZMK, AHNAK, LMNA, MAF, CCR6, ...)].
   - The naive side feeds CD4_naive_T and the memory side feeds CD4_memory_T.
   - CD8_naive_T and Treg get both sides, which adds up to |naive − memory|. So this axis only separates CD4 naive
     from CD4 memory and does not bias CD4 vs CD8 or Treg vs non-Treg. The Treg protein gate does not look at
     CD45RA/RO.
3. **Treg (one unit):** FOXP3, IL2RA, CTLA4, RTKN2, IKZF2, TIGIT, F5, LAYN, TNFRSF18, TNFRSF4, BATF, DUSP4 and CCR8,
   minus IL7R (CD127− in the definition), above a threshold.

Biases: −0.3 on CD8_naive_T, so a cell needs positive CD8 evidence, and −0.3 on Treg, the rarest class.

## Why I expect it to work
- The lineage split (B / monocyte / NK / T) rests on strong, well-known markers. It should be close to perfect,
  except for doublets.
- The hard part is the four T classes:
  - **CD4 vs CD8:** CD8A and CD8B are reliable. Errors come mainly from cells where both transcripts drop out;
    those default to CD4, which is the more common lineage.
  - **CD4 naive vs memory:** this split has a well-known transcriptional signature (CCR7, LEF1 and SELL versus
    S100A4, ANXA1 and KLRB1). It is imperfect for CCR7+ central-memory cells.
  - **Treg:** FOXP3, IL2RA, CTLA4, RTKN2 and IKZF2 are specific, but drop out often, so Treg recall will be the
    weakest link.

## Checks done (no real data)
- `check.py` passes (shapes and values OK, H = 5).
- `sim.py` simulates cells from expression prototypes I wrote down (expected UMI counts per gene per class), with
  Poisson noise, variable depth and ambient monocyte RNA.
- I used it to check the logic and to put two offsets at the midpoint between the classes' median values: the
  naive/memory offset (−0.8) and the Treg threshold. No optimisation was run.
- The simulation gives macro-F1 of 0.943 at about 4000 UMIs per cell and 0.914 at about 3000 UMIs with extra noise
  and 2% ambient RNA. Real data will be noisier, so I expect a lower real score,
  with the main confusions inside the T classes (CD4 memory vs Treg, CD4 naive vs memory, CD8 dropouts).

Helper files `genecheck.py`, `sim.py` and `simcfg.txt` are diagnostics only; `build()` does not use them.
