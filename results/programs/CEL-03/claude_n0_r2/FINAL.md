# Final model: hand-set marker-gene classifier

`weights.py` builds a model with a linear part (`W0`, `b`) and a hidden layer of 4 ReLU units. No weights were
trained or fitted. Every gene set, gene weight and threshold is a constant I chose from what is known about PBMC
biology. All marker genes used are in `features.txt`; `sanity.py` checks this.

## How it decides
1. **Lineage.** For each lineage it takes a weighted mean of log-normalised marker genes:
   - **B:** MS4A1, CD79A/B, CD19, BANK1, CD22, PAX5, IGHM/IGHD, …
   - **CD14 monocyte:** CD14, LYZ, S100A8/9, VCAN, FCN1, MNDA, CSF3R, …
   - **NK-specific:** KLRF1, SH2D1B, NCAM1, AKR1C3, SPON2, MYOM2, FCER1G, TYROBP, …
   - **T core:** CD3D/E/G, TRAC, CD5, CD6, CD28, BCL11B, TRAT1, …
   - **Shared cytotoxic program:** GNLY, NKG7, PRF1, …

   Each lineage logit is 6 × its own score minus penalties for the other lineages. NK and T penalise each other
   more strongly (×3). All four T classes share one T logit.
2. **CD8 vs CD4.** CD8B, CD8A, LINC02446, CRTAM and S100B count for CD8, along with a few TEMRA effector genes
   (GZMH, FGFBP2, PRF1, GNLY) as a fallback when CD8A/CD8B drop out. CD4, CD40LG, ANKRD55, MAL and TSHZ2 count
   for CD4. The threshold is set so that a cell with no markers either way goes to CD4, because CD4 RNA drops out
   much more often than CD8A/CD8B.
   - The protein-defined "CD8_naive_T" class (CD45RA+ CD45RO−) also contains CD8 TEMRA cells. So the model does
     not test naive-ness for CD8 at all: it treats any CD8 T cell as this class.
   - An extra NK-specific penalty on the CD8 logit stops NK cells from scoring as CD8 through the effector genes.
3. **CD4 memory vs naive.** D = (S100A4, ANXA1, ITGB1, KLRB1, AQP3, LGALS1, IL32, GZMK, CCL5, …) − (CCR7, LEF1,
   SELL, TCF7, PIK3IP1, FHIT, LRRN3, NOSIP, SOX4, PECAM1, ACTN1, …).
   - Two pairs of hidden ReLUs compute the positive and negative parts of D − 1.5, each capped at 6.
   - Memory gets the positive part and naive gets the negative part.
   - Treg and CD8 get both parts added together (that is, the larger of the two logits), so their decision does
     not depend on D. The caps keep the very high levels of these genes in monocytes and NK cells from leaking
     into the T logits.
4. **Treg.** R = 2·FOXP3 + 1.2·RTKN2 + 1.2·IL2RA + IKZF2 + CTLA4 + LAIR2 + FCRL3 + TIGIT + … − 0.6·IL7R
   (Tregs are CD127-low). A CD4 cell is called Treg when R > 2. That is roughly a clear FOXP3 read, or several
   weaker Treg genes together. The threshold leans conservative because Tregs are only about 1% of the test set,
   so precision matters for their F1.

## Why I expect it to work
- **Lineages:** B, monocyte, NK and T cells have strong, well-known RNA markers. Averaging 10–30 genes per
  lineage makes the scores robust to dropout and ambient RNA.
- **CD4 vs CD8:** CD8A/CD8B are reliable. Errors should mostly be CD8 cells where both genes dropped out.
- **CD4 memory vs naive and Treg:** these are the weakest parts, because RNA only partly reflects the protein
  gates for CD45RA/RO and CD25/CD127. Central-memory CD4 cells look fairly naive, and Tregs without a detected
  FOXP3, RTKN2 or IL2RA read will be called naive or memory.
- **Synthetic check:** on prototype cells I built from my own expected expression levels (`sanity.py`; this is a
  consistency check, not data), every class gets the right top logit. With random dropout simulated, most
  errors are CD8 → CD4 naive and Treg → CD4 naive. The thresholds come from my expected means, not from any
  fitting, so the true memory/naive balance on real data is the main uncertainty.
