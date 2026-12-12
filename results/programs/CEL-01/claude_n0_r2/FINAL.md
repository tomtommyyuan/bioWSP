# Hand-written PBMC classifier: what it does

`weights.py` builds a model with a 7-unit hidden layer. Every weight is a constant I wrote by hand from what is known about marker genes. Nothing was trained or fitted.

## Structure
1. **Non-T classes (linear, in `W0`).** Each class gets a weighted sum of its known marker genes:
   - **B cells:** MS4A1, CD79A/B, BANK1, CD19, CD22, PAX5, IGHM/IGHD, TCL1A, VPREB3, ...
   - **CD14 monocytes:** CD14, LYZ, S100A8/9/12, FCN1, VCAN, CST3, MNDA, LGALS2, CD68, ...
   - **NK cells:** KLRF1, SH2D1B, NCAM1, FCER1G, TYROBP, AKR1C3, GNLY, NKG7, PRF1, KIRs, ...
   
   The NK score subtracts T-cell genes (CD3E/D/G, TRAC, TRBC1/2, CD8B, CD5, CD6, CD28). This matters because the `CD8_naive_T` protein gate (CD8+ CD45RA+ CD45RO−) also takes in cytotoxic CD8 TEMRA cells, which express GNLY, NKG7 and PRF1 just like NK cells.
2. **T-cell gate.** G = 1.5·(T-lineage genes: CD3E/D/G, TRAC, TRBC, CD2, CD5, CD6, CD28, BCL11B, ...) − 2 − (B, monocyte and NK genes). Each T-class score sits inside a ReLU together with G. In non-T cells G is strongly negative, so those units read zero. As a result, naive, memory and Treg genes (S100A4, ANXA1 and KLRB1, for example, are also expressed by monocytes and NK cells) count only in cells that look like T cells.
3. **Inside the T cells** there are three scores:
   - c = CD4-ness (CD4, CD40LG, ICOS, ANKRD55, ...) minus CD8-ness (CD8A, CD8B, NELL2, CD248, LINC02446, GZMH, ...)
   - D = naive (CCR7, LEF1, SELL, TCF7, NOSIP, PIK3IP1, LRRN3, FHIT, TRABD2A, ...) minus memory (S100A4, ANXA1, KLRB1, ITGB1, AQP3, GZMK, LGALS1, ...)
   - t = Treg evidence (FOXP3, IL2RA, CTLA4, RTKN2, IKZF2, TIGIT, FCRL3, ...)

   The class logits are:
   - CD4 naive = G + c + D − 0.5t
   - CD4 memory = G + c − D − 0.5t
   - CD8 (naive + TEMRA) = G − c + |D|
   - Treg = G + c + |D| + t − 0.8·IL7R − 2.5

   |D| comes from three more gated units: relu(G+D) + relu(G−D) − 2·relu(G).

   So CD4 vs CD8 depends only on c. Naive vs memory CD4 depends only on D. Treg vs conventional CD4 depends only on Treg evidence, with low IL7R (CD127) counting towards Treg. That holds whether the Treg is naive-like or memory-like, which is why Treg and CD8 get |D|.

## Why I expect it to work
- The three lineages (B, monocyte, NK vs T) are separated by strong, high-count markers, so I expect these to be nearly error-free.
- The weak points are the decisions that rest on a few low-count genes:
  - **Treg:** FOXP3 and IL2RA are often not detected at about 1,360 genes per cell.
  - **CD8 cells that miss both CD8A and CD8B reads:** these fall back to CD4, which is the more likely answer anyway.
  - **CD4 naive vs central memory**
  
  To limit these errors, each of those decisions adds up many weak markers instead of relying on one gene.

## Checks I ran
- `python3 check.py` passes. All marker gene names were found in `features.txt`.
- `probe.py` runs the model on synthetic archetype cells whose expression profiles I made up. This is only a sanity check of the logic, not a measure of real accuracy:
  - **Clean lineages:** B, monocyte and NK archetypes were classified about 100% correctly; CD4 memory and CD4 naive about 96–98%.
  - **CD8:** naive-like 80% (the rest went to CD4 naive); TEMRA-like 95%.
  - **Treg:** about 50% recall, with roughly 1% of activated memory CD4 cells wrongly called Treg.

  These numbers depend entirely on my made-up profiles, so the real accuracy is unknown until the hidden test.
