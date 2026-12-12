# Final model: hand-weighted marker-gene linear classifier

`weights.py` builds a **linear model** (`W0`, `b`; no hidden layer) with about 670 non-zero weights.
I chose every weight by hand from immunology knowledge. Nothing was fitted to any data, real or synthetic.

## Structure
Each class logit is a weighted sum of log-normalised marker-gene expression plus a bias.
- **B cells:** CD79A/B, MS4A1, CD19, CD22, BANK1, PAX5, VPREB3, TCL1A, FCER2, BLK, FCRLA, EBF1, HLA class II, ...
- **CD14 monocytes:** LYZ, S100A8/9/12, CD14, FCN1, VCAN, CST3, LGALS2, CSTA, MNDA, SERPINA1, CD68, ...
- **CD34 progenitors:** CD34, SPINK2, PRSS57, CRHBP, AVP, CYTL1, C19orf77 (SMIM24), MEIS1, GATA2, HLF, PROM1,
  KIT, FLT3, EGFL7, BAALC, SOX4, plus early myeloid, erythroid, mast and lymphoid progenitor genes.
- **NK cells:** GNLY, NKG7, KLRF1, SH2D1B, NCAM1, KLRD1, SPON2, FCGR3A, TYROBP, FCER1G, PRF1, GZMB, KIRs, ...
  T-cell-only genes (CD3D/G/E, CD5, CD6, CD28, BCL11B, TRAT1, CD8B) count against NK.
- Each of these lineage logits also gets small negative weights on other lineages' main markers.
- **The four T-cell classes** share a pan-T block (CD3D/E/G, CD5, CD6, CD28, TRAT1, BCL11B, LCK, IL7R, LDHB, ...).
  On top of that, three axes separate them:
  - **CD4 vs CD8:** CD8A and CD8B (plus NELL2, CD248, S100B) against CD4, CD40LG and ANKRD55.
  - **Naive vs memory:**
    - naive genes: CCR7, SELL, LEF1, TCF7, NOSIP, PIK3IP1, LRRN3, FHIT, NUCB2, BACH2, ...
    - memory genes: S100A4, ANXA1, IL32, KLRB1, GZMK, CCL5, AQP3, LGALS1, S100A10/11, LMNA, ITGB1, CCR6, ...
    - CD4 memory = memory − naive; CD4 naive = naive − memory.
    - CD8 naive = +0.5·naive − 0.2·memory. The penalty is weak because the CD8+/CD45RA+ gate also lets in
      TEMRA cells.
  - **Treg:** a Treg block (FOXP3 at the highest weight, then IL2RA, CTLA4, IKZF2, RTKN2, TIGIT, LAYN, FANK1, BATF,
    TNFRSF4/18, CCR4, TBC1D4, ...). It adds a negative IL7R weight (Tregs are CD127-low) and the memory program
    (most CD25+ Tregs are memory-phenotype).
- **Biases** encode absence of evidence:
  - Treg markers are rarely detected at GemCode v1 depth, so Treg has the lowest bias (−1.5). One confidently
    detected FOXP3, IL2RA or CTLA4 read is enough to flip a memory-like CD4 cell to Treg.
  - CD4 naive and CD8 naive are offset by −0.5, because memory-program genes are more abundant than naive genes.

## Why I expect it to work
- At this depth, a detected gene is worth about 2 log units, so each logit roughly counts how many of the class's
  markers were detected, weighted by how specific they are.
- B cells, monocytes, CD34+ progenitors and NK cells each have many abundant, highly specific transcripts, so they
  should be separated almost perfectly.
- The CD4 subsets (memory, naive, Treg) and CD8 naive vs CD4 naive are the hard part:
  - The purified populations overlap biologically. The CD25+ gate contains activated conventional memory cells,
    the CD45RO+ gate contains Tregs, and the CD45RA+ CD8 gate contains TEMRA cells.
  - The key genes (FOXP3, CD8B, CCR7) are often not detected.
  - So I expect most of the errors among these classes, and correct NK cells to suffer only from CD56+ NKT-like
    cells.

## How I checked it
- `python3 check.py` passes.
- `sim.py` builds synthetic cells from hand-written detection rates (my prior beliefs, not data) to catch sign and
  bias mistakes. It showed that Tregs collapsed into CD4 memory, which led to the Treg memory weighting and bias
  above. I did not tune anything beyond that structural fix.
- These synthetic cells encode the same assumptions as the weights, so the simulation's score (macro-F1 about 0.86)
  is not an estimate of the real score.
- `probe.py` lists marker names missing from the hg19 feature list. Immunoglobulin and TCR constant genes, PECAM1,
  CD24 and TARP are absent; they are skipped automatically.
