# Final model: hand-specified Bernoulli naive Bayes over ~210 marker genes

## What it does
`weights.py` contains one hand-written table, `P`. For each of about 210 marker genes, it gives my estimate of the
fraction of cells in each of the 8 populations where the gene is detected. That estimate assumes GemCode-v1 depth of
about 1,000–1,500 UMIs per cell. All weights are derived from this table by fixed rules. Nothing is fitted.

- **Presence evidence:** `W0[c, g] = logit(d_cg) / 2.5`, centred across classes. A gene seen once has `x ≈ 2–3`, so
  `x/2.5` works as a soft "detected" indicator. Highly expressed genes (LYZ in monocytes, CD74 in B cells) count a
  little more, which is the right direction.
- **Absence evidence:** under naive Bayes, a missing gene adds `log(1 - d_cg)`. A shallow cell misses more genes, so
  this term is scaled by a depth proxy `r = sum(x) / 1500`. That becomes a constant per-class weight on every gene,
  which keeps the model linear.
- **Probability limits:** every probability is clipped to [0.01, 0.97]. This allows for ambient RNA, contamination
  and dropout, so no single gene can give unbounded evidence.
- **Hidden layer (H = 1):** the CD8+/CD45RA+ sample also contains CD45RA+ effector CD8 T cells (TEMRA). These have
  CD3/CD8 together with an NK-like cytotoxic program (NKG7, GZMH, GNLY, CCL5). The CD8_naive_T logit is therefore the
  max of two components:
  - a naive component, weighted 0.8
  - an effector component, weighted 0.2

  The max is computed as `s_naive + relu(s_eff - s_naive)` with one ReLU unit.

## Marker logic, by class
- **B_cell:** CD79A/B, MS4A1, TCL1A, VPREB3, BANK1, CD22, CD19, very high CD74 and MHC class II. The IG and TCR
  constant genes are not in this hg19 feature list.
- **CD14_monocyte:** LYZ, S100A8/9/12, FCN1, CST3, VCAN, LGALS2, CSTA, CD14, TYROBP, FCER1G, AIF1, LST1.
- **CD34_progenitor:** CD34, PRSS57, SPINK2, CRHBP, AVP, SOX4, STMN1, CDK6, EGFL7, C1QTNF4. Also lineage-primed
  progenitor genes: MPO/AZU1/ELANE/PRTN3, CPA3, GATA1/KLF1, DNTT/IGLL1.
- **NK_cell:** GNLY, NKG7, PRF1, GZMB/A/H, KLRD1, KLRF1, SPON2, FGFBP2, FCGR3A, TYROBP, and low CD3D/E/G.
- **T cells in general:** CD3D/E/G, CD2, CD5, CD6, CD28, LCK, TRAT1, IL7R, LTB.
- **CD8 vs CD4:** CD8A, CD8B, NELL2, S100B, KLRK1, against CD4 and CD40LG.
- **Naive vs memory:**
  - Naive: CCR7, SELL, LEF1, TCF7, NOSIP, PIK3IP1, MAL, FHIT, LRRN3, PRKCQ-AS1.
  - Memory: S100A4, ANXA1, KLRB1, LGALS1, S100A6/10/11, AQP3, IL32, GZMK, CCL5, ITGB1, VIM, AHNAK, EMP3, TIMP1, LMNA.
- **Treg:** FOXP3, IL2RA, CTLA4, TIGIT, IKZF2, RTKN2, LAIR2, BATF, TNFRSF4/18/1B, ICOS, DUSP4, CCR4, plus a little
  HLA-DR, on a memory-like background.

## Why I expect it to work, and where it won't
- **Non-T classes (B, monocyte, CD34, NK):** each has many strong, nearly exclusive markers at this depth. I expect
  these to be classified almost perfectly, apart from contaminating cells in the purified samples.
- **T subsets:** these are the hard part, as in published benchmarks on this dataset.
  - CD4 naive vs CD8 naive depends mostly on whether CD8A/CD8B is detected, roughly 60% of CD8 cells at this depth.
  - CD4 memory vs Treg is muddied because CD25+ enrichment pulls in activated memory cells. Many Treg-sample cells
    show no FOXP3, CTLA4 or IL2RA.

  I expect macro-F1 of very roughly 0.65–0.75, carried by the four easy classes.

## Checks I ran
- `python3 check.py` passes: W0 has shape (8, 32738), H = 1.
- `sim.py` draws synthetic cells from my own table, with varying depth and random errors added to the probabilities
  (logit noise with SD up to 1.2). It gives macro-F1 between 0.87 and 0.92, and the only real confusions are among the
  T subsets. This only shows the code is consistent and not overly sensitive to my estimates being wrong. Real cells
  have correlated programs and impure sorts, so expect lower scores on the real test set.
- `names.py` was a helper to confirm gene symbols exist in `features.txt`. Missing ones are skipped automatically.
