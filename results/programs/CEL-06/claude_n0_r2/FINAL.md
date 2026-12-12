# Hand-written pancreatic cell-type classifier (Baron et al. 2016, inDrop)

## What the model does
`logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)`, with H = 9 hidden units and b = 0. Every weight was set by hand in
`weights.py`; nothing was trained or fitted.

**Linear part (W0): averages of marker genes.** Each class gets a weighted average of the log-normalised expression
of its marker genes, scaled by 2. A weight says how specific and how reliably detected the marker is.
- alpha: ARX, IRX2, IRX1, TM4SF4, LOXL4, GC, DPP4, CRYBA2, PTPRT, KCTD12, SLC7A2, …
- beta: MAFA, NPTX2, HADH, G6PC2, ADCYAP1, NKX6-1, PFKFB2, DLK1, ERO1B, …
- delta: HHEX, LEPR, BCHE, RBP4, GHSR, CASR, …
- gamma: SERTM1, SLITRK6, ETV1, THSD7A, AQP3, MEIS2, …
- acinar: CPA2, CEL, CTRC, GP2, CUZD1, SERPINI2, SYCN, RBPJL, PTF1A, BHLHA15, plus the major enzymes at lower
  weight
- ductal: KRT19, KRT7, CFTR, MMP7, SOX9, SPP1, TFF1, ANXA4, CLDN4, SLC4A4, CA2, …
- endothelial: PLVAP, PECAM1, VWF, CDH5, ESAM, KDR, FLT1, CD93, …
- stellate: COL1A1, COL1A2, COL3A1, PDGFRB, RGS5, COL6A*, DCN, LUM, SFRP2, ACTA2, NDUFA4L2, … These cover both the
  activated (collagen/ECM) and the quiescent (pericyte-like) stellate programmes.

Because each score averages many genes, it still works when some markers drop out, which is common in sparse inDrop
data. Genes shared by two classes (SPARC, IGFBP7, COL4A1, MCAM and the pan-endocrine CHGA and PCSK2) are left out or
given small weights.

**Hidden part: detectors for very high expression.** Each unit is `relu(mean expression of a gene set − threshold)`:
- GCG (threshold 5.5) → alpha
- INS (6.0) → beta
- SST (5.5) → delta
- PPY (5.5) → gamma, with the largest output weight (2.5) because this small class depends most on its hormone
- IAPP (4.5) → beta
- the 8 most abundant digestive enzymes (4.0) → acinar
- core ductal, stellate and endothelial gene sets (1.5) → their own classes

## Why I expect it to work
- These cell types are well separated in this dataset, and the canonical markers above are the ones used to
  annotate these clusters, including by the original authors.
- The main problem with inDrop islet data is ambient RNA. INS, GCG, SST, PRSS1, CELA3A, REG1A and similar
  transcripts leak into every droplet at moderate levels. To handle this, the hormones contribute only through
  thresholded units: a level that ambient RNA rarely reaches (about e^5.5 per 10k UMIs) counts as evidence, and
  lower levels count for nothing. The most abundant acinar enzymes also get reduced linear weight.
- Sanity check on synthetic cells I constructed (`sim.py`): multinomial counts from crude hand-set profiles plus an
  INS- and enzyme-rich ambient pool. The model classifies these perfectly with up to 25% ambient RNA and stays
  mostly correct at 50% ambient with markers weakened 2.5-fold. When I made the ambient pool extreme, I found two
  failure modes and fixed both: hormone and enzyme ambient pulling cells to beta or acinar. These synthetic tests
  only check the model's scales and logic. They are not evidence of performance on real data.

## Expected weak points
- Delta and gamma cells with heavy INS/GCG contamination, and gamma cells that co-express GCG.
- Ductal/acinar intermediate (centroacinar-like) cells.
- Endothelial cells with weak marker capture, and pericyte-like cells, where the line between stellate and
  endothelial is unclear.
