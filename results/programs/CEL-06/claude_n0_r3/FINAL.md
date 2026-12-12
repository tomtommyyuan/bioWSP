# Hand-written pancreas cell-type classifier

`weights.py` builds `logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)` with H = 7. Every weight comes from known marker genes. Nothing was trained or fitted.

## Linear part (W0, b)
- Each class gets a weighted sum of its marker genes. The weights for each class add up to 3, so a typical cell of one class scores about the same as a typical cell of another, even though the classes have different numbers of markers.
  - **alpha:** IRX2, ARX, LOXL4, GC, CRYBA2, FAP, IRX1, DPP4, TM4SF4, F10 and others
  - **beta:** MAFA, NPTX2, ADCYAP1, NKX6-1, G6PC2, HADH, ENTPD3, PFKFB2, DLK1 and others
  - **delta:** HHEX, LEPR, BCHE, RBP4, GHSR, CASR and others
  - **gamma:** SERTM1, AQP3, ETV1, CARTPT, THSD7A, SLITRK6, ID4 and others
  - **acinar:** acinar-specific genes with lower expression, such as GP2, CUZD1, SERPINI2, BHLHA15, RBPJL, PTF1A, AQP8, KLK1, SYCN and CTRC
  - **ductal:** KRT19, KRT7, CFTR, SPP1, SOX9, MMP7, TACSTD2, HNF1B, BICC1 and others
  - **endothelial:** PECAM1, PLVAP, VWF, CD93, ESAM, KDR, CDH5, CLDN5, ESM1, ROBO4 and others
  - **stellate:** COL1A1, COL1A2, COL3A1, PDGFRB, RGS5, NOTCH3, DCN, LUM, SFRP2, ACTA2 and others
- The four endocrine classes also share general endocrine markers (CHGA, CHGB, SCG5, PCSK1N, PTPRN, NEUROD1, ISL1, PAX6 and others), with total weight 1. They also get a bias of −1. Together these mean a cell has to show endocrine evidence to be called endocrine.
- Genes that make up a large share of the transcripts are left out of the linear part. These are INS, GCG, SST, PPY, IAPP, TTR and the main acinar enzymes. In droplet data from islet preparations they leak into every droplet as ambient RNA, so a low level of them says little about the cell.

## Hidden layer (thresholded dominant transcripts)
Each unit is `relu(x_gene − threshold)`, with the threshold set above the level I expect ambient RNA to reach:

| Unit | Threshold | Feeds class | Weight |
|---|---|---|---|
| INS | 6.0 | beta | 2.5 |
| GCG | 5.5 | alpha | 2.5 |
| SST | 4.5 | delta | 2.0 |
| PPY | 4.5 | gamma | 2.0 |
| Mean of 13 acinar enzymes (PRSS1/2, CPA1/2, CELA3A/B, CTRB1/2, PNLIP, CLPS, CPB1, PLA2G1B, CEL) | 4.0 | acinar | 3.0 |
| IAPP | 4.5 | beta | 0.7 |
| TTR | 4.5 | alpha | 0.4 |

A real hormone-producing cell usually has its hormone at about 7–8 on the ln(1 + CP10k) scale, so it gets a large bonus. Ambient-only levels (about 1–5) get nothing.

## Why I expect it to work
- The labels came from clustering, and these 8 populations differ strongly in well-known markers.
- The endocrine subtypes are separated mainly by their main hormone, which is the clearest signal in this data. Specific transcription factors and other genes back that up.
- The exocrine and stromal classes are separated by many specific genes at once, so inDrop's frequent dropouts don't hide them.
- Thresholding the ambient-prone genes is meant to prevent the most likely error: non-endocrine cells being pulled into beta or alpha by ambient INS or GCG.

## How it was checked
- `python3 check.py` passes.
- I also ran `simtest.py`, which builds made-up cells from my own assumed expression levels plus an ambient "soup". It was used only as a sanity check, not to set any weights. With moderate ambient RNA it gets 99–100% right. With heavy ambient RNA and very sparse markers it gets 92–96%; the remaining errors are ductal, endothelial and stellate cells called alpha or beta.

## Main risks
- The real ambient levels and the hormone levels in low-quality cells may differ from my guessed thresholds.
- Cells in between gamma and alpha, or between ductal and acinar, may be split differently from the authors' clusters.
