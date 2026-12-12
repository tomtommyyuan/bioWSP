# Hand-written pancreas cell-type classifier (Baron et al. 2016, inDrop)

## What the model does
`logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)`, H = 11 hidden units. Every weight is set by hand in `weights.py`.

1. **Marker panels (W0).** Each class gets a panel of 18–40 known marker genes, for example:
   - alpha: GCG, IRX2, ARX, LOXL4, GC, CRYBA2, TTR
   - beta: INS, IAPP, MAFA, NPTX2, ADCYAP1, G6PC2, DLK1, HADH
   - delta: SST, HHEX, LEPR, BCHE, RBP4, GHSR
   - gamma: PPY, SERTM1, CARTPT, ETV1, THSD7A, SLITRK6
   - acinar: PRSS1, CPA1, CELA3A, CTRB1/2, PNLIP, CLPS, CEL, GP2, RBPJL, PTF1A
   - ductal: KRT19, KRT7, SOX9, CFTR, MMP7, SPP1, ANXA4, TACSTD2, BICC1
   - endothelial: PECAM1, PLVAP, VWF, CD93, ESAM, CDH5, KDR, FLT1
   - stellate: COL1A1/1A2/3A1, PDGFRB, RGS5, BGN, DCN, LUM, ACTA2, NOTCH3

   The logit gets 6 × the weighted mean of the panel's log-expression. Averaging over many genes keeps the score stable when single genes drop out, which happens a lot in droplet data. The four endocrine classes also share a general endocrine panel (CHGA, CHGB, SCG2/3/5, PCSK2, NKX2-2, PAX6, ISL1, NEUROD1, …) with weight 3.
2. **Dominant-transcript units (hidden layer).** Each unit is `relu(x_g − T)` for a hormone (GCG, INS, SST, PPY, plus IAPP) or a major digestive enzyme (PRSS1, CPA1, CELA3A, CTRB2), with T = 4.5–6. There are also two weaker units for SPP1 and KRT19 in ductal cells. In its own producer cell a hormone or enzyme sits at about 6–9 on this log scale; as ambient "soup" RNA in other cells it is usually much lower. The threshold therefore keeps only the real signal. These units decide between alpha, beta, delta and gamma: whichever hormone dominates wins.
3. **Lineage gate against ambient RNA.** Islet preparations release a lot of INS, GCG and acinar enzyme RNA. The hormone and enzyme units therefore get a negative input proportional to the mean expression of clear ductal, endothelial and stellate markers. The acinar logit is penalised the same way. As a result, a ductal or stromal cell with contaminating INS or PRSS1 is still classified by its own lineage markers.

## Why I expect it to work
These eight populations are among the most clearly separated in pancreas single-cell data. Each class has a highly expressed, well-established marker: one hormone, a set of digestive enzymes, keratins and CFTR, endothelial junction and receptor genes, or fibrillar collagens and PDGFRB. Baron et al. defined their clusters by exactly these genes, so a panel-and-dominant-hormone rule should match their labels closely.

## How I tested it
I only had self-made synthetic cells to test on:
- Poisson-sampled cells in which only about 45% of each panel's genes are expressed.
- Up to 20% ambient soup made mostly of INS, GCG and acinar enzymes.

On 1,600 such cells the model got 1,598 right; the 2 errors were endothelial cells called beta. These cells came from my own assumptions about the data, so this result shows the model is consistent and robust to the noise I modelled. It does not estimate accuracy on the real data.

`python3 check.py` passes. Three gene symbols in my lists (ERO1LB, PRG4, TMEM236) are not in `features.txt` and are skipped automatically.

## Likely failure modes
- Ductal cells with strong acinar-like expression (acinar–ductal intermediate cells) may be confused with acinar.
- Cells expressing two hormones, such as gamma cells with high GCG, or doublets.
- Quiescent stellate/pericyte-like cells with weak collagen expression.
