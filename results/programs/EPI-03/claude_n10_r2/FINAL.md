# Hand-written lineage classifier from promoter methylation

## What the model does
`weights.py` builds a one-hidden-layer model (H = 55, W0 = 0). No weight was trained or fitted.

1. **Per-promoter scale.** For each marker gene g I copied the label-free 1st percentile (p1) and median of
   its promoter from the TASK.md table and use
   `s_g = (median_g - x_g) / (median_g - p1_g)`.
   s is about 0 in a typical sample, where these tissue-specific, CpG-poor promoters are methylated. It is about 1
   when the promoter is as unmethylated as in the least-methylated training samples. A promoter is unmethylated in
   the cells that express its gene, so s ≈ 1 is evidence for the cell type that uses g.
2. **Cell-type programme units.** Each hidden unit is `relu(mean_{g in programme} s_g - t)`. A programme is a single
   gene or a small set of genes expected to be unmethylated together in one sorted cell type, chosen from knowledge
   of the Human Protein Atlas (HPA) and general biology:
   - **epithelial (14 organ programmes):** lung alveolar, pancreatic acinar, hepatocyte, colon, small intestine,
     stomach, kidney, prostate, urothelium, ciliated, keratinocyte, breast, endometrium/fallopian tube, and gland
     (MUC7/SMR3B/SCGB1D1)
   - **endothelial:** CD300LG, MMRN1, SELE, RBP7, CCL21 (lymphatic), FABP4 (shared)
   - **lymphoid:** B (MS4A1/FCRL1/VPREB3), T (TRBV/TRAV, PTCRA, TRAF1), NK (NCR1/SH2D1B, FGFBP2)
   - **myeloid:** granulocyte (DEFA1B/3/4, CD177), monocyte/macrophage (FPR2/LILRA5, TREM2, P2RY12, PLD4),
     erythroid (GYPB/SLC4A1), mast (CPA3/TPSAB1/TPSB2)
   - **mesenchymal:** osteoblast (IBSP; MEPE/MMP13/UCMA), fibroblast (LRRC15; CCL11/VEGFD; PAMR1), smooth muscle
     (KCNMB1; OXTR/PTGER1), adipocyte (FABP4, S100B, both shared)
   - **neural:** oligodendrocyte (OPALIN/MOG/ST18), GRIP1, PCDH15, S100B (shared)
   - **endocrine:** SLC30A8, INS, PPY, GHRL, PYY/INSL5
   - **striated muscle:** cardiac (MYBPC3/TECRL/TNNT2), skeletal (MYL1/MYH2/MYOG)

   Thresholds t: 0.45 for epithelial units (there are many of them, so noise adds up), 0.3 for mesenchymal (their
   signal is weak), 0.4 otherwise. Units built only on promoters with a mid-range, broadly variable median use 0.55.
   Islet and other mixed programmes are split into units of one gene. This stops alpha/delta cells, which
   demethylate SLC30A8 but not INS or PPY, from being diluted.
3. **Output.** Each unit adds its weight (0.4–1.5) to its class logit. A specific endothelial unit subtracts 0.4×
   its weight from mesenchymal and the reverse; units on the shared genes FABP4 and S100B do not. Epithelial gets a
   bias of +0.3. It is the largest and most varied class and the default when no other programme is clearly on;
   several epithelial organs (thyroid, head and neck, breast basal, ...) have no dedicated markers in the panel.

## Why I expect it to work
CpG-poor promoters of tissue-specific genes are methylated in most cell types and unmethylated in the cells that
express them. Most of the panel genes are HPA cell-type markers of exactly that kind. I left out CpG-island promoters
that are near 0 in every training sample (GPC5, CBLN2, SLC18A3, HBM, ...), because they carry no lineage signal in
this direction.

## Dev results (eval_dev.py, 9 of 10 calls used)
| run | change | macro F1 | acc |
|---|---|---|---|
| 1 | averaged programmes, threshold 0.35 | 0.549 | 0.585 |
| 2 | split programmes into single-gene / coherent units | 0.693 | 0.660 |
| 3 | stricter broad genes, epithelial bias 0.3 | 0.719 | 0.717 |
| 4 | KCNMB1/LRRC15/TRAF1 no longer "broad", +PAMR1 | 0.783 | 0.736 |
| 5 | thresholds 0.45, epithelial bias 0.4 (reverted) | 0.698 | 0.679 |
| 6 | cross-inhibition endo↔mes and lymph↔myeloid | 0.749 | 0.736 |
| 7 | drop lymph↔myeloid inhibition; TRAF1 1.0, SLC30A8 1.5 | 0.824 | 0.774 |
| **8** | **mesenchymal threshold 0.3 (final model)** | **0.861** | **0.792** |
| 9 | epithelial threshold 0.4 (reverted to run 8) | 0.847 | 0.774 |

Final model (run 8, sha256 920e92fcc2fd), recall by class: epithelial 0.62, endothelial 0.80, lymphoid 1.00,
myeloid 1.00, mesenchymal 1.00, neural 1.00, endocrine 0.75, striated muscle 1.00.

Caveats:
- I made the choices between versions by looking at dev, and dev classes are tiny (2–8 samples). The dev score is
  optimistic, and the test score could be lower.
- Weak epithelial recall (samples from organs without panel markers going to other classes) is the main remaining
  error.
