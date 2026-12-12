# Hand-written lineage classifier from promoter methylation

## What the model does
`weights.py` builds a one-hidden-layer model (H = 34, W0 = 0). I set every weight by hand.
Nothing was fitted.

1. **Per-gene hypomethylation score.** For each marker gene g,
   `d_g = (median_g − x_g) / max(median_g − p1_g, 0.25)`. The median and 1st percentile come
   from the label-free table in TASK.md. d ≈ 0 means the promoter is about as methylated as a
   typical sample. d ≈ 1 means it is as unmethylated as the most extreme training sample. The
   0.25 floor keeps promoters with a narrow range from amplifying noise.
2. **Program units.** Each hidden unit is the weighted mean of d over 2–6 markers of one cell
   type, minus a threshold of 0.30–0.45, passed through a ReLU. Its output weight (4–10) votes
   for that cell type's lineage. The programs are:
   - **epithelial:** lung AT2 (SFTPC/SFTPA1/2), lung AT1 (AGER/MS4A15), airway ciliated
     (CDHR4/DNAH5), hepatocyte (MBL2/CYP8B1/CCL16/ANGPTL6), acinar (AMY2A/CELA2B/CELA3A), colon
     (AQP8/MS4A12/MUC2/CLCA1), small intestine (FABP6/MEP1B/RBP2/DEFA5/6), stomach (GKN1/ATP4B),
     prostate (KLK3/KLK2), kidney proximal tubule (SLC22A6/SLC22A12/CLTRN), kidney distal tubule
     and collecting duct (FXYD4/AQP2/CLDN19), keratinocyte (LCE2B/IGFL1/KPRP/LIPN), breast
     (LALBA/BTN1A1), urothelium (UPK1A), Müllerian secretory (OVGP1/OBP2A/SCGB1D1/PAEP), salivary
     glands.
   - **endothelial:** SELE/MMRN1/FABP4/CD300LG/CCL21.
   - **lymphoid:** B cells (MS4A1/FCRL1/VPREB3), T cells (TRBV6-6/TRBV6-5/TRAV13-1/TRAF1), NK
     cells (NCR1/FGFBP2/SH2D1B).
   - **myeloid:** granulocytes (CD177/DEFA1B/3/4/FPR2/LILRA5), monocytes and macrophages
     (FPR2/LILRA5/TREM2/PLD4), erythroid progenitors (GYPB/SLC4A1).
   - **mesenchymal:** fibroblasts (CCL11/VEGFD/LRRC15); adipocytes (FABP4 without the
     endothelial SELE/MMRN1 or the macrophage TREM2); osteoblasts (IBSP/MEPE/MMP13); smooth muscle
     (KCNMB1).
   - **neural:** oligodendrocytes (OPALIN/MOG/ST18/S100B); neurons (GRIP1, weak).
   - **endocrine:** islet (SLC30A8/INS/PPY); enteroendocrine (PYY/INSL5/GHRL).
   - **striated muscle:** cardiomyocytes (MYBPC3/TECRL/TNNT2); skeletal muscle (MYL1/MYH2/MYOG).
3. **Default.** Epithelial has a bias of +0.6, so a sample where no program fires is called
   epithelial. It is the largest and most varied class, and some of its organs have no markers
   in this panel (thyroid, pancreatic duct, podocytes, basal breast cells).

## Why I expect it to work
- A CpG-poor promoter of a tissue-specific gene is usually methylated in cells that don't use
  the gene and unmethylated in the cells that do. Most of the markers I chose are CpG-poor
  promoters (5–35 CpGs) whose tables show this shape: median 0.7–0.9 and a deep low tail.
  That fits a promoter unmethylated only in a minority class.
- I left out CpG-island promoters (60–140 CpGs, all three numbers near 0, e.g. GPC5, HBM,
  CIDEA, CBLN2). They are unmethylated in every cell and carry no lineage signal.
- Averaging several markers and adding a threshold means one noisy promoter can't fire a unit
  alone. Splitting each lineage into separate per-cell-type units works like an OR, so a
  hepatocyte only needs the liver program, not every epithelial marker.
- Genes shared between lineages are handled explicitly:
  - FABP4 is used by endothelium, adipocytes and alveolar macrophages. The endothelial unit
    also requires SELE/MMRN1, and the adipocyte unit subtracts them.
  - ST18 is used by oligodendrocytes and islet cells, so it gets only small weights.

## Checks I could run
- `python3 check.py` passes.
- `synth_test.py`, run through `run.py`, puts markers I chose myself into random backgrounds
  (no real data). It only shows that the model does what I meant it to: with no markers set,
  about 100% of samples are called epithelial, and each program's own markers trigger its
  class. It is not evidence of accuracy on real samples.

## Known weak points
- Neurons have almost no CpG-poor marker in the panel. Only GRIP1 is used, so some neuron
  samples will likely fall back to epithelial.
- Mesenchymal markers are few and have narrow ranges. Erythroid progenitors and smooth muscle
  depend on weak promoters.
- Enteroendocrine cells sorted from gut may partly share gut-epithelial hypomethylation.
- Marker behaviour in sorted cells is inferred from what each gene does, not observed. Any
  promoter that stays methylated even where the gene is expressed weakens its unit.
