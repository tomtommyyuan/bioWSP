# Hand-written lineage classifier from promoter methylation

## What the model does
`weights.py` builds a model with one hidden layer (H = 33) and `W0 = 0`. I set every weight by hand. Nothing was fitted.

1. **Per-gene "unmethylation" score.** Most marker genes in the panel have CpG-poor promoters. A promoter like this
   is methylated in cells that do not use the gene and loses methylation in the cells that express it. For
   marker gene g the model uses `z_g = (median_g - x_g) / max(median_g - p1_g, 0.2)`, with the label-free
   median and 1st percentile copied from the TASK.md table. z is about 0 for a typical sample and about 1 for a
   sample as unmethylated as the lowest training sample (the expressing cells). The 0.2 floor keeps CpG-island
   promoters, which hardly vary, from inflating noise.
2. **Hidden units = cell-type programs.** Each unit is `relu(mean z over a set of co-expressed markers - margin)`
   with a margin of 0.30–0.45. A unit only fires when most of its program's promoters are unmethylated
   together, so one noisy or wrongly chosen gene cannot trigger it. The programs are:
   - epithelial: lung AT2 (SFTPC/SFTPA1/SFTPA2), AT1, hepatocyte (CYP8B1, CCL16, ANGPTL6, MBL2), acinar
     (AMY2A, CELA2B, CELA3A), colon, small intestine, stomach, kidney tubule, urothelium, prostate, ciliated
     airway, keratinocyte, breast, salivary, Müllerian
   - endothelial: FABP4, CD300LG, SELE, MMRN1, RBP7, CCL21
   - lymphoid: B cell (MS4A1, FCRL1, VPREB3), T cell (TRBV6-6, TRBV6-5, TRAV13-1), NK/cytotoxic
     (NCR1, FGFBP2, SH2D1B), plus a shared haematopoietic unit (TRAF1, PLD4, PTCRA, …) that adds a little to
     both lymphoid and myeloid
   - myeloid: granulocyte (CD177, DEFA1B/3/4), monocyte/macrophage (FPR2, LILRA5, TREM2, P2RY12),
     erythroid (GYPB, SLC4A1), mast/basophil
   - mesenchymal: fibroblast (CCL11, VEGFD, LRRC15), smooth muscle (KCNMB1), osteoblast (IBSP, MEPE, UCMA)
   - neural: oligodendrocyte (OPALIN, MOG, ST18, S100B), neuron (GRIP1, PCDH15, OR14I1, MCHR2)
   - endocrine: islet (SLC30A8, INS, PPY, ST18), enteroendocrine (PYY, INSL5, GHRL)
   - striated muscle: cardiomyocyte (MYBPC3, TECRL, TNNT2), skeletal (MYL1, MYH2, MYOG, TECRL)
3. **Output.** Each program votes for its lineage: weight 5–6 for non-epithelial programs, 1.5–2 for
   epithelial ones. Lineages that are easy to confuse get small negative weights: lymphoid vs myeloid, and
   oligodendrocyte vs islet (both use ST18). Epithelium gets bias 0.7, so it is the **default**. It is the
   largest class (43% of training) and the most varied, and no single marker covers all epithelia. Every
   other lineage has to be called by its own marker program.

## Why I expect it to work
- Sorted pure cell populations show clear, nearly binary methylation at the promoters of the genes they
  express. The panel was built from HPA cell-type-specific genes, so most classes have 3 or more strong markers.
  Many have a low 1st percentile and a high median, which is the pattern of a gene unmethylated in a small
  group of samples only.
- Averaging several markers before the threshold is robust to promoters that fail to follow expression.
  Using the cohort median and minimum puts every gene on the same scale without any labels.
- Synthetic checks (`probe.py`, run with `python3 run.py probe.py`) start from the median sample and move one
  program's genes toward their 1st percentile. At 70% of the way, every program gives its intended lineage.
  At 50%, every specific program does except neuron, smooth muscle and mast/basophil. The median sample is
  called epithelial. `python3 check.py` passes.

## Known weaknesses
- Mesenchymal cells (fibroblasts, smooth muscle, adipocytes) have the weakest markers here, and some will
  probably default to epithelial. Adipocytes may be called endothelial, because FABP4 and CD300LG are shared.
- The neuron and T-cell programs rely on markers I am less sure of (GRIP1/PCDH15; TCR V-gene promoters).
- Alveolar macrophages unmethylated at FABP4 put some evidence on endothelium. They should still be called
  myeloid if their myeloid program fires.
- There was no feedback from real data. Every threshold is a judgement call.
