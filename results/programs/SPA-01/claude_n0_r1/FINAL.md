# Final model: hand-specified marker-gene linear discriminant

`weights.py` builds a **linear** model (only `W0` and `b`, no hidden layer). It uses 89 marker genes; every other
gene has weight 0.

## How the weights are made
1. **A table of genes written from knowledge.** Each gene gets a guessed expression level (UMIs per 10k) and a
   relative profile across L1, L2, L3, L4, L5, L6 and WM. The genes are grouped into programs:
   - **Myelin / oligodendrocyte** (MBP, PLP1, MOBP, MAG, MOG, CLDN11, TF, ERMN, CNP, … plus CRYAB, APOD, SPP1,
     PTGDS). These rise steeply from the upper layers through L6 to WM, which gives a strong depth signal.
   - **Astrocyte** (GFAP, AQP4, GJA1, CD44, MT2A, VIM, APOE). High in L1 (glia limitans) and WM; AQP4 is the L1
     marker used by Maynard et al.
   - **Meninges** (MGP, DCN, COL1A2). Found in pial-edge L1 spots.
   - **Pan-neuronal** (SNAP25, SYT1, STMN2, UCHL1, THY1, NEFL/M/H) and **upper-layer excitatory** (NRGN, CAMK2A,
     ENC1, VSNL1, CCK). These are low in L1 and very low in WM.
   - **Layer markers.** L1: RELN, NDNF, CXCL14, LAMP5. L2: HPCAL1, CUX2, CALB1, C1QL2, LINC00507, WFS1.
     L3: FREM3, CARTPT, COL5A2, ADCYAP1, PVALB, SYT2. L4: RORB, WHRN, PLCH1. L5: PCP4, TRABD2A, BCL11B, FEZF2,
     VAT1L, ETV1, CRYM, POU3F1, HTR2C. L6: KRT17, SYT6, TLE4, FOXP2, NTNG2, THEMIS, NR4A2, CTGF, NXPH4, CPLX3,
     SEMA3E, OPRK1.
2. **Expected values of the input, worked out from the table.** For each gene and class, `build()` calculates
   the mean and variance of `x = ln(1 + 1e4·count/total)`. It assumes Poisson counting, spot-to-spot log-normal
   variation (σ = 0.6) and spot totals of 1,500, 3,000 or 6,000 UMIs. It uses deterministic quadrature and
   nothing is fitted.
3. **Discriminant.** The model is a Gaussian discriminant with one shared diagonal variance per gene:
   `W0[k,g] = f_g·m_gk/v_g` and `b_k = −Σ f_g·m_gk²/(2v_g) + 0.25·log prior_k`. The prior uses the test-set class
   sizes given in TASK.md. Genes in a program are expected to vary together, so each gene's weight is scaled by
   `f = 1/(1 + 0.2·(n_group − 1))` to stop large programs such as myelin from swamping the rest.

## Why I expect it to work
- The strongest and most reliable signals are big, well-known gradients: myelin genes rise with depth, neuronal
  genes are absent from WM and lower in L1, and astrocyte and meningeal genes mark L1. These should separate
  L1, WM and the deep from the upper layers well.
- The annotators labelled spots partly by looking at MBP (WM) and PCP4 (L5), and both carry weight here. The
  named layer markers from Maynard et al. (AQP4, HPCAL1, FREM3, TRABD2A, KRT17) are included.
- Because the model is linear in the log-expression, the decision between two classes is a threshold halfway
  between their expected values. When many genes vote, errors in my guessed levels for individual genes tend to
  cancel out.

## Limits and what I checked
- No real data was seen, so the expression levels are educated guesses. The weakest classes should be L4 (thin
  in DLPFC, with weak markers) and the L2/L3 boundary.
- `simtest.py` (evaluation only) simulates spots from the same gene table. It adds deliberate errors: per-gene
  level errors with log-SD up to 1.0, per-layer profile errors, and mixing with the neighbouring layer.
  Macro-F1 on these spots goes from 0.87 with no errors to 0.66 with the largest errors. Errors fall mostly
  between neighbouring layers, and no class collapses. These numbers are an upper bound, not a prediction of the
  real score.
