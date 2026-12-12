# Final model: hand-specified marker-gene linear discriminant

## What it does
`weights.py` builds a **linear** model (no hidden layer). It uses about 125 marker genes; every other gene gets
weight 0. For each marker gene I wrote down, from prior knowledge, a guess of its mean log-normalised expression in
each of L1–L6 and WM, plus a confidence between 0 and 1. A low confidence pulls that gene's guessed profile towards
its average across the classes. These guesses are the class centroids of a diagonal-covariance Gaussian discriminant
(LDA / naive Bayes):

    logit_c = s * [ sum_g mu_gc x_g / v_g  -  0.5 sum_g mu_gc^2 / v_g ]  +  0.5 * log prior_c

- `v_g` is the within-class variance expected for a zero-inflated log count with that mean. It comes from a fixed
  rule: a detected UMI gives x ≈ 1.6, the detection probability is about m/1.6, and the spread is Bernoulli-like plus
  a small term. The rule makes sparse genes count for less and makes reliable, highly expressed genes count for more.
- `s = 0.6` scales down the evidence because the marker genes are correlated (one cell type drives a whole group of
  them).
- The prior is the test-set class sizes from TASK.md, applied at half strength. That limits the drift towards the
  large L3 class and should help macro-F1.

## The biology the centroids encode
- **WM:** genes from myelin and oligodendrocytes (MBP, PLP1, MOBP, MAG, MOG, CLDN11, TF, ERMN, CRYAB, KLK6 …) are
  very high, and neuronal genes are low. The oligodendrocyte genes also rise gradually from L4 down to L6.
- **L1:** has few neurons, so pan-neuronal genes are low. Astrocyte, pial and meningeal genes are high (GFAP, AQP4,
  metallothioneins, APOE, CLU, VIM, ID3, PTGDS, MGP, DCN), along with RELN and NDNF.
- **L2/L3:** CUX2, LAMP5, HPCAL1, CALB1, CXCL14 and INHBA are higher in L2. LINC00507, CARTPT, FREM3, COL5A2, CBLN2
  and NRGN are shared by L2 and L3. FREM3, COL5A2 and neurofilaments are higher in L3.
- **L4:** RORB, PVALB and its partner genes (SYT2, KCNS1, VAMP1), WHRN, RXFP1 and PLCH1. Neurofilaments peak here
  and in L5.
- **L5:** PCP4 is the main one; it was used to draw the reference labels. Also TRABD2A, FEZF2, BCL11B, VAT1L, ETV1
  and HTR2C.
- **L6:** KRT17 (an L6 marker in Maynard et al.), NR4A2, SEMA3E, FOXP2, SYT6, TLE4, OPRK1, CPLX3, CTGF and NXPH4,
  plus intermediate levels of myelin genes.

## Why I expect it to work, and its limits
- The labels were drawn partly from expression: MBP for white matter, PCP4 for L5, and t-SNE clusters. So the big
  expression axes these markers capture (myelin, neuronal content, astrocyte/pia, PCP4, upper versus deep) should
  line up well with the labels. L1, WM, L5 and L6 should be the easiest classes.
- `run.py sim.py` sanity check: I sampled zero-inflated spots from the guessed centroids, both unchanged and with
  ±35% random log-scale changes to every gene's level. Macro-F1 was about 0.78–0.91, and L4 was always the weakest
  class. This only shows the model is internally consistent and holds up if my guesses are somewhat wrong. It says
  nothing about the real data: the synthetic genes are independent, and real spots mix layers at the boundaries.
- **Expected weak spots:** L4, because it is thin and its markers are sparse; the L2/L3 boundary; and any gene whose
  real absolute level is far from my guess, which would shift that class's bias. None of the numbers were fitted to
  anything, so how well this does depends entirely on how good the guesses are.
