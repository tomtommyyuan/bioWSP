# Hand-written DLPFC layer classifier

## What the model does
`weights.py` builds a model with a linear part and a small ReLU part (H = 3). No weight was fitted to anything.

1. **Gene modules.** About 160 marker genes, chosen from what is known about the neocortex, are put into 11 modules:
   - myelin/oligodendrocyte (MBP, PLP1, MOBP, MOG, MAG, CLDN11, ERMN, TF, ...)
   - pan-neuronal/synaptic (SNAP25, SYT1, NRGN, VSNL1, ENC1, CAMK2A, SLC17A7, ...)
   - GFAP-type astrocytes of the glia limitans and white matter (GFAP, CD44, CHI3L1, AQP4, ID3, ...)
   - pia/leptomeninges (DCN, LUM, COL1A2, IGF2, CRABP2, SLC6A13, ...)
   - L2/3 IT neurons (CUX2, LINC00507, CBLN2, ...)
   - L2 (HPCAL1, LAMP5, CALB1, C1QL2, ...)
   - L3 (CARTPT, FREM3, COL5A2, ...)
   - L4 (RORB, PVALB, SCN4B, WHRN, ...)
   - L5 (PCP4, FEZF2, BCL11B, ETV1, TRABD2A, VAT1L, ...)
   - L6 (TLE4, FOXP2, SYT6, SEMA3E, THEMIS, ...)
   - L6b (CTGF, NXPH4, CPLX3)
2. **Guessed expression.** For each gene I wrote a low and a high mean ln(1+CP10k) value. Each module also has a
   depth template: the expected position between low and high in each of L1–L6 and WM. Myelin, for example, is
   lowest in L2/L3, rises through L4–L6 and peaks in WM. A spot's module score is a mean of the rescaled values
   `(x − lo)/(hi − lo)` over the module's genes. Each gene is weighted by the inverse of a rough count-noise
   variance, and by how much I trust the marker. This makes the expected score in class *c* equal to the template
   value for *c*.
3. **Decision rule.** The rule is a nearest-centroid (Gaussian naive Bayes) classifier in module space:
   `logit_c = Σ_m (T_m[c]·s_m − T_m[c]²/2)/σ_m² + 0.5·log prior_c`. The σ_m combine the count noise expected from
   the module's genes with an allowance for biological and calibration spread. Because the module scores are
   linear in x, the whole rule folds exactly into `W0` and `b`. The prior uses the test-set class counts given in
   TASK.md, at half strength, to help the small classes (L2, L4) for macro-F1.
4. **Hidden ReLU units** add one-sided evidence:
   - meninges clearly present → push toward L1 (only some L1 spots touch the pia, so a missing meninges signal
     should not count against L1);
   - GFAP-type astrocytes well above myelin → push toward L1;
   - myelin far above neuronal signal → push toward WM and away from L6.

## Why I expect it to work
- The grey/white boundary and L1 rest on large, well-established signals: the oligodendrocyte/myelin gradient (the
  MBP marker the annotator used), the loss of neuronal transcripts in WM, and the glia limitans and meninges at the
  pia. I expect WM and L1 to be the most accurate classes.
- L5 rests on PCP4, the other gene the annotator looked at, plus FEZF2, BCL11B and TRABD2A. L6 rests on
  TLE4/FOXP2/SYT6 and on its middling myelin level. L4 rests on RORB and PVALB. L2 and L3 rest on HPCAL1, LAMP5 and
  CUX2/CARTPT, plus their closeness to L1 (astrocyte signal).
- The depth templates encode the layers' order, so most mistakes should land in a neighbouring layer.

## Caveats
- The absolute expression levels are guesses, so calibration errors would mostly move spots between neighbouring
  layers. The L2/L3 and L3/L4 boundaries are the weakest.
- I could only check the model on synthetic spots drawn from these same guesses (`test_synth.py`). That test
  only shows the model is consistent with its own assumptions and is robust to shifts of ±0.1–0.3 in the module
  levels; it does not predict the real score.
- Four of the listed genes are not in the reference and are skipped: SEPTIN4 and CCN2 (their older names SEPT4 and
  CTGF are used instead), CARM1P1 and FOLH1B.
