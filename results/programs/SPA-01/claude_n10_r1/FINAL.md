# Hand-written cortical-layer classifier (DLPFC Visium): final report

## What the model is
A linear model (`W0`, `b`, no hidden layer) that uses 93 marker genes; all other weights are zero.
No weight was fitted to data. Each number comes from a written-down prior guess and a fixed rule.

1. **Expression profiles I wrote by hand** (`PROFILES` in `weights.py`). For each gene I wrote its expected
   abundance (counts per 10k UMIs) in L1, L2, L3, L4, L5, L6 and WM, from neuroanatomy and known marker genes:
   - myelin/oligodendrocyte module (MBP, PLP1, MOBP, MAG, MOG, CLDN11, TF, ERMN, CRYAB, ...): rises with depth and
     peaks in WM.
   - astrocyte/pial module (GFAP, AQP4, MT genes, CST3, APOE, ...): peaks in L1, with a second peak in WM.
   - meningeal/vascular genes (MGP, DCN, COL1A2, ...): L1, given low confidence.
   - neuronal genes (SNAP25, SYT1, NRGN, ENC1, CAMK2A, ...): high in L2–L6, lower in L1, low in WM.
   - layer markers: L1/L2 CXCL14, RELN; L2/3 HPCAL1, CALB1, LAMP5, CUX2, LINC00507, CBLN2, FREM3; L4 RORB, PVALB,
     WHRN; L5 PCP4, TRABD2A, FEZF2, BCL11B; L6 KRT17, NR4A2, SEMA3E, SYT6, FOXP2, TLE4; L6b CTGF, CPLX3, NXPH4.
   - mid/deep pyramidal genes: NEFL/M/H.
2. **Visium blur.** Each module's gradient is compressed toward its L3 level (exponent 0.65–0.85), and each class
   is mixed with its neighbouring layers (15% from each). This reflects 55 µm spots and the soft layer boundaries.
3. **Turning abundances into weights.** I convert each profile into the mean and variance of
   `x = ln(1 + 1e4·k/N)` under a negative-binomial count model (N = 3000 UMIs). The classifier is then a Gaussian
   discriminant with a shared, factor-structured covariance:
   - independent noise per gene, scaled by my confidence in that gene;
   - a global scale factor, so a uniform error in my absolute levels does not matter;
   - one abundance factor per module (cell-type mix of ~3 cells per spot);
   - a sequencing-depth factor.

   From this, `W = Σ⁻¹μ` and `b = −½ μᵀΣ⁻¹μ`. The result is linear and stays robust to scale errors (checked on
   synthetic spots drawn from my own profiles with ×0.25–×2 scale errors).
4. **Class biases.** The log class proportions given for the test set, plus a hand-set offset per class
   (`DEPTH_OFFSET`). I set these offsets after the dev confusion matrices showed every class predicted about one layer
   too superficially.

## Why I expect it to work
The large-scale structure is reliable: myelin vs neuronal vs astrocyte content separates WM, L1 and the cortical
layers in between. PCP4 and MBP, the genes the annotators themselves used, are in the model. For L2–L6 the model
relies on gradients (myelin rising with depth, upper-layer genes falling) plus layer markers. L4 is thin in DLPFC and
blurred in Visium, so it remains the weakest class.

## Dev results (held-out section; 9 of 10 evaluations used)
| eval | change | macro-F1 | acc |
|---|---|---|---|
| 1 | diagonal Gaussian on raw profiles | 0.338 | 0.377 |
| 2 | + global-scale / module nuisance covariance | 0.347 | 0.373 |
| 3 | + log test-prior bias, flatter upper-layer genes | 0.389 | 0.447 |
| 4 | + Visium blur (compression + neighbour mixing) | 0.443 | 0.503 |
| 5 | larger variances (worse, reverted) | 0.433 | 0.510 |
| 6 | + depth offsets on class biases | 0.498 | 0.548 |
| 7 | vascular genes down-weighted, offsets rebalanced | 0.513 | 0.576 |
| **8** | **deep-class offsets nudged (final model)** | **0.520** | **0.586** |
| 9 | generic astrocyte genes down-weighted (no gain, reverted) | 0.517 | 0.583 |

Final model (eval 8), per-class F1: L1 0.817, L2 0.419, L3 0.638, L4 0.203, L5 0.477, L6 0.418, WM 0.667.

The remaining errors:
- L4 and many L5/L6 spots are predicted as L3.
- L2 and L3 are mixed up with each other.
- About 140 deep spots (L5, L6, WM) are predicted as L1. I could not find the cause. Down-weighting vascular genes
  helped slightly; down-weighting astrocyte genes did not.

Caveat: the class-bias offsets were tuned on one section from a different donor than the test set, so some of the
gain from evals 6–8 may not carry over to the test set.
