# Hand-written DLPFC layer classifier: final notes

## What the model is
A **linear** model (`W0`, `b`; no hidden layer). It is a Gaussian linear discriminant built from
hand-written prior knowledge and is never trained.

1. **Marker table** (`GROUPS` in `weights.py`). There are 67 genes in 6 groups. For each gene I wrote a guessed
   abundance in each class, stored as log1p(transcripts per 10k):
   - oligodendrocytes / myelin (MBP, PLP1, MOBP, CRYAB, MAG, MOG, CLDN11, ERMN, TF, ...): rise steeply with depth and
     peak in WM.
   - pial astrocytes / meninges (GFAP, AQP4, CLU, PTGDS, MGP, VIM, APOE, RELN, MSX1, CXCL14, ...): L1 (and partly WM).
   - pan-neuronal genes (SNAP25, NRGN, SYT1, CAMK2N1, ENC1, VSNL1, NEFL/M/H, ...): low in L1 and WM.
   - L2/L3 genes (HPCAL1, LAMP5, CUX2, CARTPT, CALB1, LINC00507, FREM3, C1QL2, ...).
   - L4 genes (RORB, PVALB).
   - L5/L6 genes (PCP4, FEZF2, BCL11B, HTR2C, VAT1L, TRABD2A, SMYD2, TLE4, NR4A2, SYT6, FOXP2, CTGF, SEMA3E, ...).
2. **Exact Poisson moments.** For a typical spot (3,000 UMIs), with log-normal biological noise (sd 0.35), the model
   computes the exact mean and variance of `x = ln(1+1e4·k/N)` for each gene and class. This gives
   realistic, sparse centroids: a rare marker has a small mean and a large variance.
3. **Nuisance covariance.** The covariance has low-rank terms for spot-to-spot variation in cell content
   (oligodendrocyte, neuron and glia fraction under a spot) and in sequencing depth. These terms point along the
   derivatives of the expected values. The discriminant therefore leans on patterns rather than on absolute
   levels. Before I added these terms and the Poisson moments, the model sent most spots to L1 and L4.
4. **Logits.** `logit_c = μ_cᵀ Σ⁻¹ x − ½ μ_cᵀ Σ⁻¹ μ_c + offset_c`.
5. **Offsets.**
   - **Hand-set class offsets.** I chose these by reading the dev confusion matrices, to correct the systematic bias
     from my guessed absolute levels. Without them, L1, L2 and L4 were over-predicted and WM, L5 and L6
     under-predicted.
   - **Prior correction.** I added `log(test class fraction / dev class fraction)`, using the counts in TASK.md,
     because the dev section is L1-heavy (19% vs 9% in the test set) and has less WM, L5 and L6.

## Why I expect it to work
- Layer identity in Visium is mostly a mix of a few cell-type signals: the myelin gradient (WM > L6 > L5 > ...),
  the pial glia and meninges in L1, lower neuronal content in L1 and WM, and sparse layer-specific neuronal
  markers (HPCAL1 for L2, RORB for L4, PCP4 for L5, TLE4/FOXP2/NR4A2 for L6).
- An LDA over these markers combines them in a principled way.
- None of this is specific to one donor, so it should carry over to the held-out donor about as well as it does to
  the dev section.
- The offsets correct my systematic level errors and should carry over too. They can't fix donor-specific shifts.

## Dev results (macro-F1 / accuracy; 9 of the 10 allowed evaluations used)
| eval | change | macro-F1 | acc |
|---|---|---|---|
| 1 | simple Gaussian centroids from guessed mean log values | 0.382 | 0.414 |
| 2 | + cell-content and global nuisance factors | 0.428 | 0.455 |
| 3 | multinomial "composition" model (dropped) | 0.325 | 0.402 |
| 4 | exact Poisson-moment centroids, content and depth factors | 0.461 | 0.482 |
| 5 | + first hand offsets | 0.529 | 0.599 |
| 6 | offsets rebalanced | **0.547** | 0.579 |
| 7 | + CRYM, NXPH4, CPLX3, KRT17, OPRK1, offsets nudged | 0.542 | 0.581 |
| 8 | rate floor 0.1, no KRT17 | 0.533 | 0.576 |
| 9 | **final**: eval-6 model + test/dev prior correction | **0.543** | 0.575 |

Per-class dev F1 of the final model: L1 0.79, L2 0.46, L3 0.63, L4 0.26, L5 0.49, L6 0.49, WM 0.69.

The dev score went down slightly from evaluation 6 to the final model. That is expected: the prior correction
moves predictions away from the dev class mix and toward the test mix.

## Limits
- Most remaining errors are between neighbouring layers (L2/L3, L3/L4, L4/L5, L5/L6). L4 is the weakest class:
  it is thin in DLPFC and has few strong markers.
- Before I added offsets, about 136 WM spots were called L1 in every version of the model. The WM offset brought
  that down to 24 to 47, but the consistency points to something about those spots that my centroids don't
  capture.
- The offsets were picked from dev results, so they are partly tuned to that section. How far they carry over
  to the other donor is the main uncertainty for the test score.
- The changes in evaluations 6 to 9 are small (0.53 to 0.55). Differences that size are probably noise, not real
  gains.

## Files
`weights.py` is the model; only `build_pois` is used (`MODEL = "pois"`). `sanity.py`, `sim.py`, `probe.py`,
`probe2.py` and `show.py` are scratch checks on synthetic inputs only; nothing was fitted. `model_core.py` is an
unused empty placeholder.
