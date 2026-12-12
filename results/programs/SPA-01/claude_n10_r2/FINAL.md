# Hand-written DLPFC layer classifier: summary

## What the model does
`weights.py` builds a **linear** model (no hidden layer): a Gaussian nearest-centroid / naive-Bayes
classifier on **76 marker genes**. All other genes have weight 0.

1. **Hand-written knowledge table (`LAMBDA`)**: for each marker gene I wrote down the expected
   number of UMIs in a Visium spot of each class (L1, L2, L3, L4, L5, L6, WM), plus a reliability
   weight. The genes fall into these groups:
   - pan-neuronal (SNAP25, NRGN, SYT1, VSNL1, ENC1, CAMK2A, CAMK2N1, NEFL/M/H): high in grey
     matter, low in L1 and WM
   - oligodendrocyte/myelin (MBP, PLP1, MOBP, MOG, MAG, CLDN11, TF, CRYAB, ERMN, ...): rise with
     depth and peak in WM
   - astrocyte/glia limitans, meninges and vascular cells (GFAP, AQP4, MT1G, VIM, MGP, PTGDS, DCN,
     COL1A2, ...) and L1 interneurons (RELN, NDNF, CXCL14): mark L1
   - L2/L3 (HPCAL1, LAMP5, CUX2, CALB1, C1QL2, CARTPT, FREM3, RASGRF2, ADCYAP1)
   - L4 (RORB, PVALB, SYT2)
   - L5 (PCP4, TRABD2A, HTR2C, FEZF2, BCL11B, VAT1L, ETV1, CRYM)
   - L6/L6b (KRT17, TLE4, FOXP2, SEMA3E, SYT6, NTNG2, NR4A2, CTGF, NXPH4, THEMIS, OPRK1)
2. **Counts to expression**: `build()` converts each expected count into the mean and variance of
   `x = ln(1 + 1e4*count/total)` under a negative-binomial count model (spot of ~3,000 UMIs,
   NB size 1.5). This reproduces dropouts of low-expressed genes. Every count is multiplied by a
   global factor `LAMBDA_SCALE = 0.35`, because much of a Visium spot's UMIs go to MALAT1,
   mitochondrial and ribosomal transcripts.
3. **Logits**: `logit_c = sum_g r_g * (mu_gc * x_g - mu_gc^2 / 2) / var_g + bias_c`, with one
   pooled variance per gene. This makes the logit linear in x.
4. **Biases**: a weak log-prior (0.3 × log of the class frequencies) plus a small hand-set per-class
   shift `CLASS_SHIFT = [0, -0.6, +0.3, +0.5, +1.0, 0, +4.5]` (L1 … WM).

## Why I expect it to work
The labels were drawn from cytoarchitecture plus MBP (white matter) and PCP4 (L5) expression, and
the main axes of variation between spots follow the classic cortical biology:
- the neuron-to-oligodendrocyte ratio grows with depth, ending in white matter;
- L1 has few neurons and is rich in astrocyte end-feet and meninges;
- excitatory neurons carry layer-specific genes (CUX2/LAMP5/HPCAL1 in upper layers, RORB in L4,
  PCP4/FEZF2/BCL11B in L5, TLE4/FOXP2/SEMA3E/KRT17 in L6).

The model has no section-specific parameters except the bias shifts, so it should carry over to
a new donor about as well as the marker biology does.

Neighbouring layers overlap a lot at the level of single spots: they are gradients, and a 55 µm
spot mixes cells from both sides of a border. When I simulate spots from my own templates, even
a perfect classifier gets a macro-F1 of only ~0.65, so adjacent-layer errors (L2/L3, L4/L5, L5/L6,
L6/WM) are expected.

## Development history (dev set: one held-out section, 4,221 spots)
| eval | change | macro-F1 | acc |
|---|---|---|---|
| 1 | Gaussian templates with hand-guessed log-expression means | 0.323 | 0.368 |
| 2 | NB count model (counts → mean/var of x) | 0.329 | 0.359 |
| 3 | global count scale 0.35, NB size 1.5 | 0.540 | 0.557 |
| 4 | class shifts (L2 −1, L3 +0.3, L5 +1, WM +3) | 0.575 | 0.625 |
| 5 | higher L1 neuronal levels, WM GFAP up, L4 +0.4 | 0.574 | 0.612 |
| 6 | revert the L1 change; L2 −0.6, L4 +0.7, WM +4.5 | 0.578 | 0.598 |
| 7 | depth-adaptive bias (spot depth estimated from the sum of x) | 0.575 | 0.593 |
| 8 | depth adaptation off; added CAMK2N1, ADCYAP1, DCN, COL1A2; L4 +0.5 (**final**) | **0.5795** | 0.603 |

Two of the 10 dev evaluations were not used.

Evals 1–2 showed a strong shift of all predictions toward the superficial classes. A simulation
showed this is what happens when the real expression of the markers is about 3× lower than my
templates assumed, which led to the 0.35 count scale in eval 3. The class shifts were then set by
hand from the confusion matrices. I did not test depth adaptation (eval 7) further: it gave no
gain on dev or in simulation, so it is disabled (`DEPTH_ADAPT = False`, the code is kept).

Final dev result: macro-F1 **0.5795**, accuracy **0.603**.

| class | recall | precision | F1 |
|---|---|---|---|
| L1 | 0.813 | 0.804 | 0.808 |
| L2 | 0.659 | 0.406 | 0.502 |
| L3 | 0.583 | 0.719 | 0.644 |
| L4 | 0.407 | 0.268 | 0.323 |
| L5 | 0.492 | 0.559 | 0.523 |
| L6 | 0.516 | 0.557 | 0.536 |
| WM | 0.675 | 0.771 | 0.720 |

Main remaining errors:
- L3 → L2 and L3 → L4
- L5 → L4 and L5 → L6
- WM → L6
- some deep, low-signal spots predicted as L1

The class shifts were tuned on a single dev section. The test set comes from another donor and
has a different class mix (relatively more L3, less L1), so expect the test scores to differ
somewhat from dev.

Helper files `probe.py`, `sim.py`, `sim2.py`, `sim3.py` and `bg.py` are my own sanity checks (gene
name lookup, simulated spots drawn from my templates). They are not part of the model.
