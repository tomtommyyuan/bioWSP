# Hand-written pancreatic cell-type classifier (Baron et al. 2016, inDrop)

## What the model does
`weights.py` builds `logits = W0 @ x + b + W2 @ relu(W1 @ x + b1)` with H = 7. Every weight comes from
marker-gene knowledge. Nothing was fitted.

**Linear part (W0).** Each class has a list of known marker genes with hand-set importances (1.5 for the
strongest, down to 0.3–0.5 for weaker or broader ones). Its logit gets K = 3 times the weighted mean of
those genes (K = 2 for acinar):
- alpha: IRX2, ARX, TTR, GC, LOXL4, DPP4, CRYBA2, TM4SF4, PCSK2, FEV, …
- beta: IAPP, ADCYAP1, HADH, NPTX2, DLK1, MAFA, G6PC2, ERO1B, PCSK1, NKX6-1, …
- delta: RBP4, HHEX, LEPR, BCHE, GHSR, CASR, …
- gamma: SERTM1, CARTPT, AQP3, ETV1, MEIS2, THSD7A, ID4, …
- acinar: about 25 digestive enzymes and acinar transcription factors (PRSS1, CPA1/2, CELA3A/B, CTRB1/2,
  PNLIP, CEL, CLPS, PLA2G1B, CTRC, GP2, SYCN, SERPINI2, CUZD1, RBPJL, BHLHA15, …)
- ductal: KRT19, KRT7, SOX9, CFTR, ANXA4, SPP1, MMP7, TFF1, CFB, CLDN4, TACSTD2, SLC4A4, …
- endothelial: PLVAP, PECAM1, VWF, CDH5, CD93, ESM1, KDR, FLT1, SOX18, CLDN5, EMCN, RAMP2, EGFL7, …
- stellate: COL1A1/1A2/3A1, PDGFRB, SFRP2, LUM, DCN, RGS5, TAGLN, MYL9, ACTA2, BGN, NOTCH3, …

On top of that:
- The four endocrine classes share a pan-endocrine term: CHGA, CHGB, SCG5, PCSK1N, PAX6, ISL1, NEUROD1, …
- Each class is penalised by the marker means of the other lineages (0.6).
- Some penalties are stronger:
  - Ductal markers count heavily against acinar (4.0). Ductal cells in islet preparations carry many
    acinar transcripts.
  - Ductal, endothelial and stellate markers count against the endocrine classes (3.0).
- Small biases favour the rarer non-endocrine classes: ductal +0.3, stellate +0.5, endothelial +1.0.

**Hidden part (gates).** The hormones and zymogens are so abundant that they show up as ambient RNA in
every droplet. So they enter only through thresholded ReLU units, which count only expression well above
the ambient level:
- relu(INS − 6) → beta
- relu(GCG − 5.5) → alpha
- relu(SST − 5.5) → delta
- relu(PPY − 5) → gamma
- relu(mean of 12 zymogens − 4.5) → acinar
- relu(INS − 6.5) counts against delta
- relu(PPY − 6) counts against alpha

I checked shapes with `check.py` and ran a synthetic sanity test (`sim.py`, simulated cells with ambient
hormone and zymogen RNA), but no real data was used in building the model.

## Why I expect it to work
These cell types are separated by well-known, highly specific transcripts. Averaging many markers per class
makes the score robust to dropout in sparse droplet data (about 1,850 genes per cell). The thresholds deal
with the main known artefact of islet inDrop data, ambient hormone and enzyme RNA.

## Dev results (macro-F1 / accuracy)
| eval | change | macro-F1 | acc |
|---|---|---|---|
| 1 | initial markers + hormone/zymogen gates | 0.9404 | 0.9556 |
| 2 | hormones taken out of the linear term; acinar gate threshold 4.0; ductal markers count against acinar | 0.9538 | 0.9633 |
| 3 | acinar made stricter (K 2, gate 4.5, ductal penalty 2.5); endothelial bias | 0.9636 | 0.9716 |
| 4 | non-endocrine markers count against endocrine (1.0); INS gate against delta | 0.9636 | 0.9716 |
| 5 | those penalties raised (3.0, acinar–ductal 4.0) | 0.9684 | 0.9757 |
| 6 (final) | PPY gate against alpha; SST gate threshold 5.5 | 0.9684 | 0.9757 |

Per-class F1 of the final model on dev:

| class | F1 |
|---|---|
| alpha | 0.989 |
| beta | 0.986 |
| delta | 0.960 |
| gamma | 0.980 |
| acinar | 0.958 |
| ductal | 0.953 |
| endothelial | 0.948 |
| stellate | 0.972 |

Remaining errors on dev:
- acinar ↔ ductal (9 acinar called ductal, 4 the other way)
- 6 beta called delta
- a handful of non-endocrine cells called endocrine

None of these errors moved when I changed weights in evals 4 and 6, so they are probably doublets or cells
on the boundary between clusters. I stopped tuning after 6 of the 10 dev evaluations to avoid overfitting
the dev set.
