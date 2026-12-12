# Final model: hand-set marker-signature classifier (linear, no hidden layer)

## What it does
`weights.py` builds three gene signatures from what is known of breast cancer tissue:

- **E, carcinoma epithelium** (about 40 genes): simple-epithelial genes found in both luminal and basal tumours (KRT8/18/19/7,
  EPCAM, CLDN3/4/7, ELF3, CD24, SPINT2, S100A14, CDH1, ESRP1, RAB25, TACSTD2, PERP, MUC1, ...) at full weight. Luminal/ER+
  genes (AGR2, TFF1/3, XBP1, GATA3, FOXA1, SCGB2A2, AZGP1, ESR1, ...) and basal/TNBC genes (KRT17, KRT5, KRT6B, KRT14,
  KRT81) get a low weight, because each is missing in the other subtype. MKI67/TOP2A get a very small weight.
- **S, stroma** (about 45 genes): fibrillar collagens, DCN, LUM, SPARC, FBLN1, MMP2, PDGFRA/B, SFRP2/4, MFAP4/5, C1S/C1R,
  AEBP1, POSTN, FN1, plus smaller weights for smooth-muscle, vessel and adipose-stroma genes.
- **L, lymphocytes / TLS** (about 55 genes): pan-leukocyte genes (PTPRC, CD52, CORO1A, CD37, CXCR4), T-cell genes (CD3D/E/G, CD2,
  TRAC, TRBC1/2, IL7R, CCR7, LCK), B-cell/follicle genes (MS4A1, CD79A/B, CD19, CR2, FCER2, PAX5, TCL1A, IGHM, FDCSP) and
  TLS chemokines (CCL19, CCL21, CXCL13, LTB). IGKC/IGHG/JCHAIN are left out on purpose: plasma cells are spread through
  tumour stroma and would not mark aggregates.

Each score is a weighted mean of `x_g / ln(1 + lam_g)`. `lam_g` is my prior guess of the gene's UMIs per 10k in a spot
made only of that cell type. A pure compartment therefore scores about 1, and the score rises with the share of the
spot that cell type covers. The logits are linear in the scores, so the whole model folds into `W0` (3 × 18714, 226
non-zero entries) and `b`:

- `D = E − 0.5·S + 0.10`: evidence for cancer. It compares epithelial signal with stromal signal, so it is fairly robust
  to sequencing depth and to errors in my overall expression-level guesses.
- `Q = L − S + 0.15`: evidence for lymphocytes over stroma.
- The logits are cancer = `10·D`, stroma = 0, and lymphocytes = `10·Q − 5·D`.

In effect the model is a hierarchy. Any clear carcinoma signal (about 10–15% or more of the spot) gives cancer, even inside a
lymphocyte infiltrate, because "Invasive cancer + lymphocytes/stroma" is labelled cancer. Otherwise the spot is
lymphocytes if the lymphoid signal beats the fibroblast signal, and stroma if not.

## Why I expect it to work
- These compartments are the strongest and most consistent axes of variation in breast cancer Visium data. Keratin/claudin/EPCAM,
  collagen/DCN/LUM and PTPRC/CD3/MS4A1/CCL19 programmes are conserved across patients and across ER+ and TNBC, which
  matters because the test patients are unseen.
- Averaging over dozens of markers smooths out the dropout in sparse spots (about 3,000 genes detected each).
- Mixed spots are the main difficulty. The thresholds were set by reasoning about mixing fractions. I checked them on
  synthetic mixtures that I made from my own prior expression guesses with Poisson sampling at 2.5k–20k UMIs
  (`sim.py`, no fitting). In those mixtures pure and typical mixed spots of every class come out right at all depths.
  The only ambiguous cases are borderline mixtures, such as about 20% tumour inside a dense lymphocyte infiltrate.
- The cancer threshold leans toward cancer, the majority class. That protects stroma precision, which counts heavily in
  macro-F1.

## Known risks
- The levels `lam_g` and the two offsets come from prior knowledge, not data. If real stroma spots pick up a lot of keratin
  signal by lateral diffusion, some stroma spots near tumour will be called cancer.
- Lymphocytes carry little RNA. If aggregates in the test sections are thin or rich in stroma, some will be called stroma.

Helper scripts (not part of the model): `chk_genes.py` checks that the marker names exist in `features.txt`, and
`sim.py` runs the synthetic-mixture check.
