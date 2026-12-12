# Final model: hand-set marker-signature classifier (linear, no hidden layer)

## What it does
Three signature scores are computed per spot. Each is a weighted mean of the spot's log-normalised expression
over a curated gene set; weights are normalised to sum to 1 per set, and all genes were confirmed to be in `features.txt`.

- **E (carcinoma epithelium):** pan-carcinoma genes that hold up in both ER+ and triple-negative tumours (KRT8/18/19,
  KRT7, EPCAM, CDH1, CLDN3/4/7, ELF3, SPINT1/2, CD24, S100A14, MUC1, MAL2, TACSTD2, FXYD3, ESRP1, RAB25 and others). It
  also includes some luminal/ER+ genes (GATA3, ESR1, AGR2, TFF1/3, SCGB2A2, AZGP1), HER2-amplicon genes (ERBB2, GRB7)
  and basal keratins (KRT17, KRT6B), all at lower weights. Proliferation genes are left out because germinal centres
  in TLS express them too.
- **S (stroma):** fibroblast ECM and cancer-associated-fibroblast genes (COL1A1/1A2/3A1/5A/6A/12A1, DCN, LUM, SPARC,
  FBLN1/2, MMP2, PDGFRA/B, FAP, POSTN, MFAP4/5, PCOLCE, AEBP1, CCDC80, DPT, C7, SFRP2/4, CTSK, THY1 and others), plus
  a few smooth-muscle/perivascular genes.
- **L (lymphoid aggregate / TLS):** T cells (CD3D/E, CD2, TRAC, TRBC2, LCK, IL7R, CCR7, SELL, CD7, CD247), B cells
  (MS4A1, CD79A/B, CD19, CD22, BANK1, FCER2, CR2, POU2AF1, TCL1A, TNFRSF13C), pan-leukocyte genes (PTPRC, CD52,
  CORO1A, CD37, CD48, CD53, RAC2) and TLS chemokines (CCL19, CCL21, CXCL13, LTB, FDCSP). Plasma-cell
  immunoglobulins are left out (IGHM is kept at a low weight) because plasma cells spread through the whole tumour.

Logits (all from `W0 @ x + b`):
- invasive_cancer = E
- stroma = S − 1.4. The spot is called cancer when E − S > −1.4, a ratio-like contrast that is fairly insensitive to
  sequencing depth.
- lymphocytes = 2·L + 0.4·S − E − 1.5. The spot is called lymphocytes only when the lymphoid signal is high and the
  epithelial signal is low. Cancer spots mixed with lymphocytes (TILs) carry the "Invasive cancer" label, so a high E
  must override L. Lymphoid aggregates sit inside connective tissue, so S counts for a little.

## Why I expect it to work
- These three compartments differ in cell type almost by definition: carcinoma cells express keratins and claudins,
  fibroblasts express collagens, and lymphoid aggregates express CD45 and T/B-cell genes. These are among the most
  strongly differentially expressed gene programs in breast tissue.
- Averaging 40–50 genes per score smooths out Visium dropout and how much any single gene varies between patients,
  such as ER-gene levels in ER+ versus TNBC tumours.
- The thresholds come from expected log1p(CP10k) levels in pure and mixed spots. On synthetic Poisson spots built
  from hand-guessed profiles (`test_synth.py`), the model classifies pure and mixed cases as intended at depths from
  2,500 to 20,000 UMIs. Run there, the hardest cases are spots with only about 25% tumour cells and lymphoid
  aggregates with tumour admixed, which is where the real ambiguity lies.

## Known risks
The absolute thresholds are guesses, not calibrated on real data. If one patient's stroma carries a lot of epithelial
signal through spot diffusion, or the cancer is very stroma-rich, the cancer/stroma boundary may be off for that
patient.
