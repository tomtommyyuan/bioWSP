# Hand-written compartment classifier for Visium breast cancer spots

## What the model does
It is a linear model (`W0`, `b` only, no hidden layer). Each row of `W0` is a weighted average of the
log-normalised expression of one set of marker genes. I picked every gene and weight by hand from known
biology, and no data was used:

- **E, epithelial / carcinoma** (28 genes): KRT8, KRT18, KRT19, KRT7, EPCAM, CLDN3/4/7, ELF3, CD24, SPINT1/2,
  CDH1, S100A14, MUC1, TACSTD2, FXYD3, PRSS8, LSR, RAB25, ESRP1, MAL2, CRB3, ERBB3, plus AGR2, TFF3, KRT23 and
  TMC5 at low weight. I mostly chose markers that both ER+ and triple-negative carcinomas express, because the
  test patients' subtypes are unknown.
- **S, fibroblast / ECM** (34 genes): collagens (COL1A1/1A2/3A1/5A1/5A2/6A1-3/12A1/14A1), DCN, LUM, FBLN1, FBN1,
  MMP2, PDGFRA/B, SFRP2/4, CTSK, AEBP1, MFAP4/5, POSTN, SPARC, C1S/C1R, SERPINF1, PCOLCE and others. I left out
  vascular genes because lymphoid aggregates and TLS contain vessels too.
- **L, lymphocyte / TLS** (40 genes, PTPRCAP is not in the gene list and is skipped): pan-leukocyte genes (PTPRC,
  CD52, CORO1A, CD37, CD48…), T-cell genes (CD3E/D, CD2, TRBC2, TRAC, IL7R, CCR7, SELL…), B-cell/follicle genes
  (MS4A1, CD79A/B, CD19, CD22, BANK1, CR2, FCER2, POU2AF1, TCL1A) and TLS chemokines (LTB, CCL19, CCL21, CXCL13).
  I left out genes that macrophages and plasma cells also express (CD74, HLA class II, immunoglobulins), because
  those cells are common all through tumour stroma.

The logits are `invasive_cancer = E + 1.2`, `stroma = S`, `lymphocytes = L + 0.7`. Everything is multiplied by
4, which does not change which class wins.

## Why I expect it to work
- A spot's label depends mainly on which cell types are under it, and these marker sets are among the most
  specific and most highly expressed genes for carcinoma cells, fibroblasts and lymphocytes. Averaging 28–40
  genes smooths out Visium's dropout. Every weight is a fixed positive weight, not fitted, so nothing depends on
  the training patients.
- The two biases come from the expression levels I'd expect for pure and mixed spots: E is about 2 in cancer and
  about 0.6 in stroma; S is about 2.5 in stroma and 1.2–2 in cancer; L is about 1.75 in aggregates and about 0.5
  elsewhere.
  - The cancer bias is large because "Invasive cancer" spots include cancer mixed with stroma or lymphocytes. So a
    clear but partial epithelial signal should still give cancer, which also suits the roughly 80% cancer share.
  - The lymphocyte bias lets a dense immune signal beat the stroma that TLS sit in, but not a real epithelial
    signal. Cancer mixed with lymphocytes stays labelled cancer.
- Because the model compares scores of three cell types against each other, rather than using one gene's
  absolute level, it should hold up somewhat when the overall expression level changes from section to section.

## Known risks
- I set the biases from estimated expression levels, not measured ones. If a test section has strong epithelial
  spill-over into stroma, or very immune-rich stroma (common in TNBC), some stroma spots could be called cancer or
  lymphocytes.
- `python3 check.py` passes. It only checks the format: on its random synthetic inputs every spot comes out as
  cancer, which says nothing about real spots. In `sanity.py`, six spot profiles I built by hand (pure and mixed)
  all get the class I intended, but that only tests my assumptions. The model has not been scored on any real
  spot.
