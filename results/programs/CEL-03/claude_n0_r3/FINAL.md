# Final model: hand-weighted marker-gene modules (linear)

`weights.py` builds a purely linear model (`W0`, `b`; no hidden layer). Every weight is a constant I chose
from what is known about PBMC marker genes; nothing was trained or fitted.

## Structure
Genes are grouped into weighted modules. Each class logit adds up some of them:

| class | logit |
|---|---|
| B_cell | B (MS4A1, CD79A/B, CD19, BANK1, PAX5, CD22, IGHM/IGHD, TCL1A, FCRL1, BLK, TNFRSF13C …) |
| CD14_monocyte | MONO (LYZ, S100A8/9/12, CD14, FCN1, VCAN, CST3, MNDA, CSF3R, CD36, MS4A6A, SERPINA1 …) |
| NK_cell | NK-specific (KLRF1, SH2D1B, NCAM1, FCER1G, TYROBP, NCR1, TRDC, MYOM2 …) + CYTO |
| CD8_naive_T | T + CD8 (CD8A, CD8B, LINC02446, CD248, S100B, NELL2, KLRK1, CRTAM) + NAIVE + 0.3·MEM + 0.7·CYTO − 1.4 |
| CD4_naive_T | T + CD4 (CD4, CD40LG, ANKRD55, ADTRP) + NAIVE |
| CD4_memory_T | T + CD4 + MEM − 1.5 |
| Treg | T + CD4 + ½NAIVE + ½MEM + TREG (FOXP3 ×2.5, RTKN2, IL2RA, CTLA4, IKZF2, TIGIT, FCRL3, LAIR2, IKZF4, TNFRSF18, −0.4·IL7R) − 2.4 |

- **T** = CD3D/E/G, TRAC, TRBC1/2, BCL11B, CD5, CD6, TRAT1, CD28, THEMIS, LCK. These are low in NK cells.
- **CYTO** = GNLY, NKG7, GZMB/H/A, PRF1, FGFBP2, KLRD1, CST7, CTSW, CCL4/5, CX3CR1, ADGRG1. This program is
  shared by NK cells and CD8 TEMRA cells.
- **NAIVE** = CCR7, SELL, LEF1, TCF7, NOSIP, LRRN3, FHIT, PECAM1, TSHZ2, PIK3IP1, MAL, BACH2, SATB1 ….
  **MEM** = S100A4, ANXA1, IL32, KLRB1, GZMK, ITGB1, AQP3, TIMP1, CCR6/CCR4/CXCR3, HOPX, PRDM1 ….

## Why I expect it to work
- **Lineage first.** In their own cell types the lineage modules give large scores: monocytes about 30, B cells about 20,
  NK about 16 and T cells about 10. Other cell types score near 0 to 2, mostly from ambient LYZ/S100A9. The subtype
  modules are smaller (about 2 to 8), so they can't override lineage. B cells, monocytes and NK cells should
  be nearly error-free.
- **NK vs CD8.** The protein-defined CD8_naive_T class (CD8+ CD45RA+ CD45RO−) also contains cytotoxic CD8
  TEMRA cells. So the CD8 logit takes 0.7× the cytotoxic module. NK and CD8 cells are then separated by the
  T-lineage genes (CD3, TRAC/TRBC, BCL11B, CD8B) against the NK-only genes (KLRF1, FCER1G, TYROBP, SH2D1B).
  Cytotoxic genes also push CD8 TEMRA cells away from CD4 memory, even when CD8A/CD8B drop out.
- **CD4 vs CD8.** CD8A/CD8B are well detected and get large weights. Rarer CD8-naive genes (LINC02446, CD248, S100B,
  NELL2) catch some cells where CD8A/B drop out. The −1.4 bias means a T cell with no CD8 evidence is called CD4.
- **Naive vs memory CD4.** The difference between the NAIVE and MEM module sums decides it. The −1.5 bias sits
  about midway between where I expect typical naive and typical memory cells to fall.
- **Treg.** FOXP3 has the largest weight, alongside the other Treg genes, and low IL7R (CD127−) counts in favour. The bias
  means a cell needs FOXP3 plus about one more marker, or several of the others together, to be called Treg. This keeps
  false positives from the much larger conventional CD4 groups down, which matters for precision on a class of 137 cells.

## Checks done
- `python3 check.py`: OK. All 320 marker entries were found in `features.txt`.
- `sanity.py` (run with `run.py`) scores Poisson-sampled synthetic prototypes made from my guessed mean counts. These
  are not real data, and nothing was fitted to them. Clean prototypes were classified correctly. The hard cases
  behaved as expected:
  - Naive-looking central-memory CD4 cells split about 60/35 between memory and naive.
  - About 2% of activated conventional memory cells were called Treg.
  - About 8% of CD8 naive cells with weak CD8 signal went to CD4 naive.

## Expected weak spots
- CD4 naive vs central-memory cells. RNA doesn't fully reflect CD45RA/RO isoform protein.
- Tregs with no FOXP3 detected.
- CD8 naive cells where every CD8 gene drops out.
